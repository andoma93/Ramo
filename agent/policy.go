package main

import (
	"maps"
	"path/filepath"
	"strings"
)

// Only these fields are visible to the desktop.
type accessView struct {
	Trusted  bool   `json:"trusted,omitempty"`
	Workload string `json:"workload"`
	Adaptive bool   `json:"adaptive"`
	Mib      int    `json:"mib"`
	Seconds  int    `json:"seconds"`
	Link     string `json:"link"`
}

type accessRule struct {
	accessView
	Model    bool   `json:"model"`
	Cpu      bool   `json:"cpu"`
	Gpu      bool   `json:"gpu"`
	Revision string `json:"revision"`
	// Read only to recognize and retire approvals for the previous worker.
	LegacyEnvironment string `json:"environment,omitempty"`
}

// Changing the execution backend requires new owner consent. The on-wire
// revision stays unchanged because the tensor layouts have not changed.
func policyRevision(workload string) string {
	if mlxWorkload(workload) {
		return revision(workload) + "+bundled-v1"
	}
	return revision(workload)
}

func ruleFor(c command, link string) accessRule {
	return accessRule{
		accessView: accessView{Workload: c.Workload, Adaptive: c.Adaptive, Mib: c.Mib, Seconds: c.Seconds, Link: link},
		Model:      c.Model, Cpu: c.Cpu, Gpu: c.Gpu, Revision: policyRevision(c.Workload),
	}
}

func (r accessRule) approval() command {
	return command{Op: "allow", Workload: r.Workload, Adaptive: r.Adaptive, Mib: r.Mib, Seconds: r.Seconds,
		Model: r.Model, Cpu: r.Cpu, Gpu: r.Gpu}
}

func (r accessRule) legacyExpert() bool {
	return r.Workload == "qwen" && r.Revision == revision("qwen") &&
		filepath.IsAbs(r.LegacyEnvironment) && !strings.HasPrefix(r.LegacyEnvironment, "//") &&
		!strings.ContainsRune(r.LegacyEnvironment, 0)
}

func (r accessRule) valid() bool {
	if r.Trusted {
		return r == trustedRule()
	}
	if !validTerms(r.Mib, r.Seconds) || !r.approval().permits(r.Workload, r.Adaptive, r.Mib) ||
		len(r.Link) == 0 || len(r.Link) > 1024 || strings.ContainsAny(r.Link, "\x00\r\n") {
		return false
	}
	return r.LegacyEnvironment == "" || r.legacyExpert()
}

func (s *session) allowsLink(link string) bool {
	return !s.scoped || link == s.controlLink
}

// One policy per requester certificate. A saved approval is only an answer
// to a fresh request while the owner explicitly offers this interface.
func (a *agent) savedApprovalLocked(s *session) (command, bool) {
	r, found := a.me.access[s.Fingerprint]
	blocked, paired := a.known[s.Fingerprint]
	if s.Caller == "temporary" || !found || !paired || blocked || a.accessError != "" || !a.offer || !a.enabled[s.controlLink] || a.me.path == "" ||
		!r.valid() || !a.me.current() {
		return command{}, false
	}
	if s.Workload == "catalog" && (!s.catalogApproved || !r.Trusted || !a.catalog.allowed("")) {
		return command{}, false
	}
	if r.Trusted {
		return trustedApproval(s)
	}
	if s.Workload != r.Workload || s.Adaptive != r.Adaptive || s.controlLink != r.Link ||
		r.Revision != policyRevision(s.Workload) || s.Mib > r.Mib || s.Seconds > r.Seconds {
		return command{}, false
	}
	c := r.approval()
	c.Id, c.Mib, c.Seconds = s.Id, s.Mib, s.Seconds
	return c, true
}

func (a *agent) approveLocked(s *session, c command, automatic bool) {
	if s.Workload == "catalog" && (!automatic || !c.Trust || !s.catalogApproved) {
		return
	}
	if s != a.in || !a.live(s) || s.State != "pending" || c.Id != s.Id || !a.offer || !a.enabled[s.controlLink] ||
		!validTerms(c.Mib, c.Seconds) || !c.permits(s.Workload, s.Adaptive, c.Mib) ||
		c.Mib > s.Mib || c.Seconds > s.Seconds || !a.grantPolicyAllowsLocked(c.Mib) || a.deniedLocked(s.Fingerprint) {
		a.notice = "Choose limits within the request and your local quota."
		return
	}
	if mlxWorkload(s.Workload) && !a.supportsExpertsLocked(s.Workload, s.Mib) {
		a.notice = "The model worker is unavailable. Check the installed app, model permission and GPU support."
		return
	}
	rule := ruleFor(c, s.controlLink)
	if c.Trust {
		if _, ok := trustedApproval(s); !ok || (!automatic && !c.Remember) {
			a.notice = "Trust requires explicit saved access for a supported workload."
			return
		}
		rule = trustedRule()
	}
	if c.Remember && (s.Caller == "temporary" || a.accessError != "" || a.me.path == "" || !rule.valid() || !a.me.current()) {
		a.notice = "Saving access requires a persistent identity and current local decisions."
		return
	}
	if !a.canReserveLocked(c.Mib, s.Workload) {
		a.notice = "Insufficient available memory. Reduce the grant or free memory."
		return
	}
	if c.Remember {
		s.remember = &rule
	}
	s.Trusted = c.Trust
	s.Unlimited = s.Trusted && s.RequestedUnlimited && s.wireTrust
	s.Automatic, s.scoped = automatic, !s.Trusted && (automatic || c.Remember)
	s.Mib, s.Seconds = c.Mib, c.Seconds
	s.State = "waiting"
	s.send <- s.terms("offer")
}

// Recheck permission and current memory at acceptance and after startup.
// In particular, waiting for a worker must never extend a withdrawn offer.
func (a *agent) admitLocked(s *session) bool {
	return a.authorizedLocked(s) && a.canReserveLocked(s.Mib, s.Workload)
}

func (a *agent) authorizedLocked(s *session) bool {
	if s != a.in || !a.live(s) || !a.offer || !a.enabled[s.controlLink] ||
		a.deniedLocked(s.Fingerprint) || !a.grantPolicyAllowsLocked(s.Mib) {
		return false
	}
	if s.Unlimited && (!s.Trusted || !s.RequestedUnlimited || !s.wireTrust) {
		return false
	}
	if s.Automatic || s.Trusted && s.remember == nil {
		if c, ok := a.savedApprovalLocked(s); !ok || (s.Trusted && !c.Trust) {
			return false
		}
	} else if s.Trusted && (a.accessError != "" || *s.remember != trustedRule() || !a.me.current()) {
		return false
	}
	return true
}

func (a *agent) disableAccessLocked(reason string) {
	a.purgeIdleLocked()
	// Preserve the previously committed rows, so the owner can still see
	// which permissions may return after restart and retry removing them.
	a.accessError = reason
	if a.in != nil && (a.in.Automatic || a.in.Trusted) {
		a.endLocked(a.in, reason)
	}
	a.notice = reason
}

func (a *agent) deniedLocked(pin string) bool {
	op := a.pendingAccess[pin]
	return a.known == nil || a.known[pin] || op == "block" || op == "forget"
}

func (a *agent) useDecisionsLocked(next *identity, db map[string]bool) {
	a.known = db
	a.me.access, a.me.snapshot, a.me.protected = next.access, next.snapshot, next.protected
}

func (a *agent) restrictLocked(c command) {
	if a.pendingAccess == nil {
		a.pendingAccess = map[string]string{}
	}
	// A second request to remove access cannot weaken a pending block.
	prev := a.pendingAccess[c.Fingerprint]
	if prev == "" || c.Op == "block" || (c.Op == "forget" && prev != "block") {
		a.pendingAccess[c.Fingerprint] = c.Op
	}
	a.retryAccessLocked()
}

func (a *agent) retryAccessLocked() {
	if len(a.pendingAccess) == 0 {
		return
	}
	// Read the latest committed file before applying only the outstanding
	// restrictions. Never retry a grant or restore unrelated old rules.
	next := *a.me
	var db map[string]bool
	if next.path != "" {
		db = next.peers()
	} else {
		db, next.access = maps.Clone(a.known), maps.Clone(a.me.access)
	}
	if db != nil {
		for pin, op := range a.pendingAccess {
			delete(next.access, pin)
			switch op {
			case "block":
				db[pin] = true
			case "forget":
				// Forget must not unblock a newer decision in another app.
				if !db[pin] || a.known[pin] {
					delete(db, pin)
				}
			}
		}
		if next.save(db) {
			a.useDecisionsLocked(&next, db)
			clear(a.pendingAccess)
			a.accessError, a.notice = "", ""
			return
		}
	}
	a.disableAccessLocked("Changes not saved. Automatic approvals paused. Retry saving before quitting. Earlier permissions may return after restart.")
}
