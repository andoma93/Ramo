package main

import (
	"context"
	"maps"
	"time"
)

func validCaller(kind string) bool {
	return kind == "temporary" || kind == "sdk" || kind == "desktop"
}

func (a *agent) trustsLocked(pin string) bool {
	blocked, paired := a.known[pin]
	return paired && !blocked && a.me.path != "" && a.accessError == "" && len(a.pendingAccess) == 0 &&
		a.me.access[pin] == trustedRule() && a.me.current()
}

// Only a previously verified certificate can skip the second requester
// click. This hint never authorizes incoming work. Both the actual request
// and its final grant still pass through the normal permission checks.
func (a *agent) reconnectLocked(s *session, trustedThere bool) bool {
	if a.caller == "desktop" {
		return s.Known && !a.deniedLocked(s.Fingerprint) && a.me.path != "" && a.accessError == "" &&
			len(a.pendingAccess) == 0 && (trustedThere || a.me.access[s.Fingerprint] == trustedRule()) && a.me.current()
	}
	return a.sdkLinks != nil && s.Known && trustedThere && !a.deniedLocked(s.Fingerprint)
}

// Broad consent is bound to this exact workload catalog. New workloads
// must never inherit an existing trust decision by default.
func trustedRule() accessRule {
	return accessRule{
		accessView: accessView{Trusted: true, Workload: "blocks"},
		Model:      true, Cpu: true, Gpu: true,
		Revision: "trust-v1/test/blocks/" + policyRevision("moe") + "/" +
			policyRevision("qwen") + "/" + policyRevision("stage"),
	}
}

func trustedApproval(s *session) (command, bool) {
	c := command{Op: "allow", Id: s.Id, Workload: s.Workload, Mib: s.Mib, Seconds: s.Seconds,
		Adaptive: s.Adaptive, Trust: true}
	switch s.Workload {
	case "", "blocks":
	case "moe":
		c.Cpu, c.Model = true, true
	case "catalog":
		if !s.catalogApproved {
			return command{}, false
		}
		c.Cpu, c.Model, c.Gpu = true, true, true
	case "qwen", "stage":
		c.Cpu, c.Model, c.Gpu = true, true, true
	default:
		return command{}, false
	}
	return c, validTerms(s.Mib, s.Seconds) && c.permits(s.Workload, s.Adaptive, s.Mib)
}

// The desktop can promote an already paired identity. This changes only
// future approvals. It never starts, extends or upgrades a live session.
func (a *agent) trustLocked(pin string) {
	blocked, paired := a.known[pin]
	if !paired || blocked || !validID(pin, 64) || pin == a.me.fingerprint ||
		a.me.path == "" || a.accessError != "" || len(a.pendingAccess) != 0 || !a.me.current() {
		a.notice = "Trust requires a paired, unblocked device and current persistent decisions."
		return
	}
	next := *a.me
	next.access = maps.Clone(a.me.access)
	next.access[pin] = trustedRule()
	if !next.save(a.known) {
		a.disableAccessLocked("Trust could not be saved. Automatic approvals paused. Reopen Ramo to review.")
		return
	}
	a.useDecisionsLocked(&next, a.known)
	a.notice = "Computer trusted for future requests on enabled links."
}

// A zero lease deadline has no clock expiry. Lifetime still belongs to
// the session context. Operation and review deadlines remain finite.
func leaseContext(parent context.Context, deadline time.Time) (context.Context, context.CancelFunc) {
	if deadline.IsZero() {
		return context.WithCancel(parent)
	}
	return context.WithDeadline(parent, deadline)
}

func timeLeft(deadline time.Time) time.Duration {
	if deadline.IsZero() {
		return time.Duration(1<<63 - 1)
	}
	return time.Until(deadline)
}
