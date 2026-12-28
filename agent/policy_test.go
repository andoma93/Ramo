package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"
)

func policyOwner(t *testing.T) *identity {
	t.Helper()
	d := loadRecord(generate())
	d.path = filepath.Join(t.TempDir(), "pairing.json")
	return d
}

func policyWithGrant(t *testing.T, c command) (*identity, string) {
	t.Helper()
	d := policyOwner(t)
	pin := loadRecord(generate()).fingerprint
	db := d.peers()
	db[pin] = false
	d.access[pin] = ruleFor(c, "test")
	if !d.save(db) {
		t.Fatal("cannot save local access")
	}
	return d, pin
}

func TestPolicyLoopback(t *testing.T) {
	a := testAgent(t)
	owner := policyOwner(t)
	b := newAgent(owner, a.worker)
	t.Cleanup(func() { b.action(command{Op: "reset"}) })
	r := provide(t, b)
	in := review(t, a, b, r, 4)
	// Save only the reduced limits and only after explicit acceptance.
	b.action(command{Op: "allow", Id: in.Id, Mib: 2, Seconds: 90, Remember: true})
	offer := waitFor(t, a, func(v screen) bool { return v.Outgoing != nil && v.Outgoing.State == "offer" }).Outgoing
	if offer.Mib != 2 || offer.Seconds != 90 || len(b.snapshot().Known) != 0 {
		t.Fatal("unaccepted terms were recorded")
	}
	a.action(command{Op: "accept", Id: offer.Id})
	waitFor(t, a, func(v screen) bool { return v.Outgoing != nil && v.Outgoing.State == "active" })
	first := b.snapshot()
	if first.Incoming.Automatic || len(first.Known) != 1 || first.Known[0].Access == nil ||
		*first.Known[0].Access != (accessView{Mib: 2, Seconds: 90, Link: "test"}) {
		t.Fatal("wrong saved scope")
	}
	b.action(command{Op: "reset"})
	waitFor(t, a, func(v screen) bool { return v.Outgoing == nil })

	restarted := newAgent(owner, a.worker)
	t.Cleanup(func() { restarted.action(command{Op: "reset"}) })
	v := restarted.snapshot()
	if v.Offer || v.Browse || v.Incoming != nil || len(v.Known) != 1 || v.Known[0].Access == nil {
		t.Fatal("restart must keep the rule and start offline")
	}
	r = provide(t, restarted)
	a.mu.Lock()
	a.startReviewLocked([]route{r}, command{Mib: 1, Seconds: 45})
	a.mu.Unlock()
	out := waitFor(t, a, func(v screen) bool { return v.Outgoing != nil && v.Outgoing.State == "verify" }).Outgoing
	if restarted.snapshot().Incoming != nil {
		t.Fatal("no approval may precede the request")
	}
	a.action(command{Op: "confirm", Id: out.Id})
	current := waitFor(t, restarted, func(v screen) bool { return v.Incoming != nil }).Incoming
	if !current.Automatic || current.State == "pending" || current.Mib != 1 || current.Seconds != 45 {
		t.Fatal("current request did not use the saved limits")
	}
	waitFor(t, a, func(v screen) bool { return v.Outgoing != nil && v.Outgoing.State == "active" })
	verify(t, a, out.Id)
	restarted.action(command{Op: "revokeAccess", Fingerprint: in.Fingerprint})
	waitFor(t, a, func(v screen) bool { return v.Outgoing == nil })
	v = restarted.snapshot()
	if v.Incoming != nil || len(v.Known) != 1 || v.Known[0].Access != nil || v.Known[0].Blocked {
		t.Fatal("revocation must stop the grant and preserve pairing")
	}
	if next := newAgent(owner, a.worker).snapshot(); len(next.Known) != 1 || next.Known[0].Access != nil {
		t.Fatal("revoked rule returned after restart")
	}
}

func TestPolicyScope(t *testing.T) {
	c := workload("allow", "moe", "", 32, true)
	d, pin := policyWithGrant(t, c)
	a := newAgent(d, "")
	a.offer, a.enabled["test"], a.enabled["other"] = true, true, true
	s := a.newSession(pin, "test", 16, 60)
	defer s.cancel()
	s.Workload, s.Adaptive, s.State = "moe", true, "pending"
	a.in = s
	allow, ok := a.savedApprovalLocked(s)
	if !ok || allow.Mib != 16 || allow.Seconds != 60 || !allow.Model || !allow.Cpu || allow.Gpu {
		t.Fatal("missing explicit compute scope")
	}
	for _, change := range []func(*session){
		func(q *session) { q.Fingerprint = loadRecord(generate()).fingerprint },
		func(q *session) { q.controlLink = "other" },
		func(q *session) { q.Mib = 33 },
		func(q *session) { q.Seconds = 121 },
		func(q *session) { q.Adaptive = false },
		func(q *session) { q.Workload, q.Adaptive = "blocks", false },
	} {
		q := *s
		change(&q)
		if _, ok := a.savedApprovalLocked(&q); ok {
			t.Fatal("out-of-scope request was approved")
		}
	}
	original := a.me.access[pin]
	for _, change := range []func(*accessRule){
		func(q *accessRule) { q.Model = false },
		func(q *accessRule) { q.Cpu = false },
		func(q *accessRule) { q.Gpu = true },
		func(q *accessRule) { q.Revision = "other" },
	} {
		rule := original
		change(&rule)
		a.me.access[pin] = rule
		if _, ok := a.savedApprovalLocked(s); ok {
			t.Fatal("invalid permission or changed revision was accepted")
		}
	}
	a.me.access[pin] = original
	a.pressureSamples = 1
	a.approveLocked(s, allow, true)
	if s.State != "pending" || s.Automatic {
		t.Fatal("automatic offer ignored pressure")
	}
	a.pressureSamples = 0
	a.approveLocked(s, allow, true)
	if !s.Automatic || !s.allowsLink("test") || s.allowsLink("other") {
		t.Fatal("saved grant could escape its link")
	}
	a.pressureSamples = 1
	if a.admitLocked(s) {
		t.Fatal("activation ignored new pressure")
	}
}

func TestPolicyLegacyAndRollback(t *testing.T) {
	for _, op := range []string{"forget", "revokeAccess", "block"} {
		t.Run(op, func(t *testing.T) {
			d, pin := policyWithGrant(t, workload("allow", "blocks", "", 1, false))
			previous, err := os.ReadFile(d.path)
			if err != nil {
				t.Fatal(err)
			}
			var legacy map[string]bool
			if json.Unmarshal(previous, &legacy) == nil {
				t.Fatal("an older agent could ignore an active approval")
			}
			if info, err := os.Stat(d.path); err != nil || runtime.GOOS != "windows" && info.Mode().Perm()&0077 != 0 {
				t.Fatal("peer decisions must be private")
			}
			a, stale := newAgent(d, ""), newAgent(d, "")
			a.in = a.newSession(pin, "test", 1, 60)
			a.out = []*session{a.newSession(pin, "test", 1, 60)}
			defer a.action(command{Op: "reset"})
			a.action(command{Op: op, Fingerprint: pin})
			if a.in != nil || (len(a.out) > 0) != (op == "revokeAccess") {
				t.Fatal("wrong direction stopped")
			}
			reopened := newAgent(d, "")
			blocked, paired := reopened.known[pin]
			if paired != (op != "forget") || blocked != (op == "block") || len(reopened.me.access) != 0 {
				t.Fatal("wrong persisted decision")
			}
			if stale.me.current() || stale.me.save(stale.known) {
				t.Fatal("an older agent overwrote a newer decision")
			}
			if os.WriteFile(d.path, previous, 0600) != nil || len(newAgent(d, "").me.access) != 0 {
				t.Fatal("restoring an old peer file re-enabled access")
			}
		})
	}
}

func TestPolicyIdentityAndScopePrivacy(t *testing.T) {
	c := expertCommand("allow", "")
	d, pin := policyWithGrant(t, c)
	a := newAgent(d, "")
	v := a.snapshot()
	data, err := json.Marshal(v)
	if err != nil || bytes.Contains(data, []byte("owner-private")) || bytes.Contains(data, []byte("environment")) ||
		len(v.Known) != 1 || v.Known[0].Access == nil || v.Known[0].Access.Workload != "qwen" {
		t.Fatal("snapshot exposed private data or omitted public scope")
	}
	a.offer, a.enabled["test"] = true, true
	a.in = a.newSession(pin, "test", 384, 120)
	defer a.in.cancel()
	a.in.Workload, a.in.State = "qwen", "pending"
	allow, ok := a.savedApprovalLocked(a.in)
	if !ok || !allow.Gpu || !allow.Cpu || !allow.Model || a.me.access[pin].Revision == revision("qwen") {
		t.Fatal("saved local approval missing")
	}
	a.approveLocked(a.in, allow, true)
	if a.in.State != "pending" {
		t.Fatal("missing bundled worker allowed")
	}
	other := loadRecord(generate())
	other.path = d.path
	if other.peers() != nil || len(other.access) != 0 {
		t.Fatal("approval followed a different local certificate")
	}
	if strictJSON([]byte(`{"op":"request","remember":true}`), &packet{}) == nil {
		t.Fatal("peer selected the local persistence setting")
	}
}

func TestPolicyRetiresOnlyPythonApprovals(t *testing.T) {
	d := policyOwner(t)
	db := d.peers()
	old := loadRecord(generate()).fingerprint
	storage := loadRecord(generate()).fingerprint
	blocked := loadRecord(generate()).fingerprint
	db[old], db[storage], db[blocked] = false, false, true
	legacy := ruleFor(expertCommand("allow", ""), "test")
	legacy.Revision = "qwen3-mlx-q4-v1"
	legacy.LegacyEnvironment = filepath.Join(t.TempDir(), "owner-private")
	d.access[old] = legacy
	d.access[storage] = ruleFor(workload("allow", "blocks", "", 16, false), "test")
	if !d.save(db) {
		t.Fatal("cannot create previous-version decisions")
	}
	a := newAgent(d, "")
	if len(a.known) != 3 || a.known[old] || !a.known[blocked] ||
		len(a.me.access) != 1 || a.me.access[storage] != d.access[storage] {
		t.Fatal("legacy approval survived or unrelated permissions changed")
	}
	a.offer, a.enabled["test"] = true, true
	s := a.newSession(old, "test", 384, 120)
	defer s.cancel()
	s.Workload, s.State = "qwen", "pending"
	if _, ok := a.savedApprovalLocked(s); ok {
		t.Fatal("legacy Python consent authorized the native helper")
	}
	store := a.newSession(storage, "test", 16, 120)
	defer store.cancel()
	store.Workload, store.State = "blocks", "pending"
	if _, ok := a.savedApprovalLocked(store); !ok {
		t.Fatal("storage approval no longer applies")
	}
	a.me.access[old] = legacy
	if _, ok := a.savedApprovalLocked(s); ok {
		t.Fatal("old backend revision still authorized")
	}
	delete(a.me.access, old)
	if !a.me.save(a.known) {
		t.Fatal("could not save updated permissions")
	}
	raw, err := os.ReadFile(d.path)
	if err != nil || bytes.Contains(raw, []byte("owner-private")) || bytes.Contains(raw, []byte("environment")) {
		t.Fatal("obsolete worker path persisted")
	}
}

func TestPolicyTemporaryIdentity(t *testing.T) {
	a := newAgent(loadRecord(generate()), "")
	a.offer, a.enabled["test"] = true, true
	a.in = a.newSession(loadRecord(generate()).fingerprint, "test", 1, 60)
	defer a.in.cancel()
	a.in.State = "pending"
	a.action(command{Op: "allow", Id: a.in.Id, Mib: 1, Seconds: 60, Remember: true})
	if a.in.State != "pending" || len(a.me.access) != 0 {
		t.Fatal("temporary identity retained a grant")
	}
	a.sdkLinks = map[string]string{}
	if s := a.snapshot(); s.Persistent || !s.CallerPersistent || s.Hardware.AvailableMiB != s.Budget.AvailableMiB {
		t.Fatal("incorrect SDK identity or budget fields")
	}
}

func TestPolicyRetryAfterWriteFailure(t *testing.T) {
	for _, op := range []string{"forget", "revokeAccess", "block"} {
		t.Run(op, func(t *testing.T) {
			d, pin := policyWithGrant(t, workload("allow", "blocks", "", 1, false))
			a := newAgent(d, "")
			a.offer, a.enabled["test"] = true, true
			s := a.newSession(pin, "test", 1, 60)
			s.Workload, s.State, s.Automatic = "blocks", "active", true
			a.in = s
			// Simulate failure before the commit marker can be removed.
			lock, err := lockDecisions(d.path + ".lock")
			if err != nil {
				t.Fatal(err)
			}
			a.action(command{Op: op, Fingerprint: pin})
			lock.Close()
			if a.in != nil || s.ctx.Err() == nil || !a.me.current() {
				t.Fatal("grant still active or fixture changed the on-disk state")
			}
			repeat := a.newSession(pin, "test", 1, 60)
			repeat.Workload = "blocks"
			defer repeat.cancel()
			if _, ok := a.savedApprovalLocked(repeat); ok || a.deniedLocked(pin) != (op != "revokeAccess") {
				t.Fatal("an unsaved restriction was ignored")
			}
			a.action(command{Op: "reset"})
			v := a.snapshot()
			if v.AccessError == "" || !v.RetryAccess || v.AccessError != v.Notice ||
				len(v.Known) != 1 || v.Known[0].Access == nil || v.Known[0].Blocked {
				t.Fatal("owner cannot see the previous rule or retry the failed change")
			}
			a.action(command{Op: "retryAccess"})
			if v := a.snapshot(); v.AccessError != "" || v.RetryAccess {
				t.Fatal("retry failed after storage recovered")
			}
			reopened := newAgent(d, "")
			blocked, paired := reopened.known[pin]
			if paired != (op != "forget") || blocked != (op == "block") || len(reopened.me.access) != 0 {
				t.Fatal("retry did not persist across restart")
			}
		})
	}
}

func TestPolicyFailedReplacement(t *testing.T) {
	d, pin := policyWithGrant(t, workload("allow", "blocks", "", 1, false))
	a := newAgent(d, "")
	s := a.newSession(pin, "test", 2, 60)
	defer s.cancel()
	r := ruleFor(workload("allow", "blocks", "", 2, false), "test")
	s.remember = &r
	lock, err := lockDecisions(d.path + ".lock")
	if err != nil {
		t.Fatal(err)
	}
	a.rememberLocked(s)
	lock.Close()
	v := a.snapshot()
	if v.AccessError == "" || v.RetryAccess || len(v.Known) != 1 || v.Known[0].Access == nil || v.Known[0].Access.Mib != 1 {
		t.Fatal("failed replacement appeared saved or queued a new grant")
	}
	a.action(command{Op: "retryAccess"})
	if a.snapshot().AccessError == "" || newAgent(d, "").me.access[pin].Mib != 1 {
		t.Fatal("retried a grant instead of a restriction")
	}
}

func TestPolicyConfigurationAcknowledgement(t *testing.T) {
	a := newAgent(loadRecord(generate()), "")
	if a.snapshot().ConfigID != 0 {
		t.Fatal("unexpected startup acknowledgement")
	}
	a.action(command{Op: "configure", Limit: 12, ConfigID: 1})
	if v := a.snapshot(); v.ConfigID != 1 || v.Limit != 12 {
		t.Fatal("missing configuration acknowledgement")
	}
	a.action(command{Op: "reset", ConfigID: 2})
	a.action(command{Op: "reset"})
	if v := a.snapshot(); v.ConfigID != 2 || v.Offer || v.Browse {
		t.Fatal("reset acknowledgement was lost")
	}
	if strictJSON([]byte(`{"op":"request","configID":7}`), &packet{}) == nil {
		t.Fatal("desktop acknowledgement appeared in peer protocol")
	}
}

func TestPolicyLeaseStartsAtAcceptance(t *testing.T) {
	for _, reduced := range []bool{false, true} {
		a := newAgent(loadRecord(generate()), "")
		s := a.newSession(loadRecord(generate()).fingerprint, "test", 1, 120)
		defer s.cancel()
		s.State, s.routes = "waiting", []route{{}} // No profile route.
		a.out = []*session{s}
		offer := s.terms("offer")
		if reduced {
			offer.Seconds = 30
		}
		if !a.transition(s, offer, false) {
			t.Fatal("unexpected offer failure")
		}
		if reduced {
			if !s.leaseEnd.IsZero() {
				t.Fatal("a reduced offer started the lease before acceptance")
			}
			a.action(command{Op: "accept", Id: s.Id})
		}
		if !s.accepted || s.leaseEnd.IsZero() || s.deadline.After(s.leaseEnd) || time.Until(s.deadline) > reviewTime {
			t.Fatal("startup wait is unbounded")
		}
		// Model an already spent interval without waiting for a real worker.
		s.leaseEnd = s.leaseEnd.Add(-12 * time.Second)
		s.deadline = minTime(s.deadline, s.leaseEnd)
		if !a.transition(s, s.terms("ready"), false) || !s.deadline.Equal(s.leaseEnd) ||
			a.snapshot().Outgoing.Remaining > offer.Seconds-12 {
			t.Fatal("readiness restored elapsed startup time")
		}
	}
}
