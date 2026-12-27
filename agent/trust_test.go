package main

import (
	"bytes"
	"encoding/json"
	"testing"
	"time"
)

func TestTrustPromotion(t *testing.T) {
	d, pin := policyWithGrant(t, workload("allow", "blocks", "", 4, false))
	a := newAgent(d, "")
	other := loadRecord(generate()).fingerprint
	a.action(command{Op: "trust", Fingerprint: other})
	if len(a.me.access) != 1 || a.me.access[pin].Trusted {
		t.Fatal("unknown peer gained permission")
	}
	for _, c := range []command{{Op: "trust", Fingerprint: pin}, {Op: "snapshot", Trust: true}} {
		if a.handle(t.Context(), query{command: c}, &reply{}) == nil {
			t.Fatal("outbound SDK gained local trust controls")
		}
	}
	a.action(command{Op: "trust", Fingerprint: pin})
	restart := newAgent(d, "")
	v := restart.snapshot()
	if v.Offer || v.Browse || len(v.Known) != 1 || v.Known[0].Access == nil ||
		*v.Known[0].Access != (accessView{Trusted: true, Workload: "blocks"}) {
		t.Fatal("trust changed scope or enabled sharing after restart")
	}
	s := restart.newSession(pin, "second", 448, 600)
	defer s.cancel()
	s.Workload = "stage"
	for _, offer := range []bool{false, true} {
		restart.offer = offer
		if _, ok := restart.savedApprovalLocked(s); ok {
			t.Fatal("trust enabled an unavailable interface")
		}
	}
	restart.enabled["second"] = true
	for _, name := range []string{"", "blocks", "moe", "qwen", "stage", "future"} {
		s.Workload, s.Adaptive = name, name == "moe"
		c, ok := restart.savedApprovalLocked(s)
		if ok != (name != "future") || ok && (!c.Trust || !c.permits(name, s.Adaptive, s.Mib) || c.Mib != s.Mib || c.Seconds != s.Seconds) {
			t.Fatal("trust did not match the fixed catalog")
		}
	}
	s.Workload, s.Adaptive = "blocks", false
	bad := trustedRule()
	bad.Revision = "future"
	restart.me.access[pin] = bad
	if _, ok := restart.savedApprovalLocked(s); ok {
		t.Fatal("accepted a different trust revision")
	}
	restart.action(command{Op: "block", Fingerprint: pin})
	restart.action(command{Op: "trust", Fingerprint: pin})
	again := newAgent(d, "")
	if !again.known[pin] || len(again.me.access) != 0 {
		t.Fatal("promotion bypassed a block")
	}
	temp := newAgent(loadRecord(generate()), "")
	temp.known[pin] = false
	temp.action(command{Op: "trust", Fingerprint: pin})
	if len(temp.me.access) != 0 {
		t.Fatal("temporary identity persisted a trusted peer")
	}
}

func TestTrustHandshake(t *testing.T) {
	for _, tc := range []struct{ capable, want, trusted, open, valid bool }{
		{false, true, false, false, true},
		{false, true, true, true, false},
		{true, false, true, true, false},
		{true, true, false, true, false},
		{true, true, false, false, true},
		{true, false, true, false, true},
		{true, true, true, true, true},
	} {
		a := newAgent(loadRecord(generate()), "")
		s := a.newSession("peer", "test", 4, 60)
		defer s.cancel()
		s.State, s.wireTrust, s.RequestedUnlimited = "waiting", tc.capable, tc.want
		s.routes = []route{{}}
		a.out = []*session{s}
		req := s.terms("request")
		if req.Trusted || req.Unlimited != (tc.capable && tc.want) || req.TrustV1 != tc.capable {
			t.Fatal("request altered duration preference")
		}
		if !tc.capable {
			data, _ := json.Marshal(req)
			if bytes.Contains(data, []byte("trust")) || bytes.Contains(data, []byte("unlimited")) {
				t.Fatal("extended legacy packet")
			}
		}
		offer := s.terms("offer")
		offer.Trusted, offer.Unlimited = tc.trusted, tc.open
		if a.transition(s, offer, false) != tc.valid {
			t.Fatal("invalid duration negotiation")
		}
		if !tc.valid {
			continue
		}
		accept := <-s.send
		if accept.Unlimited != tc.open || accept.Trusted != tc.trusted || s.deadline.IsZero() || time.Until(s.deadline) > reviewTime {
			t.Fatal("acceptance did not echo the offer or lost the startup deadline")
		}
		bad := s.terms("ready")
		bad.Unlimited = !tc.open
		if a.transition(s, bad, false) || !a.transition(s, s.terms("ready"), false) || s.deadline.IsZero() != tc.open {
			t.Fatal("readiness changed the negotiated lifetime")
		}
	}
}

func TestTrustReducedOfferDuration(t *testing.T) {
	for _, open := range []bool{false, true} {
		a := newAgent(loadRecord(generate()), "")
		s := a.newSession("peer", "test", 4, 60)
		defer s.cancel()
		s.State, s.wireTrust, s.RequestedUnlimited = "waiting", true, true
		s.routes = []route{{}}
		a.out = []*session{s}
		offer := s.terms("offer")
		offer.Mib, offer.Trusted, offer.Unlimited = 2, true, open
		if !a.transition(s, offer, false) {
			t.Fatal("expected reduced offer")
		}
		v := a.snapshot().Outgoing
		if v.State != "offer" || !v.RequestedUnlimited || !v.Trusted || v.Unlimited != open ||
			v.Mib != 2 || v.Remaining < 1 || v.Remaining > int(reviewTime.Seconds()) {
			t.Fatal("offer must show the negotiated duration and preserve the decision deadline")
		}
	}
}

func TestTrustRequiresExplicitApproval(t *testing.T) {
	pin := loadRecord(generate()).fingerprint
	d := policyOwner(t)
	a := newAgent(d, "")
	a.offer, a.enabled["test"] = true, true
	s := a.newSession(pin, "test", 16, 60)
	defer s.cancel()
	a.in = s
	s.Workload, s.State, s.wireTrust, s.RequestedUnlimited = "moe", "pending", true, true
	allow := workload("allow", "moe", s.Id, 16, false)
	allow.Seconds, allow.Trust = 60, true
	a.action(allow)
	allow.Remember, allow.Cpu = true, false
	a.action(allow)
	if s.State != "pending" || s.remember != nil || s.Trusted || s.Unlimited {
		t.Fatal("trust bypassed explicit approval or workload consent")
	}
	allow.Cpu, allow.Trust, allow.Unlimited = true, false, true
	a.action(allow)
	if s.State != "waiting" || s.remember == nil || s.remember.Trusted || s.Trusted || s.Unlimited {
		t.Fatal("ordinary saved permission became broad or open-ended")
	}
}

func TestTrustAdmissionAndSaveFailure(t *testing.T) {
	d := policyOwner(t)
	a := newAgent(d, "")
	a.offer, a.enabled["test"], a.limit = true, true, 1
	s := a.newSession(loadRecord(generate()).fingerprint, "test", 2, 60)
	defer s.cancel()
	a.in = s
	s.Workload, s.State, s.wireTrust, s.RequestedUnlimited = "blocks", "pending", true, true
	c := command{Op: "allow", Workload: "blocks", Id: s.Id, Mib: 2, Seconds: 60, Remember: true, Trust: true}
	a.action(c)
	if s.State != "pending" || s.remember != nil {
		t.Fatal("trust bypassed the owner limit")
	}
	c.Mib = 1
	a.pressureSamples = 1
	a.action(c)
	if s.State != "pending" || s.remember != nil {
		t.Fatal("trust bypassed memory pressure")
	}
	a.pressureSamples = 0
	a.action(c)
	if s.State != "waiting" || !s.Trusted || !s.Unlimited || len(a.me.access) != 0 {
		t.Fatal("wrong trust state before acceptance")
	}
	offer := <-s.send
	if !offer.Unlimited || !offer.Trusted || offer.Mib != 1 {
		t.Fatal("wrong reduced offer")
	}
	accept := s.terms("accept")
	accept.Unlimited = false
	if a.transition(s, accept, true) {
		t.Fatal("provider accepted a change to the lifetime")
	}
	// Simulate failure after readiness but before the new decision is durable.
	lock, err := lockDecisions(d.path + ".lock")
	if err != nil {
		t.Fatal("cannot simulate a concurrent writer")
	}
	defer lock.Close()
	s.accepted, s.deadline = true, time.Time{}
	a.providerReadyLocked(s)
	if a.in != nil || s.ctx.Err() == nil || len(s.send) != 0 || a.accessError == "" || len(newAgent(d, "").me.access) != 0 {
		t.Fatal("trust survived a failed save or readiness was acknowledged")
	}
}

// Connect over loopback with a temporary identity and isolated pairing file.
func TestTrustedSessions(t *testing.T) {
	client := testAgent(t)
	owner := policyOwner(t)
	grant := func(kind string, mib, seconds int, want, first bool) (*agent, string) {
		t.Helper()
		b := newAgent(owner, client.worker)
		if mlxWorkload(kind) {
			b.expert = expertFixturePath(t, "normal")
		}
		t.Cleanup(func() { b.action(command{Op: "reset"}) })
		if v := b.snapshot(); v.Offer || v.Incoming != nil {
			t.Fatal("restart resumed sharing")
		}
		r := provide(t, b)
		c := workload("request", kind, "", mib, false)
		c.Seconds, c.Unlimited = seconds, want
		if mlxWorkload(kind) {
			c.Model, c.Cpu, c.Gpu = true, true, true
		}
		client.mu.Lock()
		client.startReviewLocked([]route{r}, c)
		client.mu.Unlock()
		out := waitFor(t, client, func(v screen) bool { return v.Outgoing != nil && v.Outgoing.State == "verify" }).Outgoing
		if out.RequestedUnlimited != want || out.Unlimited || out.Fingerprint != b.me.fingerprint {
			t.Fatal("wrong review scope")
		}
		c.Op, c.Id = "confirm", out.Id
		invoke(t, client, query{command: c})
		if first {
			in := waitFor(t, b, func(v screen) bool { return v.Incoming != nil }).Incoming
			if in.State != "pending" || in.RequestedUnlimited != want || in.Unlimited || in.Trusted || in.Fingerprint != client.me.fingerprint {
				t.Fatal("first approval missing")
			}
			c.Op, c.Id, c.Trust, c.Remember, c.Unlimited = "allow", in.Id, true, true, false
			b.action(c)
		}
		out = waitFor(t, client, func(v screen) bool { return v.Outgoing != nil && v.Outgoing.State == "active" }).Outgoing
		v := b.snapshot()
		if v.Incoming == nil || v.Incoming.Automatic == first || len(v.Known) != 1 ||
			v.Known[0].Access == nil || !v.Known[0].Access.Trusted {
			t.Fatal("trust was not committed or reused")
		}
		for _, x := range []*sessionView{out, v.Incoming} {
			if x.Unlimited != want || !x.Trusted || x.Seconds != seconds || (x.Remaining == 0) != want {
				t.Fatal("both owners must agree on the visible duration")
			}
		}
		return b, out.Id
	}
	disconnected := func() { waitFor(t, client, func(v screen) bool { return v.Outgoing == nil }) }
	b, id := grant("blocks", 1, 1, true, true)
	b.mu.Lock()
	w := b.in.worker
	b.mu.Unlock()
	if w == nil || w.cmd.Args[2] != "session" {
		t.Fatal("worker received a finite lifetime")
	}
	block := invoke(t, client, query{command: command{Op: "allocate", Id: id}, Size: 4}).Block
	invoke(t, client, query{command: command{Op: "write", Id: id}, Block: block, Size: 4, Data: []byte("test")})
	time.Sleep(1100 * time.Millisecond)
	got := invoke(t, client, query{command: command{Op: "read", Id: id}, Block: block, Size: 4})
	if string(got.Data) != "test" {
		t.Fatal("open-ended grant failed after the fallback duration")
	}
	b.action(command{Op: "reset"})
	disconnected()
	select {
	case <-w.exited:
	case <-time.After(5 * time.Second):
		t.Fatal("worker survived reset")
	}
	b, _ = grant("blocks", 1, 60, false, false)
	b.mu.Lock()
	w = b.in.worker
	b.mu.Unlock()
	if w == nil || w.cmd.Args[2] == "session" {
		t.Fatal("timed request gained an open-ended worker")
	}
	b.action(command{Op: "reset"})
	disconnected()
	if expertSupported {
		for _, kind := range []string{"qwen", "stage"} {
			b, id = grant(kind, 448, 1, true, false)
			body := []byte{1, 1}
			if kind == "stage" {
				body = []byte{5, 1}
			}
			if !bytes.Equal(invoke(t, client, query{command: command{Op: "expert", Id: id}, Data: body}).Data, []byte{1}) {
				t.Fatal("trusted MLX worker failed to initialize")
			}
			b.mu.Lock()
			engine := b.in.compute
			b.mu.Unlock()
			// A lost link must end even an unlimited grant.
			b.mu.Lock()
			b.reconcileLocked(nil)
			b.mu.Unlock()
			disconnected()
			select {
			case <-engine.done:
			case <-time.After(5 * time.Second):
				t.Fatal("worker survived link loss")
			}
		}
	}
	b, id = grant("moe", 16, 1, true, false)
	b.mu.Lock()
	worker := b.in.compute
	b.mu.Unlock()
	if len(invoke(t, client, query{command: command{Op: "predict", Id: id}, Tokens: []int{1, 2}}).Tokens) != 2 {
		t.Fatal("open-ended CPU session failed")
	}
	b.action(command{Op: "revokeAccess", Fingerprint: client.me.fingerprint})
	disconnected()
	select {
	case <-worker.done:
	case <-time.After(5 * time.Second):
		t.Fatal("CPU worker survived revocation")
	}
	if v := newAgent(owner, "").snapshot(); len(v.Known) != 1 || v.Known[0].Access != nil {
		t.Fatal("trust returned after revocation")
	}
}
