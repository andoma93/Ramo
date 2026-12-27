package main

import (
	"context"
	"net"
	"net/netip"
	"os"
	"strings"
	"testing"
	"time"
)

func testAgent(t *testing.T) *agent {
	t.Helper()
	path := os.Getenv("RAMO_WORKER")
	if path == "" {
		t.Skip("Set RAMO_WORKER to the release worker to run integration tests.")
	}
	a := newAgent(loadRecord(generate()), path)
	t.Cleanup(func() { a.action(command{Op: "reset"}) })
	return a
}
func provide(t *testing.T, a *agent) route {
	t.Helper()
	l, e := net.Listen("tcp4", "127.0.0.1:0")
	if e != nil {
		t.Fatal(e)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(func() { cancel(); l.Close() })
	a.mu.Lock()
	a.offer = true
	a.enabled["test"] = true
	a.mu.Unlock()
	go func() {
		for {
			c, e := l.Accept()
			if e != nil {
				return
			}
			go a.serve(ctx, c, "test")
		}
	}()
	addr := l.Addr().(*net.TCPAddr).AddrPort()
	return route{ctx, "test", 0, addr.Addr(), addr, a.run}
}
func waitFor(t *testing.T, a *agent, done func(screen) bool) screen {
	t.Helper()
	end := time.Now().Add(35 * time.Second)
	for {
		v := a.snapshot()
		if done(v) {
			return v
		}
		if time.Now().After(end) {
			t.Fatalf("timeout: notice=%s incoming=%+v outgoing=%+v", v.Notice, v.Incoming, v.Outgoing)
		}
		time.Sleep(2 * time.Millisecond)
	}
}
func review(t *testing.T, a, b *agent, r route, mib int) *sessionView {
	t.Helper()
	a.mu.Lock()
	a.startReviewLocked([]route{r}, command{Mib: mib, Seconds: 600})
	a.mu.Unlock()
	out := waitFor(t, a, func(v screen) bool { return v.Outgoing != nil && v.Outgoing.State == "verify" }).Outgoing
	if out.Fingerprint != b.me.fingerprint {
		t.Fatal("provider mismatch")
	}
	a.action(command{Op: "confirm", Id: out.Id})
	in := waitFor(t, b, func(v screen) bool { return v.Incoming != nil && v.Incoming.State == "pending" }).Incoming
	if in.Fingerprint != a.me.fingerprint {
		t.Fatal("requester mismatch")
	}
	return in
}
func grant(t *testing.T, a, b *agent, r route, mib int) string {
	t.Helper()
	in := review(t, a, b, r, mib)
	b.action(command{Op: "allow", Id: in.Id, Mib: mib, Seconds: 600})
	return waitFor(t, a, func(v screen) bool { return v.Outgoing != nil && v.Outgoing.State == "active" }).Outgoing.Id
}
func verify(t *testing.T, a *agent, id string) {
	t.Helper()
	a.action(command{Op: "test", Id: id})
	v := waitFor(t, a, func(v screen) bool { return v.Outgoing == nil || v.Outgoing.State == "active" })
	if v.Outgoing == nil || v.Outgoing.Used != 0 || !strings.Contains(v.Outgoing.Result, "verified byte for byte") {
		t.Fatalf("verification failed: %s", v.Notice)
	}
	t.Log(v.Outgoing.Result)
}

func TestFullTransfer(t *testing.T) {
	a, b := testAgent(t), testAgent(t)
	id := grant(t, a, b, provide(t, b), 256)
	b.mu.Lock()
	original := b.in.worker
	b.mu.Unlock()
	verify(t, a, id)
	select {
	case <-original.exited:
	default:
		t.Fatal("large allocation worker was retained after release")
	}
	if b.snapshot().Incoming.Used != 0 {
		t.Fatal("allocation survived release")
	}
	a.action(command{Op: "close", Id: id})
	a.action(command{Op: "close", Id: id})
	waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
}

func TestReciprocalRevocation(t *testing.T) {
	a, b := testAgent(t), testAgent(t)
	ra, rb := provide(t, a), provide(t, b)
	one := grant(t, a, b, rb, 256)
	two := grant(t, b, a, ra, 1)
	a.action(command{Op: "test", Id: one})
	in := waitFor(t, b, func(v screen) bool { return v.Incoming != nil && v.Incoming.Used > 0 }).Incoming
	b.action(command{Op: "close", Id: in.Id})
	waitFor(t, a, func(v screen) bool { return v.Outgoing == nil })
	if b.snapshot().Incoming != nil {
		t.Fatal("revocation failed")
	}
	verify(t, b, two)
}

func TestReducedGrantAndWorkerLoss(t *testing.T) {
	a, b := testAgent(t), testAgent(t)
	in := review(t, a, b, provide(t, b), 4)
	b.action(command{Op: "allow", Id: in.Id, Mib: 5, Seconds: 50})
	if b.snapshot().Incoming.State != "pending" {
		t.Fatal("larger offer allowed")
	}
	b.action(command{Op: "allow", Id: in.Id, Mib: 2, Seconds: 50})
	out := waitFor(t, a, func(v screen) bool { return v.Outgoing != nil && v.Outgoing.State == "offer" }).Outgoing
	if out.Mib != 2 || out.Seconds != 50 || b.snapshot().Incoming.Used != 0 {
		t.Fatal("bad reduction")
	}
	a.action(command{Op: "accept", Id: out.Id})
	waitFor(t, a, func(v screen) bool { return v.Outgoing != nil && v.Outgoing.State == "active" })
	verify(t, a, out.Id)
	b.mu.Lock()
	w := b.in.worker
	b.mu.Unlock()
	if err := w.cmd.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	waitFor(t, a, func(v screen) bool { return v.Outgoing == nil })
	if b.snapshot().Incoming != nil {
		t.Fatal("dead worker retained a grant")
	}
}
func TestNetworkFrames(t *testing.T) {
	a, b := testAgent(t), testAgent(t)
	grant(t, a, b, provide(t, b), 1)
	a.mu.Lock()
	s := a.out[0]
	a.mu.Unlock()
	c, _, _ := a.openData(s)
	if c == nil {
		t.Fatal("missing data channel")
	}
	defer c.Close()
	l := lease{c, MiB}
	if r, e := l.call(frame(allocate, 1, 0, MiB+1), nil); e == nil || r[0] != 2 || r.used() != 0 {
		t.Fatal("one extra byte accepted")
	}
	if _, e := l.call(frame(allocate, 2, 0, MiB), nil); e != nil {
		t.Fatal(e)
	}
	if _, e := l.call(frame(write, 2, 0, 1), []byte{7}); e != nil {
		t.Fatal(e)
	}
	if r, e := l.call(frame(read, 2, 0, 1), []byte{0}); e == nil || r[0] != 3 {
		t.Fatal("incomplete write visible")
	}
	b.mu.Lock()
	w := b.in.worker
	b.mu.Unlock()
	start := time.Now()
	c.Close()
	waitFor(t, a, func(v screen) bool { return v.Outgoing == nil })
	select {
	case <-w.exited:
		t.Log("worker reclaimed after link loss", time.Since(start))
	case <-time.After(15 * time.Second):
		t.Fatal("worker leaked")
	}
}

func TestStaleApprovalAndFreshConsent(t *testing.T) {
	a, b := testAgent(t), testAgent(t)
	r := provide(t, b)
	id := grant(t, a, b, r, 1)
	old := b.snapshot().Incoming.Id
	a.action(command{Op: "close", Id: id})
	waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
	b.mu.Lock()
	b.lastPrompt = time.Time{}
	b.mu.Unlock()
	in := review(t, a, b, r, 1)
	if !in.Known || old == in.Id {
		t.Fatal("pairing or id error")
	}
	b.action(command{Op: "allow", Id: old, Mib: 1, Seconds: 30})
	if b.snapshot().Incoming.State != "pending" {
		t.Fatal("stale approval worked")
	}
	b.mu.Lock()
	b.in.deadline = time.Now().Add(-time.Second)
	b.mu.Unlock()
	b.action(command{Op: "allow", Id: in.Id, Mib: 1, Seconds: 30})
	b.mu.Lock()
	b.endLocked(b.in, "Expired")
	b.mu.Unlock()
	waitFor(t, a, func(v screen) bool { return v.Outgoing == nil })
	b.action(command{Op: "block", Fingerprint: in.Fingerprint})
	if !b.snapshot().Known[0].Blocked {
		t.Fatal("block failed")
	}
	b.action(command{Op: "forget", Fingerprint: in.Fingerprint})
	if len(b.snapshot().Known) != 0 {
		t.Fatal("forget failed")
	}
}
func TestResetDuringTransfer(t *testing.T) {
	a, b := testAgent(t), testAgent(t)
	id := grant(t, a, b, provide(t, b), 256)
	a.action(command{Op: "test", Id: id})
	waitFor(t, b, func(v screen) bool { return v.Incoming != nil && v.Incoming.Used > 0 })
	b.action(command{Op: "reset"})
	waitFor(t, a, func(v screen) bool { return v.Outgoing == nil })
	if v := b.snapshot(); v.Incoming != nil || v.Offer || v.Browse {
		t.Fatal("reset failed")
	}
}
func TestLocalAddresses(t *testing.T) {
	n := network{iface: net.Interface{Name: "test"}, prefixes: []netip.Prefix{netip.MustParsePrefix("fe80::1/64"), netip.MustParsePrefix("10.0.0.1/24")}}
	for _, ip := range []string{"fe80::2%test", "fe80::2", "10.0.0.2"} {
		r, ok := n.find(netip.MustParseAddr(ip), 1234, "")
		if !ok || r.source.Is6() && r.target.Addr().Zone() != "test" {
			t.Fatal("valid route refused")
		}
	}
	for _, ip := range []string{"fe80::2%other", "10.0.1.1", "10.0.0.255", "224.0.0.1", "::1", "203.0.113.1"} {
		if _, ok := n.find(netip.MustParseAddr(ip), 1234, ""); ok {
			t.Fatal("out of scope address accepted")
		}
	}
}

func TestOnLinkDiscovery(t *testing.T) {
	link := os.Getenv("RAMO_TEST_LINK")
	if link == "" {
		t.Skip("Select one trusted interface explicitly for the multicast smoke test.")
	}
	a, b := testAgent(t), testAgent(t)
	for _, p := range []*agent{a, b} {
		p.action(command{Op: "configure", Links: []string{link}, Offer: true, Browse: true, Limit: 256})
		if !p.snapshot().Offer {
			t.Fatal("test interface unavailable")
		}
	}
	for _, pair := range [][2]*agent{{a, b}, {b, a}} {
		waitFor(t, pair[0], func(v screen) bool {
			for _, p := range v.Peers {
				if p.Id == pair[1].run && p.Available {
					return true
				}
			}
			return false
		})
	}
	t.Log("Mutual discovery confirmed")
	a.action(command{Op: "request", Peer: b.run, Mib: 1, Seconds: 30})
	out := waitFor(t, a, func(v screen) bool { return v.Outgoing != nil }).Outgoing
	a.action(command{Op: "confirm", Id: out.Id})
	in := waitFor(t, b, func(v screen) bool { return v.Incoming != nil }).Incoming
	if out.Fingerprint != b.me.fingerprint || in.Fingerprint != a.me.fingerprint {
		t.Fatal("wrong identities")
	}
	b.action(command{Op: "allow", Id: in.Id, Mib: 1, Seconds: 30})
	waitFor(t, a, func(v screen) bool { return v.Outgoing != nil && v.Outgoing.State == "active" })
	verify(t, a, out.Id)
	b.action(command{Op: "reset"})
	waitFor(t, a, func(v screen) bool {
		for _, p := range v.Peers {
			if p.Id == b.run && p.Available {
				return false
			}
		}
		return true
	})
	t.Log("Withdrawal confirmed")
}
