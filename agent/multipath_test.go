package main

import (
	"context"
	"encoding/binary"
	"io"
	"net"
	"slices"
	"testing"
	"time"
)

func TestGenerationRouteCost(t *testing.T) {
	sample := func(link string, delay time.Duration, rate float64) score {
		return score{route: route{scope: t.Context(), link: link, run: "same"}, delay: delay, speed: rate, count: 21}
	}
	a := sample("a", time.Millisecond, 100)
	b := sample("b", 1100*time.Microsecond, 100)
	// A lower ping is unhelpful if the activation itself travels slowly.
	narrow := sample("low-bandwidth", time.Microsecond, 0.2)
	noisy := sample("unstable", time.Microsecond, 1000)
	noisy.jitter = 40 * time.Millisecond
	for _, order := range [][]score{{a, b, noisy, narrow}, {narrow, noisy, b, a}} {
		best, proposal := generationRoutes(order)
		if best.route.link != "a" || proposal.other.link != "b" || !proposal.worthPairing(30) || proposal.worthPairing(2) {
			t.Fatal("wrong route or setup threshold", best, proposal)
		}
	}
	checkSingle := func(x, y score) {
		_, proposal := generationRoutes([]score{x, y})
		if proposal.worthPairing(100) {
			t.Fatal("ineligible secondary link selected")
		}
	}
	checkSingle(a, narrow)
	checkSingle(a, noisy)
	checkSingle(a, a)
	different := b
	different.route.run = "another"
	checkSingle(a, different)
	old := b
	old.count = 3
	checkSingle(a, old)
	a.route.index, b.route.index = 42, 42
	checkSingle(a, b)
}

func TestPromptLegacyUsesOnlyPrimary(t *testing.T) {
	a, s := probeFixture(t, 2, func(c net.Conn, op string) {
		switch op {
		case "probe4":
			serveProbe4(c)
		case "data":
			send(c, packet{Op: "data"})
		default:
			t.Error("unexpected secondary attachment to old peer")
		}
	})
	s.promptLinks = &promptLinks{}
	for i := range s.routes {
		s.routes[i].run = "same"
	}
	c, _, _ := a.openData(s)
	if c == nil {
		t.Fatal("legacy data connection failed")
	}
	c.Close()
	if s.promptLinks != nil {
		t.Fatal("server did not negotiate two links")
	}
}

func TestPromptGateReordering(t *testing.T) {
	a := newAgent(loadRecord(generate()), "")
	s := a.newSession("peer", "primary", largeBudgetMiB, 60)
	defer s.cancel()
	m := largeModels[3]
	row := func(i uint16) []byte { return append(m.header(2, 29, i), make([]byte, stageRowBytes)...) }
	s.promptLinks = &promptLinks{committed: make([]chan struct{}, 4)}
	for i := range s.promptLinks.committed {
		s.promptLinks.committed[i] = make(chan struct{})
	}
	for _, bad := range []struct {
		body  []byte
		extra bool
	}{
		{row(0), true}, {row(1), false}, {row(2), false}, {row(4), true}, {m.header(0, 0, 0), true}, {[]byte{wholeOp}, true},
	} {
		if _, ok := a.promptTurn(s, bad.body, bad.extra); ok {
			t.Fatal("accepted wrong lane, step or workload")
		}
	}
	pending := make(chan bool, 1)
	go func() { _, ok := a.promptTurn(s, row(1), true); pending <- ok }()
	select {
	case <-pending:
		t.Fatal("advanced before previous step")
	case <-time.After(5 * time.Millisecond):
	}
	signal, ok := a.promptTurn(s, row(0), false)
	if !ok || signal == nil {
		t.Fatal("missing completion signal")
	}
	a.mu.Lock()
	s.bank.largePosition++
	a.mu.Unlock()
	close(signal)
	select {
	case ok := <-pending:
		if !ok {
			t.Fatal("earlier position failed to unblock peer")
		}
	case <-time.After(time.Second):
		t.Fatal("gate stalled")
	}
	if _, ok := a.promptTurn(s, row(0), false); ok {
		t.Fatal("replay")
	}
	s.cancel()
	if _, ok := a.promptTurn(s, row(2), false); ok {
		t.Fatal("pending row survived cancellation")
	}
}

// Use two distinct local TLS listeners, temporary identities and the real
// incoming authorization checks. Substitute only an instrumented engine pipe
// for Metal, keeping this test independent of MLX and actual checkpoints.
func promptPair(t *testing.T, discard int) (*agent, *agent, *session, *session, net.Conn) {
	t.Helper()
	client, host := policyOwner(t), policyOwner(t)
	approved := func(owner, other *identity) *agent {
		db := owner.peers()
		db[other.fingerprint] = false
		owner.access[other.fingerprint] = trustedRule()
		if !owner.save(db) {
			t.Fatal("save test pairing")
		}
		a, _ := catalogDesktop(t, owner)
		a.limit = largeBudgetMiB
		if !a.catalog.change(catalogToggle(owner, largeModels[3].id, true)) {
			t.Fatal("enable test model")
		}
		return a
	}
	a, b := approved(client, host), approved(host, client)
	a.sdkLinks = map[string]string{}
	primary := provide(t, b)
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	scope, stop := context.WithTimeout(t.Context(), 8*time.Second)
	t.Cleanup(func() { stop(); listener.Close() })
	target := listener.Addr().(*net.TCPAddr).AddrPort()
	extra := route{scope: scope, link: "second", source: target.Addr(), target: target, run: b.run}
	b.enabled[extra.link] = true
	go func() {
		for {
			c, err := listener.Accept()
			if err != nil {
				return
			}
			go b.serve(scope, c, extra.link)
		}
	}()
	wire := randomID()
	sessionFor := func(local, peer *agent) *session {
		s := local.newSession(peer.me.fingerprint, primary.link, largeBudgetMiB, 600)
		s.Trusted, s.Unlimited, s.RequestedUnlimited, s.wireTrust = true, true, true, true
		s.State, s.Workload, s.Caller, s.wire = "active", "catalog", "sdk", wire
		s.Reconnect, s.catalogApproved, s.Automatic = true, true, true
		s.deadline = time.Time{}
		var err error
		s.bank, _, err = s.bank.planLarge(largeModels[3].header(1, 29, uint16(discard)))
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	s, in := sessionFor(a, b), sessionFor(b, a)
	a.out, b.in = []*session{s}, in
	pipe, enginePeer := net.Pipe()
	in.compute = &engine{in: pipe, out: pipe, cancel: in.cancel}
	t.Cleanup(func() { s.cancel(); in.cancel(); pipe.Close(); enginePeer.Close() })
	c, _, err := a.connect(scope, primary, host.fingerprint)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.NetConn().Close() })
	if send(c, packet{Op: "data", Id: wire, Run: b.run, Revision: promptLinkOp}) != nil {
		t.Fatal("negotiate")
	}
	ack, err := receive(c)
	if err != nil || ack != (packet{Op: "data", Revision: promptLinkOp}) {
		t.Fatal("capability not negotiated", ack, err)
	}
	s.routes = []route{primary, extra}
	s.data, s.attached = c, true
	s.promptLinks = &promptLinks{other: extra, saving: time.Millisecond, setup: 2 * time.Millisecond}
	return a, b, s, in, enginePeer
}

func TestPromptTwoTLSLinks(t *testing.T) {
	const discard = 13
	a, b, s, in, pipe := promptPair(t, discard)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	firstPair := make(chan struct{})
	received := make(chan []int, 1)
	go func() {
		var seen []int
		defer func() { received <- seen }()
		for i := 0; i <= discard; i++ {
			var row [4 + stageRowBytes]byte
			if _, err := io.ReadFull(pipe, row[:]); err != nil || binary.LittleEndian.Uint32(row[:]) != stageRowBytes {
				return
			}
			seen = append(seen, int(row[4]))
			if i == 0 {
				// Prove two requests are outstanding. A serial sender deadlocks here.
				select {
				case <-firstPair:
				case <-ctx.Done():
					return
				}
			}
			token := ^uint32(0)
			if i == discard {
				token = 42
			}
			if _, err := pipe.Write(binary.LittleEndian.AppendUint32([]byte{5, 0, 0, 0, 1}, token)); err != nil {
				return
			}
		}
	}()
	m := largeModels[3]
	rows := make(chan []byte, discard+1)
	var want []int
	for i := 0; i <= discard; i++ {
		row := make([]byte, 1+stageRowBytes)
		row[0], row[1] = 1, byte(i)
		rows <- row
		want = append(want, i)
	}
	n, link, err := a.pairedPrompt(ctx, s, m, 29, discard+1, rows, func() bool { return true }, func(i int) {
		if i == 2 {
			close(firstPair)
		}
	})
	if err != nil || n != 12 || link != "second" {
		t.Fatalf("paired rows=%d, link=%q, error=%v", n, link, err)
	}
	// The leftover prompt row and prediction still use the primary.
	for i := n; i <= discard; i++ {
		row := <-rows
		reply, err := a.expertCall(s, append(m.header(2, 29, uint16(i)), row[1:]...))
		if err != nil || (i == discard && binary.LittleEndian.Uint32(reply[1:]) != 42) {
			t.Fatal("primary did not resume", err)
		}
	}
	select {
	case seen := <-received:
		if !slices.Equal(seen, want) {
			t.Fatal("wrong native KV order", seen)
		}
	case <-ctx.Done():
		t.Fatal("engine stalled")
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if in.bank.largePosition != discard+1 || s.bank != in.bank || !b.live(in) {
		t.Fatal("accounting diverged")
	}
}

func TestPromptExtraAttachmentScope(t *testing.T) {
	_, b, _, in, _ := promptPair(t, 12)
	b.mu.Lock()
	defer b.mu.Unlock()
	p := packet{Op: promptLinkOp, Id: in.wire, Run: b.run}
	invalid := p
	invalid.Id = randomID()
	if b.acceptPromptLinkLocked(in, p, randomID(), "second") != 0 ||
		b.acceptPromptLinkLocked(in, invalid, in.Fingerprint, "second") != 0 ||
		b.acceptPromptLinkLocked(in, p, in.Fingerprint, "disabled") != 0 {
		t.Fatal("accepted wrong scope, identity, session or route")
	}
	if b.acceptPromptLinkLocked(in, p, in.Fingerprint, "second") != 6 ||
		b.acceptPromptLinkLocked(in, p, in.Fingerprint, "second") != 0 {
		t.Fatal("secondary was not single use")
	}
}

func TestPromptSameRemoteInterfaceFallsBack(t *testing.T) {
	a, b, s, in, _ := promptPair(t, 12)
	s.promptLinks.other.target = s.routes[0].target
	n, link, err := a.pairedPrompt(t.Context(), s, largeModels[3], 29, 13, nil, func() bool { return true }, func(int) {})
	if err != nil || n != 0 || link != "" {
		t.Fatal("unnecessary second connection to same interface", n, link, err)
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if !b.live(in) || in.promptLinks != nil || in.bank.largePosition != 0 {
		t.Fatal("primary session changed")
	}
}

func TestPromptRevocationInterruptsBothLanes(t *testing.T) {
	a, b, s, in, _ := promptPair(t, 12)
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	rows := make(chan []byte, 2)
	for range 2 {
		row := make([]byte, stageRowBytes+1)
		row[0] = 1
		rows <- row
	}
	closed := make(chan error, 1)
	go func() {
		_, _, err := a.pairedPrompt(ctx, s, largeModels[3], 29, 13, rows, func() bool { return true }, func(position int) {
			if position == 2 {
				b.end(in, "Test revocation")
			}
		})
		closed <- err
	}()
	select {
	case err := <-closed:
		if err == nil || s.bank.largePosition != 0 {
			t.Fatal("revocation committed a row")
		}
	case <-ctx.Done():
		t.Fatal("revocation did not interrupt the transfer")
	}
}
