package main

import (
	"bufio"
	"context"
	"crypto/sha256"
	"crypto/tls"
	"encoding/binary"
	"errors"
	"fmt"
	"net"
	"os"
	"strings"
	"testing"
	"time"
)

type wholeReaderProbe struct {
	net.Conn
	deadline chan time.Time
}

func (c wholeReaderProbe) SetReadDeadline(until time.Time) error {
	c.deadline <- until
	return c.Conn.SetReadDeadline(until)
}

func TestWholePairReadDuringGeneration(t *testing.T) {
	left, right := net.Pipe()
	defer left.Close()
	defer right.Close()
	ctx, stop := context.WithTimeout(t.Context(), 5*time.Minute)
	defer stop()
	want, _ := ctx.Deadline()
	probe := wholeReaderProbe{left, make(chan time.Time, 1)}
	go readWholeCommands(ctx, probe, bufio.NewReader(left), make(chan []byte), stop)
	select {
	case got := <-probe.deadline:
		if !got.Equal(want) {
			t.Fatal("Reading ahead must not count generation time as idle time.")
		}
	case <-time.After(time.Second):
		t.Fatal("The disconnect monitor did not start.")
	}
	right.Close()
	select {
	case <-ctx.Done():
	case <-time.After(time.Second):
		t.Fatal("The provider did not observe a lost connection.")
	}
}

func wholeRequest(t *testing.T, order, phase byte) []byte {
	return append(catalogHeader(t, wholeOp, shapes[1]), order, phase)
}

func TestWholePairFrames(t *testing.T) {
	for order := byte(0); order < 2; order++ {
		bank := expertBank{}
		for phase, size := range []int{1, 545, 545, 545, 57} {
			frame := wholeRequest(t, order, byte(phase))
			for _, bad := range [][]byte{frame[:len(frame)-1], append(append([]byte{}, frame...), 0), wholeRequest(t, order, byte(phase+1)), wholeRequest(t, 2, byte(phase)), append(catalogHeader(t, wholeOp, shapes[2]), order, byte(phase))} {
				if _, _, err := bank.plan("catalog", bad); err == nil {
					t.Fatal("Malformed public benchmark frame accepted.")
				}
			}
			if phase > 0 {
				for _, bad := range [][]byte{wholeRequest(t, 1-order, byte(phase)), wholeRequest(t, order, 0), {4}, {cacheRows, 1, 1}} {
					if _, _, err := bank.plan("catalog", bad); err == nil {
						t.Fatal("Order or operation changed during a grant.")
					}
				}
			}
			if _, _, err := bank.plan("qwen", frame); err == nil {
				t.Fatal("Whole job on an expert upload grant.")
			}
			n, bytes, err := bank.plan("catalog", frame)
			if err != nil || bytes != size || (n.size == wholeBudgetMiB*MiB) != (phase < 4) {
				t.Fatalf("Incorrect phase %d", phase)
			}
			if _, _, err := n.plan("catalog", frame); err == nil {
				t.Fatal("Phase replayed.")
			}
			bank = n
		}
		if _, _, err := bank.plan("catalog", wholeRequest(t, order, 0)); err == nil {
			t.Fatal("Reused finished grant.")
		}
	}
	if bytes := wholeMetrics(1, 2, 3); len(bytes) != 25 || bytes[0] != 1 || binary.BigEndian.Uint64(bytes[17:]) != 3 {
		t.Fatal("Timing envelope changed.")
	}
}

func wholeTrustedGrant(t *testing.T) (*agent, *session) {
	return wholeTrustedGrantFor(t, loadRecord(generate()).fingerprint)
}

func wholeTrustedGrantFor(t *testing.T, pin string) (*agent, *session) {
	owner := policyOwner(t)
	db := owner.peers()
	db[pin] = false
	owner.access[pin] = ruleFor(workload("allow", "blocks", "", 1, false), "test")
	if !owner.save(db) {
		t.Fatal("Cannot save the isolated test grant.")
	}
	a, _ := catalogDesktop(t, owner)
	a.enabled["test"], a.offer, a.limit = true, true, wholeBudgetMiB
	a.action(catalogToggle(owner, qwenModel, true))
	a.action(command{Op: "trust", Fingerprint: pin})
	return a, wholeCatalogSession(t, a, pin)
}

// Supply the active, empty catalog grant that precedes the first frame.
// Actual model verification and worker startup are tested separately.
func wholeCatalogSession(t *testing.T, a *agent, pin string) *session {
	t.Helper()
	if a.in != nil {
		t.Fatal("Previous grant still active.")
	}
	s := a.newSession(pin, "test", wholeBudgetMiB, 60)
	s.deadline = time.Time{}
	s.Caller, s.Workload, s.wireTrust, s.RequestedUnlimited = "sdk", "catalog", true, true
	s.catalogApproved = true
	s.State, s.Trusted, s.Unlimited, s.Automatic = "active", true, true, true
	s.compute = &engine{}
	a.in = s
	t.Cleanup(s.cancel)
	return s
}

func TestWholePairPermission(t *testing.T) {
	a, s := wholeTrustedGrant(t)
	pin := s.Fingerprint
	for i, order := range []byte{0, 0, 1, 0} {
		if i > 0 {
			s = wholeCatalogSession(t, a, pin)
		}
		old := s.compute
		if got, ok := a.claimWhole(s, order); !ok || got != old || s.compute != nil || !s.whole {
			t.Fatal("Expected a fresh trusted order without extra approval.", i)
		}
		if _, ok := a.claimWhole(s, order); ok {
			t.Fatal("Reused the same grant twice.")
		}
		for _, bad := range []command{
			{Op: "stopWholeBenchmark", Fingerprint: pin, Id: s.Id},
			{Op: "stopWholeBenchmark", Fingerprint: a.me.fingerprint, Id: randomID()},
			{Op: "stopWholeBenchmark", Fingerprint: a.me.fingerprint},
		} {
			a.action(bad)
			if !a.live(s) {
				t.Fatal("Wrong owner or stale stop ended the active order.")
			}
		}
		a.action(command{Op: "stopWholeBenchmark", Fingerprint: a.me.fingerprint, Id: s.Id})
		if s.ctx.Err() == nil || a.in != nil || !a.trustsLocked(pin) {
			t.Fatal("Stopping should revoke only the job.")
		}
	}
	// Read both trust and model selection back from disk. No session or
	// previous order needs to survive a relaunch.
	reopened, files := catalogDesktop(t, a.me)
	reopened.enabled["test"], reopened.offer, reopened.limit = true, true, wholeBudgetMiB
	s = wholeCatalogSession(t, reopened, pin)
	if _, ok := reopened.claimWhole(s, 0); !ok {
		t.Fatal("Saved trust did not allow a new order after relaunch.")
	}
	path, err := reopened.catalog.verifiedWhole(t.Context())
	if err != nil || path != qwenModel || files.verifications != 1 || len(files.attempts) != 0 {
		t.Fatal("Expected offline verification of the enabled model after relaunch.")
	}
}

func TestWholePairClaimScope(t *testing.T) {
	for name, change := range map[string]func(*agent, *session){
		"wrong peer": func(a *agent, s *session) { s.Fingerprint = randomID() + randomID() },
		"limited approval": func(a *agent, s *session) {
			a.me.access[s.Fingerprint] = ruleFor(workload("allow", "blocks", "", 1, false), "test")
		},
		"blocked":              func(a *agent, s *session) { a.known[s.Fingerprint] = true },
		"offer off":            func(a *agent, s *session) { a.offer = false },
		"link off":             func(a *agent, s *session) { a.enabled[s.controlLink] = false },
		"quota":                func(a *agent, s *session) { a.limit-- },
		"pressure":             func(a *agent, s *session) { a.pressureSamples = 1 },
		"outbound":             func(a *agent, s *session) { a.out = []*session{{}} },
		"connecting":           func(a *agent, s *session) { a.connecting = func() {} },
		"manual approval":      func(a *agent, s *session) { s.Automatic = false },
		"non-desktop":          func(a *agent, s *session) { a.caller = "sdk" },
		"pending":              func(a *agent, s *session) { s.State = "pending" },
		"cancelled":            func(a *agent, s *session) { s.cancel() },
		"temporary":            func(a *agent, s *session) { s.Caller = "temporary" },
		"other workload":       func(a *agent, s *session) { s.Workload = "stage" },
		"untrusted":            func(a *agent, s *session) { s.Trusted = false },
		"timed":                func(a *agent, s *session) { s.Unlimited, s.deadline = false, time.Now().Add(time.Minute) },
		"smaller grant":        func(a *agent, s *session) { s.Mib-- },
		"nonempty":             func(a *agent, s *session) { s.bank.size = 1 },
		"catalog not approved": func(a *agent, s *session) { s.catalogApproved = false },
		"other model only": func(a *agent, s *session) {
			a.catalog.change(catalogToggle(a.me, deepseekModel, true))
			a.catalog.change(catalogToggle(a.me, qwenModel, false))
		},
	} {
		t.Run(name, func(t *testing.T) {
			a, s := wholeTrustedGrant(t)
			change(a, s)
			old := s.compute
			if got, ok := a.claimWhole(s, 0); ok || got != nil || s.whole || s.compute != old {
				t.Fatal("Out-of-scope claim reached the worker.")
			}
		})
	}
}

func TestWholePairWithdrawal(t *testing.T) {
	for _, op := range []string{"reset", "revokeAccess", "block", "forget", "setClusterModel"} {
		t.Run(op, func(t *testing.T) {
			a, s := wholeTrustedGrant(t)
			if _, ok := a.claimWhole(s, 0); !ok {
				t.Fatal("Unusable trusted grant.")
			}
			c := command{Op: op, Fingerprint: s.Fingerprint}
			if op == "setClusterModel" {
				c = catalogToggle(a.me, qwenModel, false)
			}
			a.action(c)
			if s.ctx.Err() == nil || a.in != nil {
				t.Fatal("Worker survived permission withdrawal.")
			}
		})
	}
}

func TestWholePairFinalReceipt(t *testing.T) {
	for _, sent := range []bool{false, true} {
		a, s := wholeTrustedGrant(t)
		if _, ok := a.claimWhole(s, 0); !ok {
			t.Fatal("Unusable trusted grant.")
		}
		s.bank.wholePhase = 5
		s.wholeSent = sent
		if incoming := a.snapshot().Incoming; incoming == nil || !incoming.WholeJob {
			t.Fatal("Missing whole benchmark indicator.")
		}
		a.end(s, "Data connection lost.")
		if a.in != nil || !a.trustsLocked(s.Fingerprint) || (a.notice == "Public benchmark order completed. Memory released.") != sent {
			t.Fatal("Only a successful receipt should report completion. Both outcomes must preserve trust.")
		}
		next := wholeCatalogSession(t, a, s.Fingerprint)
		if _, ok := a.claimWhole(next, 0); !ok {
			t.Fatal("A finished or interrupted order blocked a new trusted session.")
		}
	}
	if wholeReserveMiB(8192) != 2048 || wholeReserveMiB(24576) != 3072 {
		t.Fatal("Unexpected native benchmark reserve.")
	}
}

// This smoke test uses real pinned data and two ephemeral agents. The data
// socket is deliberately closed during group one to test worker interruption.
func TestWholePairNativeDisconnect(t *testing.T) {
	if os.Getenv("RAMO_TEST_WHOLE_DISCONNECT") != "1" {
		t.Skip("Requires opt-in to a local TLS test with public fixtures.")
	}
	for _, cause := range []string{"disconnect", "revoke"} {
		t.Run(cause, func(t *testing.T) {
			a, b, id := loopbackCatalogGrant(t, shapes[1], true)
			a.mu.Lock()
			s := a.out[0]
			a.mu.Unlock()
			response, err := a.expertCall(s, wholeRequest(t, 0, 0))
			if err != nil || len(response) != 1 || response[0] != 1 || s.Id != id {
				t.Fatal("Worker failed to become ready.")
			}
			b.mu.Lock()
			incoming := b.in
			b.mu.Unlock()
			if incoming == nil || !incoming.whole {
				t.Fatal("Missing whole request.")
			}
			data := s.data
			result := make(chan bool, 1)
			go func() { body, err := a.expertCall(s, wholeRequest(t, 0, 1)); result <- err != nil && len(body) == 0 }()
			time.Sleep(250 * time.Millisecond)
			start := time.Now()
			if cause == "disconnect" {
				data.Close()
			} else {
				b.action(command{Op: "stopWholeBenchmark", Fingerprint: b.me.fingerprint, Id: incoming.Id})
			}
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			select {
			case ok := <-result:
				if !ok {
					t.Fatal("Partial result escaped.")
				}
			case <-ctx.Done():
				t.Fatal("Requester did not stop.")
			}
			select {
			case <-incoming.ctx.Done():
			case <-ctx.Done():
				t.Fatal("Stale provider lease.")
			}
			if v := b.snapshot(); v.Incoming != nil {
				t.Fatal("Grant survived interruption.")
			}
			t.Logf("Closed %s after %s", cause, time.Since(start))
		})
	}
}

func TestWholeFailureNotices(t *testing.T) {
	private := errors.New("private output")
	for _, trial := range []struct {
		phase int
		cause error
		want  string
	}{
		{-1, private, "checkpoint verification"},
		{0, private, "could not start"},
		{0, errWholeCapacity, "memory"},
		{1, errWholeMismatch, "order 2, group 1 differed"},
		{2, errWholeCapacity, "memory"},
		{3, private, "stopped during order 2, group 3"},
		{4, private, "final release"},
	} {
		notice := wholeFailureNotice(1, trial.phase, trial.cause)
		if !strings.Contains(notice, trial.want) || strings.Contains(notice, private.Error()) {
			t.Fatal("Unexpected local notice", notice)
		}
	}
}

func TestWholePairMismatchNotice(t *testing.T) {
	digest := fmt.Sprintf("%x", sha256.Sum256([]byte("[111111,2]")))
	f := wholeFixture{wholeGroup: wholeGroup{Prompts: [][]uint32{{1}, {2}, {3}, {4}}, Output: 2},
		Hashes: []string{digest, digest, digest, digest}}
	for _, trial := range []struct {
		order byte
		phase int
		lane  int
		name  string
	}{
		{0, 1, 1, "A5"}, {0, 2, 2, "B2"}, {0, 3, 3, "B11"},
		{1, 1, 4, "B5"}, {1, 2, 1, "A12"}, {1, 3, 4, "A1"},
	} {
		r := wholeResult{Tokens: [][]uint32{{111111, 2}, {111111, 2}, {111111, 2}, {111111, 2}}}
		if reply, err := wholeAnswer(f, r); err != nil || len(reply) == 0 {
			t.Fatal("Rejected a matching group.")
		}
		for i := trial.lane - 1; i < len(r.Tokens); i++ {
			r.Tokens[i][1] = 123456
		}
		if reply, err := wholeAnswer(f, r); err == nil || reply != nil {
			t.Fatal("Returned part of a mismatched group.")
		}
		notice := wholeMismatchNotice(trial.order, trial.phase, wholeMismatchLane(f, r), 0)
		want := fmt.Sprintf("Qwen3 order %d, group %d, lane %d (%s) differed from the public reference. No group result was sent.",
			trial.order+1, trial.phase, trial.lane, trial.name)
		if notice != want {
			t.Fatal("Expected only the first differing public lane.", notice)
		}
	}
	missing := wholeResult{Tokens: [][]uint32{{123456}}}
	if wholeMismatchNotice(0, 1, wholeMismatchLane(f, missing), 0) != wholeFailureNotice(0, 1, errWholeMismatch) {
		t.Fatal("An incomplete group cannot identify a public lane.")
	}
}

func wholeControlPair(t *testing.T) (a *agent, out *session, b *agent, in *session) {
	t.Helper()
	user := policyOwner(t)
	b, in = wholeTrustedGrantFor(t, user.fingerprint)
	if _, ok := b.claimWhole(in, 1); !ok {
		t.Fatal("Missing trusted catalog grant.")
	}
	desk, _ := catalogDesktop(t, user)
	desk.action(catalogToggle(user, qwenModel, true))
	bridge := sdkBridge{catalog: desk.catalog, pins: map[string]bool{b.me.fingerprint: false}, links: map[string]string{}}
	a = bridge.outbound(user, "", randomID())
	out = a.newSession(b.me.fingerprint, "test", wholeBudgetMiB, 60)
	out.Workload, out.Caller, out.State, out.Unlimited, out.Trusted = "catalog", "sdk", "active", true, true
	in.wire = randomID()
	out.wire = in.wire
	in.bank = expertBank{size: wholeBudgetMiB * MiB, wholeOrder: 1, wholePhase: 2}
	out.bank = in.bank
	a.out = []*session{out}
	t.Cleanup(out.cancel)
	return
}

func TestWholePairFailureControl(t *testing.T) {
	for reason, want := range map[int]string{
		3:                  "order 2, group 2, lane 3 (A10) differed from the public reference at token 17",
		wholeWorkerStopped: "worker stopped during order 2, group 2",
		wholeMemoryStopped: "order 2, group 2 to protect memory",
	} {
		a, out, b, in := wholeControlPair(t)
		c, serverPipe := net.Pipe()
		t.Cleanup(func() { c.Close(); serverPipe.Close() })
		client := tls.Client(c, a.me.config(false, out.Fingerprint))
		server := tls.Server(serverPipe, b.me.config(true, in.Fingerprint))
		done := make(chan struct{})
		go func() { a.control(client, out, false); close(done) }()
		go b.control(server, in, true)
		var d net.Conn
		out.data, d = net.Pipe()
		t.Cleanup(func() { out.data.Close(); d.Close() })
		// Force data EOF to win the race with the final control frame.
		go func() {
			_, err := readExpert(d, 0)
			d.Close()
			if err == nil {
				time.Sleep(10 * time.Millisecond)
				b.finishWholeFailure(in, "private provider message", reason, 17)
			}
		}()
		var result reply
		q := query{command: command{Op: "expert", Id: out.Id}, Data: wholeRequest(t, 1, 2)}
		if err := a.handle(t.Context(), q, &result); err == nil || result.Data != nil {
			t.Fatal("A failed group returned a result.")
		}
		select {
		case <-done:
		case <-time.After(3 * time.Second):
			t.Fatal("The control connection survived the failed group.")
		}
		v := a.snapshot()
		if !strings.Contains(v.Ended[out.Id], want) || v.Notice != v.Ended[out.Id] ||
			strings.Contains(v.Notice, "private") || v.Outgoing != nil || b.snapshot().Incoming != nil {
			t.Fatal("Missing or unsafe requester diagnostic.", v.Notice)
		}
	}
}

func TestWholePairFailureScope(t *testing.T) {
	a, s, b, in := wholeControlPair(t)
	s.wholePending = 2
	p := packet{Op: "closed", Id: s.wire, QwenFailure: 27}
	if !strings.Contains(a.wholeCloseNoticeLocked(s, p), "A10") {
		t.Fatal("Failed to bind the public lane to the current group.")
	}
	for _, mutate := range []func(*packet){
		func(p *packet) { p.Op = "ping" },
		func(p *packet) { p.Id = randomID() },
		func(p *packet) { p.Revision = "arbitrary peer text" },
		func(p *packet) { p.QwenFailure = 0 },
		func(p *packet) { p.QwenFailure = 255 },
		func(p *packet) { p.QwenFailure = 21 },
		func(p *packet) { p.QwenFailure = 9 },
	} {
		bad := p
		mutate(&bad)
		if a.wholeCloseNoticeLocked(s, bad) != "" {
			t.Fatal("Accepted an unbound failure.")
		}
	}
	s.wholePending = 0
	if a.wholeCloseNoticeLocked(s, p) != "" {
		t.Fatal("An idle worker cannot report a group failure.")
	}
	s.wholePending, s.Trusted = 2, false
	if a.wholeCloseNoticeLocked(s, p) != "" {
		t.Fatal("An untrusted grant received a diagnostic.")
	}
	b.action(command{Op: "stopWholeBenchmark", Fingerprint: b.me.fingerprint, Id: in.Id})
	b.finishWholeFailure(in, "private", wholeMemoryStopped, 0)
	if in.wholeFailure != 0 {
		t.Fatal("An expired grant sent a diagnostic.")
	}
}
