package main

import (
	"bufio"
	"context"
	"encoding/binary"
	"errors"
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

func wholeFakePermit(t *testing.T) (*agent, *session) {
	owner, pin := policyWithGrant(t, workload("allow", "blocks", "", 1, false))
	a, _ := catalogDesktop(t, owner)
	a.enabled["test"], a.offer, a.limit = true, true, wholeBudgetMiB
	a.action(catalogToggle(owner, qwenModel, true))
	a.action(command{Op: "trust", Fingerprint: pin})
	s := a.newSession(pin, "test", wholeBudgetMiB, 60)
	s.Caller, s.Workload, s.wireTrust, s.RequestedUnlimited = "sdk", "catalog", true, true
	s.catalogApproved = true
	s.State, s.Trusted, s.Unlimited, s.Automatic = "active", true, true, true
	s.compute = &engine{}
	a.in = s
	t.Cleanup(s.cancel)
	return a, s
}

func TestWholePairPermission(t *testing.T) {
	a, s := wholeFakePermit(t)
	if _, _, ok := a.claimWhole(s, 0); ok {
		t.Fatal("Computer trust cannot substitute for explicit permission.")
	}
	p := &wholePermit{pin: s.Fingerprint, until: time.Now().Add(time.Minute)}
	a.whole = p
	p.pin = randomID()
	if _, _, ok := a.claimWhole(s, 0); ok {
		t.Fatal("Accepted another computer.")
	}
	p.pin = s.Fingerprint
	p.until = time.Now().Add(-time.Second)
	if _, _, ok := a.claimWhole(s, 0); ok {
		t.Fatal("Accepted an expired permit.")
	}
	p.until = time.Now().Add(time.Minute)
	p.used = 1
	if _, _, ok := a.claimWhole(s, 0); ok {
		t.Fatal("Accepted a repeated order.")
	}
	if _, _, ok := a.claimWhole(s, 1); !ok || a.wholeViewLocked().Orders != 0 {
		t.Fatal("Failed to consume the second order.")
	}
	a.action(command{Op: "stopWholeBenchmark", Fingerprint: a.me.fingerprint})
	if s.ctx.Err() == nil || a.in != nil || a.whole != nil || !a.trustsLocked(s.Fingerprint) {
		t.Fatal("Stopping should revoke only the job.")
	}
}

func TestWholePairWithdrawal(t *testing.T) {
	for _, op := range []string{"reset", "revokeAccess", "setClusterModel"} {
		t.Run(op, func(t *testing.T) {
			a, s := wholeFakePermit(t)
			a.whole = &wholePermit{pin: s.Fingerprint, until: time.Now().Add(time.Minute)}
			if _, _, ok := a.claimWhole(s, 0); !ok {
				t.Fatal("Unusable permit.")
			}
			c := command{Op: op, Fingerprint: s.Fingerprint}
			if op == "setClusterModel" {
				c = catalogToggle(a.me, qwenModel, false)
			}
			a.action(c)
			if s.ctx.Err() == nil || a.whole != nil || a.in != nil {
				t.Fatal("Worker survived permission withdrawal.")
			}
		})
	}
}

func TestWholePairFinalReceipt(t *testing.T) {
	for _, sent := range []bool{false, true} {
		a, s := wholeFakePermit(t)
		a.whole = &wholePermit{pin: s.Fingerprint, until: time.Now().Add(time.Minute)}
		if _, _, ok := a.claimWhole(s, 0); !ok {
			t.Fatal("Unusable permit.")
		}
		s.bank.wholePhase = 5
		s.wholeSent = sent
		if incoming := a.snapshot().Incoming; incoming == nil || !incoming.WholeJob {
			t.Fatal("Missing whole benchmark indicator.")
		}
		a.end(s, "Data connection lost.")
		if (a.whole != nil) != sent || (a.notice == "Public benchmark order completed. Memory released.") != sent {
			t.Fatal("Only a successful final receipt may leave the other order available.")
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
			if incoming == nil || incoming.whole == nil {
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
				b.action(command{Op: "stopWholeBenchmark", Fingerprint: b.me.fingerprint})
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
			if v := b.snapshot(); v.Incoming != nil || v.WholeBenchmark != nil {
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
