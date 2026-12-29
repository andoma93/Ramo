package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"io"
	"net"
	"os"
	"sync"
	"testing"
	"testing/synctest"
	"time"
)

func TestAgentPairFrames(t *testing.T) {
	reject := func(bank expertBank, frames ...[]byte) {
		t.Helper()
		for i, frame := range frames {
			if next, n, err := bank.plan("catalog", frame); err != errProtocol || n != 0 || next != bank {
				t.Fatalf("invalid frame %d was accepted or changed state", i)
			}
		}
	}
	for code, m := range largeModels {
		blank, other := expertBank{}, largeModels[7-code]
		init, poll := pairInitFrame(m, 1, maxPrompt), m.header(agentPairCollect, 0, 0)
		short, long := []uint32{m.vocabulary - 1}, make([]uint32, maxPrompt)
		submit := pairSubmitFrame(m, short, long, 1, maxAnswer)
		if len(init) != agentPairHeader || len(submit) != agentPairHeader+4*(maxPrompt+1) {
			t.Fatal("wrong paired header or payload size")
		}
		bad := func(frame []byte, offset int, value byte) []byte {
			b := bytes.Clone(frame)
			b[offset] = value
			return b
		}
		reject(blank, submit, poll, init[:len(init)-1], append(bytes.Clone(init), 0),
			bad(init, 2, init[2]^1), bad(init, 23, 1), bad(init, 26, 1), bad(init, 25, 0), bad(init, 28, init[28]+1))
		bank, n, err := blank.plan("catalog", init)
		if err != nil || n != 1 || bank.size != 4096*MiB || bank.pairLengths != [2]uint16{1, maxPrompt} {
			t.Fatal("expected one 4 GiB reservation")
		}
		for _, stage := range [][]byte{m.header(1, 1, 0), m.header(agentInit, 0, 0), wholeRequest(t, 0, 0)} {
			prev, _, err := blank.plan("catalog", stage)
			if err != nil {
				t.Fatal(err)
			}
			reject(prev, init, submit, poll)
			reject(bank, stage)
		}
		reject(bank, init, poll, m.header(0, 0, 0), m.header(agentCollect, 0, 0), []byte{4},
			append(m.header(2, 1, 0), make([]byte, stageRowBytes)...), pairSubmitFrame(other, short, long, 1, 1),
			pairSubmitFrame(m, long, short, 1, 1), submit[:len(submit)-1], append(bytes.Clone(submit), 1),
			bad(submit, 23, 0), bad(submit, 23, maxAnswer+1), bad(submit, 26, 0), bad(submit, 26, maxAnswer+1),
			bad(submit, agentPairHeader+3, 1), bad(submit, len(submit)-1, 1))
		running, n, err := bank.planLarge(submit)
		if err != nil || n != 1 {
			t.Fatal("valid paired task refused")
		}
		reject(running, init, submit, other.header(agentPairCollect, 0, 0), m.header(agentCollect, 0, 0),
			m.header(agentPairCollect, 1, 0), m.header(agentPairCollect, 0, 1), append(bytes.Clone(poll), 0))
		if next, n, err := running.plan("catalog", poll); err != nil || next != running || n != 2*agentReplySize {
			t.Fatal("poll changed state or output shape")
		}
	}
}

func agentPairGrant(t *testing.T) (*agent, *session, largeModel) {
	t.Helper()
	a, s := wholeTrustedGrant(t)
	m := largeModels[4]
	if !a.catalog.change(catalogToggle(a.me, m.id, true)) {
		t.Fatal("enable test model")
	}
	return a, s, m
}

func TestAgentPairLeasePermissions(t *testing.T) {
	a, s, m := agentPairGrant(t)
	init := pairInitFrame(m, 1, 2)
	bank, _, err := a.planExpert(s, init)
	if err != nil {
		t.Fatal(err)
	}
	for _, change := range []func(*session){
		func(s *session) { s.Trusted = false }, func(s *session) { s.Unlimited = false },
		func(s *session) { s.catalogApproved = false }, func(s *session) { s.Automatic = false },
		func(s *session) { s.Mib = largeBudgetMiB }, func(s *session) { s.Mib++ },
		func(s *session) { s.Caller = "desktop" }, func(s *session) { s.vulkan = true },
	} {
		next := *s
		change(&next)
		a.in = &next
		if _, _, err := a.planExpert(a.in, init); err == nil {
			t.Fatal("insufficient approval accepted")
		}
	}
	a.in = s
	for _, f := range [][]byte{m.header(agentInit, 0, 0), m.header(0, 0, 0), m.header(1, 1, 0)} {
		if _, _, err := a.planExpert(s, f); err == nil {
			t.Fatal("unexpected access to ordinary model operations")
		}
	}
	a.catalog.change(catalogToggle(a.me, m.id, false))
	if _, _, err := a.planExpert(s, init); err == nil || a.commitExpert(s, bank) {
		t.Fatal("model permission not rechecked")
	}
	a.catalog.change(catalogToggle(a.me, m.id, true))
	a.pressureSamples = 1
	if _, err := a.openAgentPair(s, m, bank.pairLengths); err == nil || s.ctx.Err() == nil {
		t.Fatal("worker admitted under pressure")
	}
}

// Use the real framing and cancellation paths with two independent pipe
// endpoints. Neither helper receives a reply until both inputs are observed.
func startPipePair(t *testing.T) (*agent, *session, largeModel, [2]net.Conn) {
	t.Helper()
	a, s, m := agentPairGrant(t)
	bank, _, err := a.planExpert(s, pairInitFrame(m, 1, 2))
	if err != nil || !a.commitExpert(s, bank) {
		t.Fatal("pair init")
	}
	var pipes [2]net.Conn
	for i, slot := range [2]**engine{&s.compute, &s.pairCompute} {
		local, peer := net.Pipe()
		stop := func() { local.Close() }
		context.AfterFunc(s.ctx, stop)
		*slot = &engine{process: &os.Process{}, in: local, out: local, cancel: stop, done: make(chan struct{})}
		pipes[i] = peer
		peer.SetDeadline(time.Now().Add(3 * time.Second))
		t.Cleanup(func() { peer.Close() })
	}
	submit := pairSubmitFrame(m, []uint32{11}, []uint32{21, 22}, 1, 2)
	next, n, err := a.planExpert(s, submit)
	if err != nil {
		t.Fatal(err)
	}
	if ack, err := a.largeReply(s, submit, n); err != nil || !bytes.Equal(ack, []byte{1}) || !a.commitExpert(s, next) {
		t.Fatal("pair submit")
	}
	if _, err := a.agentReply(s, m, submit); err != errProtocol {
		t.Fatal("duplicate submission")
	}
	for i, token := range []uint32{11, 21} {
		readAgentPairToken(t, pipes[i], token)
	}
	return a, s, m, pipes
}

func readAgentPairToken(t *testing.T, pipe net.Conn, want uint32) {
	t.Helper()
	var frame [8]byte
	if _, err := io.ReadFull(pipe, frame[:]); err != nil || binary.LittleEndian.Uint32(frame[:]) != 4 || binary.LittleEndian.Uint32(frame[4:]) != want {
		t.Fatalf("wrong worker input, expected %d, got %v (%v)", want, frame, err)
	}
}

func TestAgentPairIndependent(t *testing.T) {
	a, s, m, pipes := startPipePair(t)
	write := func(i int, id uint32) {
		t.Helper()
		if _, err := pipes[i].Write(binary.LittleEndian.AppendUint32([]byte{5, 0, 0, 0, 1}, id)); err != nil {
			t.Fatal(err)
		}
	}
	write(1, ^uint32(0))
	readAgentPairToken(t, pipes[1], 22)
	write(1, 31)
	readAgentPairToken(t, pipes[1], 31)
	write(1, 32)
	write(0, 12)
	poll := m.header(agentPairCollect, 0, 0)
	reply, err := a.largeReply(s, poll, 2*agentReplySize)
	if err != nil || len(reply) != 2*agentReplySize {
		t.Fatal("missing paired reply")
	}
	first, second := reply[:agentReplySize], reply[agentReplySize:]
	if first[1] != 1 || second[1] != 2 || binary.LittleEndian.Uint32(first[18:]) != 12 ||
		binary.LittleEndian.Uint32(second[18:]) != 31 || binary.LittleEndian.Uint32(second[22:]) != 32 {
		t.Fatal("contexts mixed or results returned out of order")
	}
	if _, err := a.agentReply(s, m, poll); err != errUnavailable {
		t.Fatal("replayed paired answer")
	}
	if got := a.grantProcessesLocked(); got != [2]*os.Process{s.compute.process, s.pairCompute.process} {
		t.Fatal("missing supervised process")
	}
}

func TestAgentPairCancellation(t *testing.T) {
	for _, cause := range []string{"revoke", "close", "failure", "exit"} {
		t.Run(cause, func(t *testing.T) {
			a, s, m, pipes := startPipePair(t)
			switch cause {
			case "revoke":
				a.action(catalogToggle(a.me, m.id, false))
			case "close":
				a.action(command{Op: "close", Id: s.Id})
			case "failure":
				pipes[0].Close()
			case "exit":
				go a.watchLarge(s, s.pairCompute)
				close(s.pairCompute.done)
			}
			select {
			case got := <-s.answer:
				if got != nil || s.ctx.Err() == nil {
					t.Fatal("partial result or active lease")
				}
			case <-time.After(2 * time.Second):
				t.Fatal("sibling task was not canceled")
			}
		})
	}
}

func TestAgentPairHeartbeat(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a, s, m := &agent{}, &session{ctx: t.Context(), pairCompute: &engine{}, answer: make(chan []byte)}, largeModels[4]
		expected := make([]byte, 2*agentReplySize)
		expected[0], expected[agentReplySize] = 1, 1
		if b, err := a.agentReply(s, m, m.header(agentPairCollect, 0, 0)); err != nil || !bytes.Equal(b, expected) {
			t.Fatal("partial heartbeat")
		}
	})
}

func TestAgentPairReleaseAfterExit(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a := &agent{ended: make(map[string]string)}
		s := a.newSession("peer", "test", agentPairBudgetMiB, 60)
		a.in, s.State = s, "active"
		first, second := &engine{done: make(chan struct{})}, &engine{done: make(chan struct{})}
		group := &sync.WaitGroup{}
		group.Add(1) // The second helper is still starting.
		s.pairWorkers = group
		s.pairRelease = make(chan struct{})
		group.Go(func() { a.watchLarge(s, first) })
		a.end(s, "revoked")
		close(first.done)
		checkBusy := func() {
			t.Helper()
			synctest.Wait()
			a.mu.Lock()
			defer a.mu.Unlock()
			if a.live(s) || a.in != s || !a.updateBusyLocked() || a.ended[s.Id] != "" {
				t.Fatal("canceled lease released before both workers exited")
			}
		}
		checkBusy()
		group.Go(func() { a.watchLarge(s, second) })
		group.Done()
		checkBusy()
		close(second.done)
		synctest.Wait()
		if a.in != nil || len(a.order) != 1 || a.ended[s.Id] != "revoked" {
			t.Fatal("lost original reason or failed to release once")
		}
	})
}

func TestAgentPairFollowup(t *testing.T) {
	a, s, _ := agentPairGrant(t)
	synctest.Test(t, func(t *testing.T) {
		s.pairRelease = make(chan struct{})
		s.pairWorkers = &sync.WaitGroup{}
		s.pairWorkers.Add(1)
		start := time.Now()
		a.waitForAgentPair(t.Context(), "another peer")
		if time.Since(start) != 0 {
			t.Fatal("delayed an unrelated peer")
		}
		wait := func(ctx context.Context) chan struct{} {
			done := make(chan struct{})
			go func() { a.waitForAgentPair(ctx, s.Fingerprint); close(done) }()
			synctest.Wait()
			select {
			case <-done:
				t.Fatal("follow-up skipped the active pair")
			default:
			}
			return done
		}
		// The next request can arrive before teardown begins.
		early := wait(t.Context())
		a.end(s, "done")
		late := wait(t.Context())
		ctx, cancel := context.WithCancel(t.Context())
		canceled := wait(ctx)
		cancel()
		<-canceled
		if time.Since(start) != 0 {
			t.Fatal("canceled request waited for a timeout")
		}
		time.Sleep(250 * time.Millisecond)
		s.pairWorkers.Done()
		<-early
		<-late
		if a.in != nil || time.Since(start) != 250*time.Millisecond {
			t.Fatal("requests did not resume immediately after cleanup")
		}
	})
}

func TestAgentPairFollowupTimeout(t *testing.T) {
	a, s, _ := agentPairGrant(t)
	synctest.Test(t, func(t *testing.T) {
		s.pairRelease = make(chan struct{})
		start := time.Now()
		a.waitForAgentPair(t.Context(), s.Fingerprint)
		if time.Since(start) != time.Second || a.in != s || !a.live(s) {
			t.Fatal("follow-up must not claim or cancel a busy provider")
		}
	})
}

func TestAgentPairRequesterPoll(t *testing.T) {
	a, s, m := agentPairGrant(t)
	a.in, a.out, a.sdkLinks, s.Reconnect = nil, []*session{s}, map[string]string{}, true
	for _, frame := range [][]byte{pairInitFrame(m, 1, 1), pairSubmitFrame(m, []uint32{1}, []uint32{2}, 1, 1)} {
		next, _, err := a.planExpert(s, frame)
		if err != nil || !a.commitExpert(s, next) {
			t.Fatal("requester rejected valid pair")
		}
	}
	poll := m.header(agentPairCollect, 0, 0)
	for _, tc := range []struct {
		first, second, status byte
		ok                    bool
	}{{0, 0, 1, true}, {1, 1, 1, true}, {1, 0, 1, false}, {0, 1, 1, false}, {0, 0, 0, false}, {1, 1, 0, false}} {
		client, provider := net.Pipe()
		s.data = client
		response := make([]byte, 2*agentReplySize)
		response[0], response[1], response[agentReplySize], response[agentReplySize+1] = 1, tc.first, tc.status, tc.second
		go func() {
			defer provider.Close()
			provider.SetDeadline(time.Now().Add(time.Second))
			if frame, err := readExpert(provider, 0); err == nil && bytes.Equal(frame, poll) {
				writeExpert(provider, response)
			}
		}()
		got, err := a.expertCall(s, poll)
		client.Close()
		if tc.ok && (err != nil || !bytes.Equal(got, response)) || !tc.ok && (err != errProtocol || got != nil) {
			t.Fatalf("unexpected paired poll result for %+v, error %v", tc, err)
		}
	}
}
