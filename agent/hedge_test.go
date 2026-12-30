package main

import (
	"context"
	"encoding/binary"
	"testing"
	"testing/synctest"
	"time"

	"github.com/andoma93/Ramo/agent/dispatch"
)

func hedgeRow(tokens int) []byte {
	r := newAnswer(512)
	setAnswerCount(r, tokens)
	for i := range tokens {
		binary.LittleEndian.PutUint32(r[18+i*4:], uint32(i+1))
	}
	return r
}

func TestHedgeAcceptsEntireObservedTokenPrefixOnly(t *testing.T) {
	for _, count := range []int{8, 128, 255, 256, 510} {
		remote := hedgeRow(count)
		valid := hedgeRow(511)
		if !matchesPrefix(remote, valid, 512) || matchesPrefix(remote, valid, 511) ||
			matchesPrefix(remote, remote, 512) || matchesPrefix(remote, hedgeRow(count-1), 512) {
			t.Fatalf("bad boundary at %d tokens", count)
		}
		for _, pos := range []int{0, count / 2, count - 1} {
			bad := hedgeRow(511)
			bad[18+pos*4+3] = 1
			if matchesPrefix(remote, bad, 512) {
				t.Fatalf("prefix mismatch accepted at %d", pos)
			}
		}
	}
	malformed := hedgeRow(8)
	setAnswerCount(malformed, 65000)
	for _, row := range [][]byte{nil, {}, newAnswer(16), hedgeRow(7), malformed} {
		if matchesPrefix(row, hedgeRow(511), 512) || matchesPrefix(hedgeRow(8), row, 512) {
			t.Fatal("invalid candidate")
		}
	}
}

func TestHedgeStopsAtFirstConflictingFrame(t *testing.T) {
	const known = 257
	peer := hedgeRow(known)
	codec := &largeTokenizer{code: vulkanModelCode, pieces: make([]string, 513)}
	for i := 1; i < len(codec.pieces); i++ {
		codec.pieces[i] = "x"
	}
	task := preparedTask{m: largeModels[vulkanModelCode], agentTask: agentTask{Model: q4DeepSeek, MaxTokens: 512},
		input: generationInput{ids: []uint32{4, 3, 2}, codec: codec}}
	for _, tc := range []struct {
		name        string
		outputSteps int // Includes a stop token, if any.
		reusable    bool
		candidate   bool
	}{
		{"first", 1, true, false},
		{"middle", 129, true, false},
		{"last", known, true, false},
		{"premature stop", 12, true, false},
		{"revoked", 5, false, false},
		{"cancelled", 3, false, false},
		{"bad status", 4, false, false},
		{"short frame", 6, false, false},
		{"empty piece", 2, false, false},
		{"invalid token", 7, false, false},
		{"step error", 8, false, false},
		{"natural stop", known + 3, true, true},
		{"at cap", 512, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			allowed := true
			calls := 0
			prefill := len(task.input.ids) - 1
			step := func(in []byte, size int) ([]byte, error) {
				calls++
				if calls == 1 {
					time.Sleep(time.Microsecond) // Ensure a measurable prefill.
				}
				if len(in) != 4 || size != 5 || calls > prefill+tc.outputSteps {
					t.Fatal("invalid or unnecessary helper call", calls)
				}
				i := calls - prefill
				id := uint32(i)
				if i <= 0 {
					id = idleToken
				} else if i == tc.outputSteps {
					switch tc.name {
					case "first", "middle", "last":
						id ^= 256 // Match the low byte, disagree on the token ID.
					case "natural stop", "premature stop":
						id = 100001
					case "revoked":
						allowed, id = false, 1
					case "cancelled":
						cancel()
						id = 1
					case "bad status":
						return []byte{0, 1, 0, 0, 0}, nil
					case "short frame":
						return []byte{1}, nil
					case "empty piece":
						id = 0
					case "invalid token":
						id = task.m.vocabulary
					case "step error":
						return []byte{1, 1, 0, 0, 0}, errAgent
					}
				}
				return binary.LittleEndian.AppendUint32([]byte{1}, id), nil
			}
			row, reusable := generateHedge(ctx, task, peer[18:18+4*known], func() bool { return allowed }, step)
			if calls != prefill+tc.outputSteps || reusable != tc.reusable || (row != nil) != tc.candidate {
				t.Fatal("wrong stop, reset eligibility or output", calls, reusable, answerCount(row))
			}
			if tc.candidate {
				if !matchesPrefix(peer, row, task.MaxTokens) || answerCount(row) != tc.outputSteps-1 {
					t.Fatal("lost complete natural answer")
				}
				later := hedgeRow(known + 1)
				later[18+4*known] ^= 1
				if matchesPrefix(later, row, task.MaxTokens) {
					t.Fatal("initial snapshot overrode subsequent disagreement")
				}
			}
		})
	}
}

func TestHedgeHonorsScopeAndCancellation(t *testing.T) {
	if !expertSupported {
		t.Skip("uses Apple silicon approval fixture")
	}
	a, _ := catalogDesktop(t, policyOwner(t))
	a.cluster = loadClusters(a.me)
	a.expert = expertFixturePath(t, "normal")
	a.browse, a.enabled["fixture"] = true, true
	m := largeModels[vulkanModelCode]
	a.catalog.change(catalogToggle(a.me, m.id, true))
	bridge := &openCodeBridge{owner: a}
	a.openCode = bridge
	on := true
	a.setOpenCodeLocked(command{OpenCodeEnabled: &on, Fingerprint: a.me.fingerprint})
	pin := policyOwner(t).fingerprint
	clusterTrust(t, a, pin)
	a.cluster.ActiveID = randomID()
	a.cluster.Groups = []clusterGroup{{ID: a.cluster.ActiveID, Name: "test", Members: []string{pin}}}
	b, err := bridge.beginAgents(t.Context(), 1)
	if err != nil {
		t.Fatal(err)
	}
	defer b.close()
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	localCtx, stop := context.WithCancel(ctx)
	defer stop()
	task := preparedTask{m: m, agentTask: agentTask{Model: q4DeepSeek, MaxTokens: 128, allowHedge: true}}
	h := &localHedge{done: make(chan struct{}), row: hedgeRow(128), reservation: &dispatch.Hedge{Ctx: localCtx, Cancel: stop}}
	s := &generationSlot{ctx: ctx, task: task, row: hedgeRow(16), count: 16, hedge: h}
	check := func(want bool) {
		t.Helper()
		winner := s.speculate(b, pin, time.Now())
		if (winner != nil) != want || winner != nil && &winner[0] != &h.row[0] {
			t.Fatal("wrong speculative completion")
		}
	}
	check(false)
	close(h.done)
	check(false) // A matching but truncated answer cannot retire a live peer.
	// A genuine stop beyond the whole observed prefix is valid. Even
	// one newly received conflicting peer token must change that verdict.
	h.row = hedgeRow(17)
	check(true)
	s.row = hedgeRow(17)
	s.count = 17
	check(false)
	h.row = hedgeRow(127)
	h.row[18+4*16] ^= 1
	check(false)
	h.row = hedgeRow(127)
	check(true)
	s.task.allowHedge = false
	check(false)
	s.task.allowHedge = true
	s.task.Model = mixedDeepSeek
	check(false)
	s.task.Model = q4DeepSeek
	s.task.MaxTokens = 64
	check(false)
	s.task.MaxTokens = 128
	a.cluster.Groups[0].Members = nil
	check(false)
	a.cluster.Groups[0].Members = []string{pin}
	check(true)
	cancel()
	check(false)
	if !s.finishHedge() || localCtx.Err() == nil || (&generationSlot{}).finishHedge() {
		t.Fatal("unclean hedge release")
	}
}

func TestHedgeObservation(t *testing.T) {
	var seen agentResult
	j := &openCodeJob{updates: make(chan openCodeUpdate, 1), observeWorker: func(r agentResult) { seen = r }}
	c := &workerCall{job: j, done: make(chan struct{})}
	c.complete(agentResult{pin: "test", RoutedQ4: true, hedgeStarted: true, hedgeWon: true}, nil)
	if !seen.hedgeWon || !j.hedgeStarted || !j.hedgeWon || !j.routedQ4 || j.peer.Load() == nil || *j.peer.Load() != "test" {
		t.Fatal("lost worker telemetry or original authorization")
	}
	failed := &openCodeJob{updates: make(chan openCodeUpdate, 1), observeWorker: func(agentResult) {
		t.Fatal("observed a failed job as successful")
	}}
	(&workerCall{job: failed, done: make(chan struct{})}).complete(seen, errAgent)
	if failed.hedgeWon || failed.peer.Load() != nil {
		t.Fatal("published speculative success after failure")
	}
}

func TestHedgeTeardownWaitsForCleanupOutsideGrant(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		grant, stop := context.WithCancel(t.Context())
		defer stop()
		sibling, cancel := context.WithCancel(t.Context())
		defer cancel()
		shadow, release := context.WithCancel(t.Context())
		defer release()
		h := &localHedge{done: make(chan struct{}), reservation: &dispatch.Hedge{Ctx: shadow, Cancel: release}}
		loser := &generationSlot{ctx: t.Context(), hedge: h}
		g := &continuousGrant{ctx: grant, cancel: stop, bridge: &openCodeBridge{owner: &agent{}}}
		g.slots[1] = &generationSlot{ctx: sibling}
		retired := make(chan bool, 1)
		go func() { retired <- loser.finishHedge() }()
		synctest.Wait()
		g.cancelIfEmpty()
		if len(retired) != 0 || shadow.Err() == nil || sibling.Err() != nil || grant.Err() != nil {
			t.Fatal("early release or sibling interruption")
		}
		close(h.done)
		if !<-retired {
			t.Fatal("missing hedge attribution after cleanup")
		}
		cancel()
		g.cancelIfEmpty()
		if grant.Err() == nil {
			t.Fatal("grant still active after last child left")
		}
	})
}
