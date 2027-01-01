package main

import (
	"testing"
	"time"
)

func TestCoderWaveReservesShorterWorkForSlowPeer(t *testing.T) {
	now := time.Now()
	n := newCoderNode(nil, "", false)
	pc := clusterRoute{pin: "pc", peer: "session", coderSlots: 4}
	peers := []clusterRoute{pc}
	for _, limit := range []int{512, 256, 64} {
		for range 4 {
			n.queue = append(n.queue, &coderCall{queued: now, limit: limit})
		}
	}
	trainCoder(&n.forecast, now, clusterRoute{}, time.Second, 4)
	if n.firstWave(now, peers, true) != nil {
		t.Fatal("unmeasured peer")
	}
	trainCoder(&n.forecast, now, pc, 5*time.Second, 4)
	plan := n.firstWave(now, peers, true)
	if len(plan) != 8 {
		t.Fatal("failed to fill eight lanes", len(plan))
	}
	for _, c := range n.queue {
		target, ok := plan[c]
		if c.limit == 512 && (!ok || target.pin != "") || c.limit == 256 && ok || c.limit == 64 && (!ok || target.pin != "pc") {
			t.Fatalf("unexpected placement for %d", c.limit)
		}
	}
	if len(n.occupied) != 0 || len(n.queue) != 12 {
		t.Fatal("planning mutated admission state")
	}
	n.queue[2].localOnly = true
	if n.firstWave(now, peers, true) != nil {
		t.Fatal("control included")
	}
	n.queue[2].localOnly = false
	n.occupied[pc.pin] = 1
	if n.firstWave(now, peers, true) != nil {
		t.Fatal("plan reused a busy slot")
	}
	n.occupied[pc.pin] = 0
	if n.firstWave(now.Add(31*time.Second), peers, true) != nil || n.firstWave(now, peers, false) != nil {
		t.Fatal("age or unavailability ignored")
	}
}

func TestCoderWavePrefersReliableLaneForLongReplies(t *testing.T) {
	now := time.Now()
	n := newCoderNode(nil, "", false)
	pc := clusterRoute{pin: "peer", peer: "run", coderSlots: 2}
	for _, p := range []clusterRoute{{}, pc} {
		trainCoder(&n.forecast, now, p, time.Second, 4)
	}
	for _, limit := range []int{512, 512, 256, 256, 256, 256} {
		n.queue = append(n.queue, &coderCall{queued: now, limit: limit})
	}
	for range 8 {
		n.quality.record(now, "", "", 512, coderAnswer{Text: "answer", PromptTokens: 200, CompletionTokens: 512, Finish: "length"})
		n.quality.record(now, pc.pin, pc.peer, 512, coderAnswer{Text: "answer", PromptTokens: 200, CompletionTokens: 381, Finish: "stop"})
	}
	plan := n.firstWave(now, []clusterRoute{pc}, true)
	if len(plan) != 6 || plan[n.queue[0]].pin != pc.pin || plan[n.queue[1]].pin != pc.pin {
		t.Fatal("ignored excess clipping for long requests")
	}
	for _, c := range n.queue[2:] {
		if plan[c].pin != "" {
			t.Fatal("penalty spilled across budgets")
		}
	}
	if n.forecast.predict(now, n.queue[0], pc) != n.forecast.predict(now, n.queue[0], clusterRoute{}) {
		t.Fatal("quality bias changed reported time")
	}
}

func TestCoderWaveAccountsForRemainingTimeOnRefill(t *testing.T) {
	now := time.Now()
	n := newCoderNode(nil, "", false)
	pc := clusterRoute{pin: "p", peer: "one", coderSlots: 4}
	peers := []clusterRoute{pc}
	trainCoder(&n.forecast, now, pc, 5*time.Second, 4)
	trainCoder(&n.forecast, now, clusterRoute{}, time.Second, 4)
	for range 4 {
		n.queue = append(n.queue, &coderCall{queued: now.Add(-3 * time.Second), limit: 256})
		n.running[&agentBatch{}] = &coderCall{started: now.Add(-3 * time.Second), estimate: 5 * time.Second}
	}
	n.occupied[""] = 4
	// Aged jobs still complete sooner after a short wait on the Mac.
	if p := n.firstWave(now, peers, true); p == nil || len(p) != 0 {
		t.Fatal("put a long tail on the slower peer")
	}
	// A free peer can help with short work behind those jobs.
	short := &coderCall{queued: now, limit: 64}
	n.queue = append(n.queue, short)
	if p := n.firstWave(now, peers, true); len(p) != 1 || p[short].pin != pc.pin {
		t.Fatal("missed short backfill", len(p))
	}
	for b := range n.running {
		delete(n.running, b)
		break
	}
	n.occupied[""]--
	if p := n.firstWave(now, peers, true); len(p) != 2 || p[short].pin != pc.pin {
		t.Fatal("failed to dispatch on release", len(p))
	} else if target, ok := p[n.queue[0]]; !ok || target.pin != "" {
		t.Fatal("wrong lane for waiting work")
	}
	if n.firstWave(now.Add(4*time.Second), peers, true) != nil {
		t.Fatal("trusted overdue forecast")
	}
}

func TestCoderWaitingTimeSeparateFromQuality(t *testing.T) {
	now := time.Now()
	n := newCoderNode(nil, "", false)
	trainCoder(&n.forecast, now, clusterRoute{}, time.Second, 4)
	n.quality = coderQuality{peer: "pc", solo: true, bias: [3]int{0, -50, 0}}
	n.occupied[""] = 4
	n.running[&agentBatch{}] = &coderCall{started: now, estimate: 10 * time.Second}
	call := &coderCall{limit: 256, size: 640}
	raw := n.forecast.predict(now, call, clusterRoute{})
	if got := n.localFinish(now, call); got != 10*time.Second+raw+raw/2 {
		t.Fatal("quality bias changed waiting time", got)
	}
}
