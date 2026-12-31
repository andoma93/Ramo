package main

import (
	"context"
	"testing"
	"time"
)

func trainCoder(f *coderForecast, at time.Time, p clusterRoute, elapsed time.Duration, samples int) {
	for range samples {
		f.record(at, p.pin, p.peer, 256, elapsed, coderAnswer{Text: "result", Finish: "stop", PromptTokens: 160, CompletionTokens: 128})
	}
}

func TestCoderForecastRetainsOnlyRecentAggregateCosts(t *testing.T) {
	now := time.Now()
	p := clusterRoute{pin: "A", peer: "one", coderSlots: 4}
	c := &coderCall{limit: 256, size: 640}
	f := coderForecast{group: "group"}
	f.record(now, p.pin, p.peer, 16, 2*time.Second, coderAnswer{Text: "ok", Finish: "stop", PromptTokens: 10, CompletionTokens: 2})
	f.record(now, p.pin, p.peer, 256, 2*time.Second, coderAnswer{Text: "bad", Finish: "length", PromptTokens: 10, CompletionTokens: 260})
	if len(f.rates) != 0 {
		t.Fatal("learned from a probe or invalid receipt")
	}
	trainCoder(&f, now, p, 6900*time.Millisecond, 2)
	if f.predict(now, c, p) != 0 {
		t.Fatal("unconfirmed estimate")
	}
	trainCoder(&f, now, p, 6900*time.Millisecond, 1)
	if got := f.predict(now, c, p); got != 6900*time.Millisecond {
		t.Fatalf("unexpected warm prediction %s", got)
	}
	longer := &coderCall{limit: 256, size: 1280}
	if f.predict(now, longer, p) <= f.predict(now, c, p) {
		t.Fatal("ignored prefill")
	}
	trainCoder(&f, now, p, time.Minute, 1)
	if f.predict(now, c, p) > 9*time.Second {
		t.Fatal("one stalled reply dominated the estimate")
	}
	if f.predict(now.Add(4*time.Minute), c, p) != 0 {
		t.Fatal("expired sample reused")
	}
	p.peer = "two"
	if f.predict(now, c, p) != 0 {
		t.Fatal("estimate survived restart")
	}
	f.refresh("group", []clusterRoute{p}, now)
	if len(f.rates) != 0 || f.fill != [3]float64{} {
		t.Fatal("stale peer stats")
	}
	trainCoder(&f, now, p, time.Second, 3)
	f.refresh("other", []clusterRoute{p}, now)
	if len(f.rates) != 0 || f.fill != [3]float64{} {
		t.Fatal("history crossed group boundary")
	}
}

func TestCoderForecastReordersEligibleGPUs(t *testing.T) {
	now := time.Now()
	n := newCoderNode(nil, "", false)
	c := &coderCall{limit: 256, queued: now, size: 640}
	n.queue = []*coderCall{c, c, c, c, c, c, c, c}
	a := clusterRoute{pin: "A", peer: "one", coderSlots: 4}
	b := clusterRoute{pin: "B", peer: "two", coderSlots: 4}
	peers := []clusterRoute{a, b}
	trainCoder(&n.forecast, now, a, 9*time.Second, 4)
	trainCoder(&n.forecast, now, b, 3*time.Second, 4)
	trainCoder(&n.forecast, now, clusterRoute{}, 7*time.Second, 4)
	if target, ok := n.chooseAt(now, c, peers, true); !ok || target.pin != b.pin {
		t.Fatal("ignored faster peer")
	}
	n.occupied[b.pin] = 4
	if target, ok := n.chooseAt(now, c, peers, false); !ok || target.pin != a.pin {
		t.Fatal("exceeded peer slots")
	}
	c.localOnly = true
	if _, ok := n.chooseAt(now, c, peers, false); ok {
		t.Fatal("local control escaped")
	}
	c.localOnly = false
	n.queue = []*coderCall{c}
	n.occupied[""] = 4
	n.running[&agentBatch{}] = &coderCall{started: now.Add(-6980 * time.Millisecond), estimate: 7 * time.Second}
	if _, ok := n.chooseAt(now, c, peers, true); ok || !c.deferred {
		t.Fatal("unnecessary slow offload")
	}
	if target, ok := n.chooseAt(now, c, peers, false); !ok || target.pin != a.pin || c.deferred {
		t.Fatal("waited for an unavailable local device")
	}
	c.queued = now.Add(-3 * time.Second)
	if target, ok := n.chooseAt(now, c, peers, true); !ok || target.pin != a.pin {
		t.Fatal("starved an old job")
	}
}

func TestCoderForecastMixedWaveUsesExpectedLength(t *testing.T) {
	now := time.Now()
	n := newCoderNode(nil, "", false)
	n.forecast.fill = [3]float64{0.7, 1, 0.1}
	n.occupied[""] = 1
	heavy := &coderCall{queued: now, limit: 256}
	light := &coderCall{queued: now, limit: 512}
	n.queue = []*coderCall{heavy, heavy, heavy, light, light, light, light}
	peers := []clusterRoute{{pin: "provider", coderSlots: 4}}
	if target, ok := n.chooseAt(now, heavy, peers, true); !ok || target.pin != "" {
		t.Fatal("used the larger ceiling instead of predicted work to identify the heavy job")
	}
}

func TestCoderDeferredCallRecheckedWithoutCompletion(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	n := newCoderNode(newCoderEngine("", "", 4), "", false)
	b := &agentBatch{ctx: ctx}
	c := &coderCall{batch: b, queued: time.Now(), deferred: true}
	n.queue = []*coderCall{c}
	a := &agent{coder: n, team: &agentTeam{active: map[*agentBatch]context.CancelFunc{b: cancel}}}
	a.checkCoderLocked()
	if len(n.queue) != 1 {
		t.Fatal("early tick reran placement")
	}
	c.queued = c.queued.Add(-3 * time.Second)
	a.checkCoderLocked()
	if len(n.queue) != 0 {
		t.Fatal("tick never reconsidered the cancelled deferred job")
	}
}
