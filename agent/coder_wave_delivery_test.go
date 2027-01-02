package main

import (
	"context"
	"testing"
	"testing/synctest"
	"time"
)

func deliveryFixture(now time.Time) (*coderNode, clusterRoute) {
	n := newCoderNode(nil, "", false)
	n.forecast.group = "group"
	for range 12 {
		call := &coderCall{queued: now, limit: 512, size: 640}
		b := &agentBatch{}
		n.queue = append(n.queue, call)
		n.running[b] = call
	}
	return n, clusterRoute{pin: "peer", peer: "one", coderSlots: 4}
}

func deliveryRate(f *coderForecast, at time.Time, p clusterRoute, elapsed time.Duration) {
	for range 4 {
		f.record(at, p.pin, p.peer, 512, elapsed, coderAnswer{Text: "answer", PromptTokens: 160, CompletionTokens: 400, Finish: "stop"})
	}
}

func TestCoderDeliveryOnlyComparableBursts(t *testing.T) {
	now := time.Now()
	for _, tc := range []string{"mixed", "short", "history", "control", "busy", "many peers", "unavailable", "too old"} {
		n, p := deliveryFixture(now)
		peers := []clusterRoute{p}
		switch tc {
		case "mixed":
			n.queue[1].limit = 256
		case "short":
			for _, c := range n.queue {
				c.limit = 256
			}
		case "history":
			n.queue[2].size *= 3
		case "control":
			n.queue[3].localOnly = true
		case "busy":
			n.running[&agentBatch{}] = &coderCall{}
		case "many peers":
			peers = append(peers, clusterRoute{pin: "other", coderSlots: 4})
		case "too old":
			n.queue[4].queued = now.Add(-3 * time.Second)
		}
		n.trackDelivery(now, peers, tc != "unavailable")
		for _, c := range n.queue {
			if c.delivery != nil {
				t.Fatalf("tracked %s", tc)
			}
		}
	}
}

func TestCoderDeliveryLastGapAndExpiry(t *testing.T) {
	start := time.Now()
	n, p := deliveryFixture(start)
	peers := []clusterRoute{p}
	n.trackDelivery(start, peers, true)
	d := n.queue[0].delivery
	if d == nil {
		t.Fatal("missing cohort")
	}
	f := &n.forecast
	for range 6 {
		f.delivered(start.Add(48*time.Second), d, clusterRoute{})
	}
	for range 5 {
		f.delivered(start.Add(72*time.Second), d, p)
	}
	if f.last.count != 0 {
		t.Fatal("trained on partial burst")
	}
	invalid := *d
	invalid.invalid = true
	f.delivered(start.Add(72*time.Second), &invalid, p)
	if f.last.count != 0 {
		t.Fatal("trained on retry")
	}
	f.delivered(start.Add(72*time.Second), d, p)
	if f.last.count != 12 {
		t.Fatal("lost complete burst")
	}
	at := d.end().Add(193 * time.Second)
	deliveryRate(f, d.end(), p, 32*time.Second)
	f.refresh("group", peers, at)
	if f.predict(at, n.queue[0], p) != 0 {
		t.Fatal("treated a cold slot as warm")
	}
	if a, b := n.deliveryCost(at, d, 0, clusterRoute{}, 4), n.deliveryCost(at, d, 1, p, 4); a != 8*time.Second || b != 12*time.Second {
		t.Fatal("lost gap", a, b)
	}
	for _, tc := range []string{"restart", "left", "capacity", "cluster", "expired"} {
		g := *f
		when := at
		q := p
		switch tc {
		case "restart":
			q.peer = "two"
		case "left":
			q.pin = "other"
		case "capacity":
			q.coderSlots = 2
		case "cluster":
			g.group = "other"
		case "expired":
			when = d.end().Add(4 * time.Minute)
		}
		g.refresh("group", []clusterRoute{q}, when)
		if g.last.count != 0 {
			t.Fatal("retained invalid history", tc)
		}
	}
}

// Four prior completions, four local slots busy and one peer slot free.
// The final long request will make the split 7/5 if the Mac takes it.
func lastDelivery(start time.Time) (*coderNode, clusterRoute) {
	n, p := deliveryFixture(start)
	n.trackDelivery(start, []clusterRoute{p}, true)
	d := n.queue[0].delivery
	d.done = [2]int{2, 2}
	idx := 0
	for k, c := range n.running {
		switch {
		case idx < 4:
			delete(n.running, k)
		case idx < 11:
			c.started = start
			c.estimate = 26 * time.Second
			if idx >= 8 {
				c.pin = p.pin
				c.estimate = 36 * time.Second
			}
			n.occupied[c.pin]++
		default:
			n.queue = []*coderCall{c}
		}
		idx++
	}
	deliveryRate(&n.forecast, start, clusterRoute{}, 26*time.Second)
	deliveryRate(&n.forecast, start, p, 36*time.Second)
	return n, p
}

func TestCoderDeliveryRefillBoundedWait(t *testing.T) {
	start := time.Now()
	now := start.Add(29 * time.Second)
	n, p := lastDelivery(start)
	peers := []clusterRoute{p}
	if plan := n.firstWave(now, peers, true); plan == nil || len(plan) != 0 {
		t.Fatal("extra full decode on late side")
	}
	if n.firstWave(now, nil, true) != nil || n.firstWave(now, peers, false) != nil {
		t.Fatal("waiting for missing device")
	}
	if plan := n.firstWave(now.Add(5*time.Second), peers, true); plan != nil {
		t.Fatal("waited beyond deadline")
	}
	if plan := n.firstWave(now.Add(6*time.Second), peers, true); plan != nil {
		t.Fatal("deadline extended by tick")
	}
	n, _ = lastDelivery(start)
	if plan := n.firstWave(now, peers, true); plan == nil || len(plan) != 0 {
		t.Fatal("did not wait for a busy lane")
	}
	for k, c := range n.running {
		if c.pin == "" && !c.started.IsZero() {
			delete(n.running, k)
			n.occupied[""]--
			c.delivery.done[0]++
			break
		}
	}
	plan := n.firstWave(now.Add(time.Second), peers, true)
	if target, ok := plan[n.queue[0]]; !ok || target.pin != "" {
		t.Fatal("did not release on actual finish")
	}
}

func TestCoderDeliveryWakesWithoutTickOrCompletion(t *testing.T) {
	for _, elapsed := range []time.Duration{29 * time.Second, 33 * time.Second} {
		t.Run(elapsed.String(), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				now := time.Now()
				n, p := lastDelivery(now.Add(-elapsed))
				a := &agent{coder: n}
				plan := a.planCoderWaveLocked(now, []clusterRoute{p}, true)
				if plan == nil || len(plan) != 0 {
					t.Fatal("expected a held refill")
				}
				// Pressure arrives after scheduling. No slot releases and no
				// periodic tick runs. The deadline must recheck admission.
				a.mu.Lock()
				a.pressureSamples = 1
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				b := &agentBatch{ctx: ctx}
				n.queue[0].batch = b
				a.team = &agentTeam{active: map[*agentBatch]context.CancelFunc{b: cancel}}
				a.mu.Unlock()
				pending := func() int {
					a.mu.Lock()
					defer a.mu.Unlock()
					return len(n.queue)
				}
				wait := min(5*time.Second, 35*time.Second-elapsed)
				time.Sleep(wait - time.Nanosecond)
				synctest.Wait()
				if pending() != 1 || ctx.Err() != nil {
					t.Fatal("woke early")
				}
				time.Sleep(time.Nanosecond)
				synctest.Wait()
				if pending() != 0 || ctx.Err() == nil {
					t.Fatal("missed deadline or bypassed pressure check")
				}
			})
		})
	}
}

func TestCoderDeliveryQualityAndPartialHistory(t *testing.T) {
	now := time.Now()
	n, p := lastDelivery(now)
	peers := []clusterRoute{p}
	n.quality = coderQuality{peer: p.pin, solo: true, bias: [3]int{0, 0, -50}}
	if target, ok := n.firstWave(now.Add(29*time.Second), peers, true)[n.queue[0]]; !ok || target.pin != p.pin {
		t.Fatal("ignored correctness bias")
	}
	n.quality = coderQuality{}
	d := n.queue[0].delivery
	n.forecast.last = coderDelivery{group: "group", pin: p.pin, run: p.peer, slots: 4, count: 12, limit: 512,
		start: now.Add(-240 * time.Second), done: [2]int{6, 6}, last: [2]time.Time{now.Add(-192 * time.Second), now.Add(-168 * time.Second)}}
	delete(n.forecast.rates, p.pin)
	if plan := n.firstWave(now.Add(29*time.Second), peers, true); plan == nil || len(plan) != 0 {
		t.Fatal("lost history after local controls")
	}
	if n.forecast.predict(now.Add(29*time.Second), n.queue[0], p) != 0 {
		t.Fatal("invented a slot estimate")
	}
	d.invalid = true
	if plan := n.balanceDelivery(now.Add(29*time.Second), p); plan != nil {
		t.Fatal("retried wave remained eligible")
	}
}

func TestCoderDeliveryCanFavorEitherDevice(t *testing.T) {
	start := time.Now()
	n, p := lastDelivery(start)
	// Mirror the last four completions on a faster peer. A local slot
	// opened first, but the next peer slot will finish the tail sooner.
	n.occupied[""], n.occupied[p.pin] = 3, 4
	for _, c := range n.running {
		if c.started.IsZero() {
			continue
		}
		if c.pin == "" {
			c.pin = p.pin
		} else {
			c.pin = ""
		}
	}
	n.forecast.rates = nil
	deliveryRate(&n.forecast, start, clusterRoute{}, 36*time.Second)
	deliveryRate(&n.forecast, start, p, 26*time.Second)
	now := start.Add(29 * time.Second)
	if plan := n.firstWave(now, []clusterRoute{p}, true); plan == nil || len(plan) != 0 {
		t.Fatal("ignored faster remote worker")
	}
	if target, ok := n.chooseAt(now, n.queue[0], nil, true); !ok || target.pin != "" {
		t.Fatal("did not return to local execution after losing peer")
	}
	for _, c := range n.running {
		c.estimate = 0
	}
	if plan := n.balanceDelivery(now, p); plan != nil {
		t.Fatal("waited on an unknown release time")
	}
}
