package main

import (
	"fmt"
	"testing"
	"time"
)

func TestLocalStagePlan(t *testing.T) {
	if got := largeModels[4].localBoundary(); got != 15 {
		t.Fatalf("DeepSeek split %d", got)
	}
	if got := largeModels[3].localBoundary(); got <= 24 || got >= 32 {
		t.Fatalf("8-bit head not accounted for: %d", got)
	}
	if !enoughForLocal(24576, 7168, false) || enoughForLocal(24576, 7167, false) || enoughForLocal(24576, 9000, true) || enoughForLocal(4096, 9000, false) {
		t.Fatal("two workers and the host reserve must fit")
	}
}

func TestAutomaticPlacement(t *testing.T) {
	const ms = time.Millisecond
	m := largeModels[4]
	local := generationCost{prefill: 180 * ms, decode: 300 * ms}
	fast := generationCost{prefill: 120 * ms, decode: 240 * ms}
	promptOnly := generationCost{setup: 2 * time.Second, prefill: 60 * ms, decode: 400 * ms}
	slow := generationCost{prefill: 258 * ms, decode: 510 * ms}
	for _, tc := range []struct {
		name             string
		here, away       generationCost
		lag              time.Duration
		n, limit         int
		ready, wantLocal bool
	}{
		{"measure local first", generationCost{}, generationCost{}, 1 * ms, 20, 20, true, true},
		{"slow link", local, generationCost{}, 98 * ms, 20, 20, true, true},
		{"sample fast link", local, generationCost{}, 2 * ms, 20, 20, true, false},
		{"unprepared", local, fast, 2 * ms, 20, 20, false, true},
		{"measured faster", local, fast, 2 * ms, 20, 20, true, false},
		{"measured slower", local, slow, 2 * ms, 20, 20, true, true},
		{"congestion", local, fast, 480 * ms, 20, 20, true, true},
		{"long question", local, promptOnly, 4 * ms, 300, 8, true, false},
		{"long reply", local, promptOnly, 4 * ms, 12, 64, true, true},
		{"within margin", local, generationCost{prefill: 176 * ms, decode: 298 * ms}, ms, 30, 30, true, true},
		{"recent remote error", local, generationCost{failed: true}, ms, 10, 5, true, true},
		{"recent local error", generationCost{failed: true}, slow, ms, 10, 5, true, false},
		{"one token", generationCost{prefill: 180 * ms}, generationCost{prefill: 120 * ms}, ms, 32, 1, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			peer := clusterRoute{peer: "instance", latency: tc.lag}
			peer.OS = "Linux"
			if tc.ready {
				peer.Ready = 1 << m.code
			}
			got := orderAttempts([]generationAttempt{{node: peer, cost: tc.away}, {local: true, cost: tc.here}}, m, tc.n, tc.limit)
			if len(got) != 2 || got[0].local != tc.wantLocal {
				t.Fatal("unexpected placement")
			}
		})
	}
}

func TestPlacementHistory(t *testing.T) {
	a := &agent{}
	here, away := placementKey{4, ""}, placementKey{4, "instance"}
	a.observePlacement(here, generationCost{prefill: 200 * time.Millisecond, decode: time.Second})
	a.observePlacement(here, generationCost{prefill: 100 * time.Millisecond})
	v := a.placements[here]
	if v.prefill != 150*time.Millisecond || v.decode != time.Second {
		t.Fatal("lost prior decode measurement")
	}
	if a.placements.recent(here, v.updated.Add(16*time.Minute)) != (generationCost{}) {
		t.Fatal("old result retained")
	}
	if a.placements.recent(placementKey{3, ""}, v.updated) != (generationCost{}) {
		t.Fatal("model histories mixed")
	}
	node := clusterRoute{peer: away.peer, latency: time.Millisecond}
	node.Ready = 1 << 4
	node.OS = "Linux"
	p := generationAttempt{node: node}
	if !a.preferLocal(largeModels[4], 12, 16, p, []linkMetric{{Selected: true, Samples: 3, RTTMS: 145}}) || a.preferLocal(largeModels[4], 12, 16, p, []linkMetric{{Selected: true, Samples: 3, RTTMS: 2}}) {
		t.Fatal("selected route must be checked before transfer")
	}
	a.observePlacement(away, generationCost{failed: true})
	now := a.placements[away].updated
	if !a.placements.recent(away, now.Add(time.Second)).failed || a.placements.recent(away, now.Add(time.Minute)).failed {
		t.Fatal("retry delay")
	}
	for i := range 96 {
		a.observePlacement(placementKey{4, fmt.Sprint(i)}, generationCost{prefill: time.Second})
	}
	if len(a.placements) > 64 || a.placements[here] != v {
		t.Fatal("unbounded history or local baseline lost")
	}
}
