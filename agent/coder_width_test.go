package main

import (
	"testing"
	"time"
)

func TestCoderProviderWidth(t *testing.T) {
	old := selectCoderProfile("")
	next := selectCoderProfile("qwen3.5-9b")
	for _, tc := range []struct {
		profile coderProfile
		free    int64
		opt     bool
		want    int
	}{
		{old, 8192, true, 4},
		{next, 8192, false, 4},
		{next, 7936, true, 6},
		{next, 7935, true, 4},
		{next, 7424, true, 4},
		{next, 7423, true, 2},
	} {
		if got := tc.profile.providerSlots(tc.opt, func(need int64) bool { return need <= tc.free }); got != tc.want {
			t.Errorf("free %d, extended %t, got %d slots, expected %d", tc.free, tc.opt, got, tc.want)
		}
	}
	hint := packet{Caller: next.four, Adaptive: true}
	if next.advertisedSlots(hint, "Linux") != 6 || next.advertisedSlots(hint, "macOS") != 4 ||
		old.advertisedSlots(hint, "Linux") != 0 || next.advertisedSlots(packet{Caller: next.four}, "Linux") != 4 ||
		next.advertisedSlots(packet{Caller: next.two, Adaptive: true}, "Linux") != 2 ||
		old.advertisedSlots(packet{Caller: old.four, Adaptive: true}, "Linux") != 4 ||
		next.advertisedSlots(packet{Adaptive: true}, "Linux") != 0 {
		t.Fatal("model or platform mismatch in extended width negotiation")
	}
}

func TestCoderWidthRequiresLongBurst(t *testing.T) {
	now := time.Now()
	for _, kind := range []string{"long", "short", "mixed", "control", "small", "stale", "two peers"} {
		n, pc := deliveryFixture(now)
		pc.coderSlots = 6
		peers := []clusterRoute{pc}
		switch kind {
		case "short":
			for _, c := range n.queue {
				c.limit = 256
			}
		case "mixed":
			n.queue[5].limit = 128
		case "control":
			n.queue[0].localOnly = true
		case "small":
			for b, c := range n.running {
				if c == n.queue[10] || c == n.queue[11] {
					delete(n.running, b)
				}
			}
			n.queue = n.queue[:10]
		case "two peers":
			peers = append(peers, clusterRoute{pin: "second", coderSlots: 6})
		}
		n.trackDelivery(now, peers, true)
		if kind == "stale" {
			peers[0].peer = "replacement"
		}
		n.limitWidths(peers)
		for _, p := range peers {
			if (kind == "long" && p.coderSlots != 6) || (kind != "long" && p.coderSlots != 4) {
				t.Fatal(kind, p.coderSlots)
			}
		}
		if kind == "long" {
			deliveryRate(&n.forecast, now, clusterRoute{}, time.Second)
			deliveryRate(&n.forecast, now, pc, time.Second)
			plan := n.firstWave(now, peers, true)
			remote := 0
			for _, p := range plan {
				if p.pin == pc.pin {
					remote++
				}
			}
			if len(plan) != 10 || remote != 6 {
				t.Fatal("unexpected concurrency", len(plan), remote)
			}
		}
	}
}
