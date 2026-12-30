package dispatch

import (
	"slices"
	"testing"
	"testing/synctest"
	"time"
)

func TestContinuousRefillRequiresSameGroupAndPolicy(t *testing.T) {
	for _, name := range []string{"same group", "different group", "fixed grant", "different model", "one slot"} {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				const ms = time.Millisecond
				q := New(4)
				w := Worker{ID: "node", Model: "m", Group: "team", Slots: 2, Continuous: true, TrackStart: true}
				leader := start(t, q, []Worker{w}, 60*ms, Sample{})
				partner := start(t, q, []Worker{w}, 10*ms, Sample{})
				switch name {
				case "different group":
					w.Group = "different"
				case "fixed grant":
					w.Continuous = false
				case "different model":
					w.Model = "other"
				case "one slot":
					w.Slots = 1
				}
				third := start(t, q, []Worker{w}, 10*ms, Sample{})
				x, y, z := <-leader, <-partner, <-third
				if x.err != nil || y.err != nil || z.err != nil || !x.Parallel || !y.Parallel || y.Wait != 0 {
					t.Fatal(x, y, z)
				}
				if name == "same group" {
					if !z.Parallel || z.Wait != 10*ms {
						t.Fatal("vacant slot was not refilled", z)
					}
				} else if z.Parallel || z.Wait != 60*ms {
					t.Fatal("incompatible refill", z)
				}
			})
		})
	}
}

func TestPlanTwoRefillablePairs(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const ms = time.Millisecond
		q := New(8)
		local := Worker{ID: "local", Model: "m", Slots: 2}
		peer := Worker{ID: "peer", Model: "m", Slots: 2, Group: "team", Continuous: true}
		nodes := []Worker{peer, local}
		tasks := []Request{{"m", 1, 2}, {"m", 2, 2}, {"m", 3, 2}, {"m", 4, 2}, {"m", 5, 2}, {"m", 6, 2}}
		cold := q.PlanBatch(tasks, nodes)
		if !slices.Equal(cold.Order, []int{5, 4, 0, 1, 3, 2}) || !cold.Until.IsZero() {
			t.Fatal("cold slots should get the shortest overflow tasks", cold)
		}
		fixed := peer
		fixed.Continuous = false
		if plan := q.PlanBatch(tasks, []Worker{local, fixed}); plan.Workers != nil {
			t.Fatal("fixed grant treated as refillable", plan)
		}
		for _, w := range nodes {
			q.observe(w, Sample{ms, 8 * ms, 8 * ms})
			w.Parallel = true
			for range 2 {
				q.observe(w, Sample{ms, 10 * ms, 10 * ms})
			}
		}
		asks := slices.Repeat([]Request{{"m", 1, 2}}, 8)
		if !q.PairStillFits(peer, asks[0]) || q.PairStillFits(fixed, asks[0]) {
			t.Fatal("only a refillable peer should remain bound to the plan")
		}
		for _, order := range [][]Worker{nodes, {local, peer}} {
			plan := q.PlanBatch(asks, order)
			if !plan.Until.After(time.Now()) || !slices.Equal(plan.Workers, []string{"peer", "peer", "peer", "peer", "local", "local", "local", "local"}) {
				t.Fatal("identical workers should split two waves of four", plan)
			}
		}
		// Rising read wait on both solo and parallel profiles shifts the
		// estimate for the entire peer, even if its queue is currently idle.
		for _, parallel := range []bool{false, true} {
			w := peer
			w.Parallel = parallel
			q.observeRun(w, Sample{ms, 100 * ms, 100 * ms}, readPhases{
				prefill: ReadSample{100, 95 * ms, 1}, decode: ReadSample{100, 95 * ms, 1},
			})
		}
		plan := q.PlanBatch(asks, nodes)
		if !slices.Equal(plan.Workers, slices.Repeat([]string{"local"}, 8)) {
			t.Fatal("predicted read penalty should keep the batch local", plan)
		}
		for _, parallel := range []bool{false, true} {
			w := peer
			w.Parallel = parallel
			q.observeRun(w, Sample{ms, 9 * ms, 9 * ms}, readPhases{
				prefill: ReadSample{100, 4 * ms, 1}, decode: ReadSample{100, 4 * ms, 1},
			})
		}
		plan = q.PlanBatch(asks, nodes)
		if !slices.Contains(plan.Workers, "peer") || !slices.Contains(plan.Workers, "local") {
			t.Fatal("warmed reads should put both workers back in use", plan)
		}
		time.Sleep(lifetime)
		if plan := q.PlanBatch(asks, nodes); !plan.Until.IsZero() || q.PairStillFits(peer, asks[0]) {
			t.Fatal("expired run still binding a peer", plan)
		}
	})
}
