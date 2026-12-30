package dispatch

import (
	"math"
	"slices"
	"testing"
	"testing/synctest"
	"time"
)

func TestPlanBatch(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(16)
		fast := Worker{ID: "fast", Model: "m", Slots: 2}
		peer := Worker{ID: "peer", Model: "m", Slots: 1, Group: "batch"}
		nodes := []Worker{peer, fast}
		short, long := Request{"m", 8, 4}, Request{"m", 20, 4}
		mixed := []Request{long, short, long, long, long}
		noPlan := func(why string, tasks []Request, workers []Worker) {
			t.Helper()
			if got := q.PlanBatch(tasks, workers); got.Workers != nil || !got.Until.IsZero() {
				t.Fatalf("%s should use live scheduling, got %v", why, got)
			}
		}
		noPlan("cold", mixed, nodes)
		const ms = time.Millisecond
		q.observe(fast, Sample{ms, 480 * ms, 400 * ms})
		q.observe(peer, Sample{ms, 2450 * ms, 2 * time.Second})
		noPlan("missing parallel timings", mixed, nodes)
		pair := fast
		pair.Parallel = true
		for range 2 {
			q.observe(pair, Sample{ms, 600 * ms, 500 * ms})
		}
		for _, size := range []int{2, 3, 7} {
			got := q.PlanBatch(slices.Repeat([]Request{short}, size), nodes)
			if !slices.Equal(got.Workers, slices.Repeat([]string{"fast"}, size)) {
				t.Fatalf("unexpected long tail on %d tasks: %v", size, got)
			}
		}
		got := q.PlanBatch(mixed, nodes)
		if !slices.Equal(got.Workers, []string{"fast", "peer", "fast", "fast", "fast"}) ||
			!slices.Equal(got.Order, []int{0, 2, 3, 4, 1}) ||
			!got.Until.After(time.Now()) || got.Until.After(time.Now().Add(lifetime)) {
			t.Fatalf("short job did not move to peer: %v", got)
		}
		noPlan("multiple models", []Request{long, {"other", 8, 4}}, nodes)
		noPlan("duplicate worker", mixed, []Worker{fast, fast})
		noPlan("extra node", mixed, append(nodes, Worker{ID: "extra"}))
		noPlan("no peer", mixed, nodes[1:])
		noPlan("invalid budget", []Request{short, {"m", math.MaxInt, 1}}, nodes)
		noPlan("too many requests", slices.Repeat(mixed, 2), nodes)
		q.jobs = []*ticket{{active: fast.ID}}
		noPlan("busy", mixed, nodes)
		q.jobs = nil
		if !q.PairStillFits(fast, short) || q.PairStillFits(peer, short) {
			t.Fatal("only the measured pair should remain eligible")
		}
		q.observe(pair, Sample{ms, 2600 * ms, 2 * time.Second})
		if q.PairStillFits(fast, short) {
			t.Fatal("contention must release waiting tasks from the plan")
		}
		noPlan("contention", mixed, nodes)
		time.Sleep(lifetime)
		noPlan("expired samples", mixed, nodes)
	})
}
