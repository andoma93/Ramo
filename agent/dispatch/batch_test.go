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
		orderOnly := func(why string, workers []Worker, want []int) {
			t.Helper()
			got := q.PlanBatch(mixed, workers)
			if !slices.Equal(got.Order, want) || !slices.Equal(got.Workers, make([]string, len(mixed))) || !got.Until.IsZero() {
				t.Fatalf("%s should only order registration, got %v", why, got)
			}
		}
		orderOnly("cold", nodes, []int{0, 2, 1, 3, 4})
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
		orderOnly("no peer", nodes[1:], []int{0, 2, 3, 4, 1})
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
		orderOnly("expired samples", nodes, []int{0, 2, 1, 3, 4})
	})
}

func TestPlanColdOrder(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(8)
		worker := Worker{ID: "refill", Model: "m", Slots: 2}
		grant := Worker{ID: "once", Model: "m", Slots: 1, Group: "g"}
		nodes := []Worker{worker, grant}
		asks := []Request{{"m", 1, 1}, {"m", 4, 4}, {"m", 3, 1}, {"m", 1, 1}, {"m", 2, 4}}
		check := func(tasks []Request, workers []Worker, want ...int) {
			t.Helper()
			got := q.PlanBatch(tasks, workers)
			if !slices.Equal(got.Order, want) || !slices.Equal(got.Workers, make([]string, len(want))) || !got.Until.IsZero() {
				t.Fatalf("got %+v, want order %v without binding a worker", got, want)
			}
		}
		check(asks, nodes, 1, 4, 0, 2, 3)
		check(asks[:3], nodes, 1, 2, 0)
		check(asks, nodes[:1], 1, 4, 2, 0, 3)
		check(slices.Repeat(asks[:1], 8), nodes, 0, 1, 2, 3, 4, 5, 6, 7)
		check(asks[:2], nodes)
		check(asks[:2], nodes[:1])
		check(asks, nodes[1:])
		check(asks, nil)
		check(append(asks, Request{"other", 1, 1}), nodes)
		check(append(asks, Request{"m", math.MaxInt, 1}), nodes)
		other := grant
		other.Group = ""
		check(asks, []Worker{worker, other})
		q.jobs = []*ticket{{}}
		check(asks, nodes)
		check(asks, nodes[:1])
		q.jobs = nil
		// A measured peer with an unknown local pair is not an experiment.
		const ms = time.Millisecond
		q.observe(grant, Sample{ms, ms, ms})
		check(asks, nodes)
		time.Sleep(lifetime)
		q.observe(worker, Sample{ms, 10 * ms, ms})
		// Input is now more expensive than output. Use the same estimate
		// for both configurations instead of assuming equal token cost.
		check(asks, nodes[:1], 1, 2, 4, 0, 3)
		check(asks, nodes, 1, 2, 0, 4, 3)
		pair := worker
		pair.Parallel = true
		for range 2 {
			q.observe(pair, Sample{ms, 100 * ms, ms})
		}
		check(asks, nodes)
	})
}

func TestShortAnswersDoNotOverstateLocalTime(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(8)
		fast := Worker{ID: "fast", Model: "m", Slots: 2}
		peer := Worker{ID: "peer", Model: "m", Group: "batch", Slots: 1}
		pair := fast
		pair.Parallel = true
		const ms = time.Millisecond
		q.observe(fast, Sample{ms, 450 * ms, 450 * ms})
		for range 2 {
			q.observe(pair, Sample{ms, 650 * ms, 650 * ms})
		}
		q.observe(peer, Sample{ms, 2400 * ms, 3100 * ms})
		tasks := append([]Request{{"m", 20, 24}}, slices.Repeat([]Request{{"m", 32, 24}}, 6)...)
		check := func(want bool) {
			plan := q.PlanBatch(tasks, []Worker{fast, peer})
			if len(plan.Workers) != 7 || slices.Contains(plan.Workers, "peer") != want {
				t.Fatalf("expected peer=%t, got %+v", want, plan)
			}
			if tasks[0].Output != 24 {
				t.Fatal("prediction changed the actual budget")
			}
		}
		p := Placement{Worker: "fast", Model: "m"}
		check(true)
		for range 3 {
			q.RecordReply(p, 24, 10)
		}
		q.RecordReply(p, 24, 25)
		q.RecordReply(p, 24, 0)
		check(true)
		q.RecordReply(p, 24, 10)
		check(false)
		h := q.history[key{"fast", "m"}]
		if h.replies.typical(time.Now(), 24) != 11 || h.replies.typical(time.Now(), 64) != 64 {
			t.Fatal("missing or mixed budgets")
		}
		for range 8 {
			q.RecordReply(p, 24, 24)
		}
		check(true)
		time.Sleep(lifetime)
		if h.replies.typical(time.Now(), 24) != 24 {
			t.Fatal("expired sizes reused")
		}
	})
}
