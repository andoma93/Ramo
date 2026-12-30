package dispatch

import (
	"slices"
	"testing"
	"testing/synctest"
	"time"
)

func TestSoloLocalColdContinuousOverflow(t *testing.T) {
	for _, initial := range []string{"cold", "pair only"} {
		t.Run(initial, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				q := New(4)
				local := Worker{ID: "local", Model: "m", Slots: 1, TrackStart: true}
				peer := Worker{ID: "peer", Model: "m", Group: "team", Slots: 2, Continuous: true, TrackStart: true}
				nodes := []Worker{peer, local}
				const s = time.Second
				if initial == "pair only" {
					pair := peer
					pair.Parallel = true
					for range 2 {
						q.observe(pair, Sample{s, 100 * s, 128 * s})
					}
				}
				tasks := []Request{{"m", 1, 2}, {"m", 4, 2}, {"m", 2, 2}, {"m", 3, 2}}
				plan := q.PlanBatch(tasks, nodes)
				if !plan.Until.IsZero() || !slices.Equal(plan.Order, []int{1, 0, 3, 2}) {
					t.Fatal("expected shortest overflow, no worker binding", plan)
				}
				// Separate HTTP requests can arrive in different waves. The
				// live queue must enforce the same limit without a batch plan.
				sample := Sample{s, 22 * s, 29 * s}
				a := start(t, q, nodes, 52*s, sample)
				b := start(t, q, nodes, 135*s, Sample{s, 60 * s, 74 * s})
				c := start(t, q, nodes, 52*s, sample)
				d := start(t, q, nodes, 52*s, sample)
				for i, done := range []<-chan result{a, b, c, d} {
					got := <-done
					if got.err != nil || got.Attempts != 1 || got.Parallel || got.Slots != 1 ||
						(got.Worker == peer.ID) != (i == 1) || got.Calibration != (i == 1) ||
						got.Wait != []time.Duration{0, 0, 52 * s, 104 * s}[i] {
						t.Fatal("unexpected placement", i, got)
					}
				}
				if got := q.history[key{peer.ID, peer.Model}]; got.count != 1 || got.Sample.Decode != 74*s {
					t.Fatal("missing peer solo timing", got)
				}
			})
		})
	}
}

func TestSoloLocalMeasuredContinuousPeer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const s = time.Second
		q := New(4)
		local := Worker{ID: "local", Model: "m", Slots: 1}
		peer := Worker{ID: "peer", Model: "m", Group: "team", Slots: 2, Continuous: true}
		q.observe(local, Sample{s, 22 * s, 29 * s})
		q.observe(peer, Sample{s, 60 * s, 74 * s})
		pair := peer
		pair.Parallel = true
		for range 2 {
			q.observe(pair, Sample{s, 100 * s, 128 * s})
		}
		tasks := slices.Repeat([]Request{{"m", 1, 2}}, 4)
		for _, nodes := range [][]Worker{{peer, local}, {local, peer}} {
			plan := q.PlanBatch(tasks, nodes)
			if !plan.SerialLocal || !plan.Until.After(time.Now()) ||
				!slices.Equal(plan.Workers, []string{"peer", "local", "local", "local"}) {
				t.Fatal("expected one peer job, not an expensive remote pair", plan)
			}
		}
		// If faster reads make the pair worthwhile, both slots can run.
		for range 4 {
			q.observe(peer, Sample{s, 22 * s, 29 * s})
			q.observe(pair, Sample{s, 35 * s, 42 * s})
		}
		plan := q.PlanBatch(tasks, []Worker{peer, local})
		if !slices.Equal(plan.Workers, []string{"peer", "peer", "local", "local"}) {
			t.Fatal("faster pair never became eligible", plan)
		}
		time.Sleep(lifetime)
		if plan := q.PlanBatch(tasks, []Worker{peer, local}); !plan.Until.IsZero() {
			t.Fatal("expired placement still bound", plan)
		}
	})
}

func TestSoloLocalMeasuredSoloPeer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const s = time.Second
		q := New(8)
		local := Worker{ID: "local", Model: "m", Slots: 1}
		peer := Worker{ID: "peer", Model: "m", Group: "team", Slots: 2, Continuous: true}
		q.observe(local, Sample{s, 12 * s, 29 * s})
		q.observe(peer, Sample{s, 57 * s, 74 * s})
		nodes := []Worker{peer, local}
		tasks := slices.Repeat([]Request{{"m", 1, 2}}, 4)
		check := func(tasks []Request, expected []string) {
			t.Helper()
			plan := q.PlanBatch(tasks, nodes)
			if !plan.SerialLocal || !plan.SerialPeer || !plan.Until.After(time.Now()) ||
				!slices.Equal(plan.Workers, expected) {
				t.Fatal("expected conservative peer pricing", plan)
			}
		}
		check(tasks, []string{"peer", "local", "local", "local"})
		check(tasks[:3], []string{"local", "local", "local"})
		// When two serial timings fit easily, the queue can opportunistically
		// learn how well the peer handles concurrent work.
		for range 6 {
			q.observe(peer, Sample{s, 12 * s, 29 * s})
		}
		check(tasks, []string{"peer", "peer", "local", "local"})
	})
}

func TestMeasuredPairAvoidsUnpricedRemoteOverlap(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const ms = time.Millisecond
		q := New(8)
		mac := Worker{ID: "host", Model: "m", Slots: 2}
		peer := Worker{ID: "peer", Model: "m", Group: "group", Slots: 2, Continuous: true}
		q.observe(mac, Sample{ms, 220 * ms, 230 * ms})
		paired := mac
		paired.Parallel = true
		for range 2 {
			q.observe(paired, Sample{ms, 270 * ms, 270 * ms})
		}
		q.observe(peer, Sample{ms, 640 * ms, 650 * ms})
		jobs := []Request{{"m", 85, 256}, {"m", 95, 256}, {"m", 96, 256}, {"m", 92, 256}}
		for _, order := range [][]Worker{{mac, peer}, {peer, mac}} {
			plan := q.PlanBatch(jobs, order)
			if !plan.SerialPeer || plan.SerialLocal || !plan.Until.After(time.Now()) ||
				!slices.Equal(plan.Workers, []string{"host", "host", "host", "host"}) {
				t.Fatal("sent a second wave to an unmeasured peer pair", plan)
			}
			// A shorter job can profitably overlap with the host's first wave.
			mixed := slices.Clone(jobs)
			mixed[0], mixed[1] = Request{"m", 12, 24}, Request{"m", 12, 24}
			plan = q.PlanBatch(mixed, order)
			if !plan.SerialPeer || !slices.Contains(plan.Workers, "peer") {
				t.Fatal("short overflow was not eligible", plan)
			}
		}
		time.Sleep(lifetime)
		if plan := q.PlanBatch(jobs, []Worker{peer, mac}); !plan.Until.IsZero() {
			t.Fatal("used expired measurements")
		}
	})
}

func TestLongBatchRechecksAtFirstExpiry(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(8)
		mac := Worker{ID: "host", Model: "m", Slots: 2}
		peer := Worker{ID: "peer", Model: "m", Group: "g", Slots: 2, Continuous: true}
		q.observe(peer, Sample{time.Second, 600 * time.Millisecond, 650 * time.Millisecond})
		expires := time.Now().Add(lifetime)
		time.Sleep(lifetime - 200*time.Second)
		q.observe(mac, Sample{time.Second, 200 * time.Millisecond, 225 * time.Millisecond})
		parallel := mac
		parallel.Parallel = true
		for range 2 {
			q.observe(parallel, Sample{time.Second, 250 * time.Millisecond, 270 * time.Millisecond})
		}
		tasks := slices.Repeat([]Request{{"m", 144, 512}}, 4)
		nodes := []Worker{mac, peer}
		plan := q.PlanBatch(tasks, nodes)
		if !plan.Until.Equal(expires) || !slices.Equal(plan.Workers, []string{"host", "host", "host", "host"}) {
			t.Fatal("lost fresh timings before first placement", plan)
		}
		time.Sleep(200 * time.Second)
		if after := q.PlanBatch(tasks, nodes); !after.Until.IsZero() {
			t.Fatal("bound a placement using an expired measurement", after)
		}
	})
}

func TestMeasuredLocalPairProbesNewPeerOnce(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(4)
		host := Worker{ID: "host", Model: "m", Slots: 2}
		peer := Worker{ID: "peer", Model: "m", Slots: 2, Group: "g", Continuous: true}
		const s = time.Second
		q.observe(host, Sample{s, 12 * s, 20 * s})
		paired := host
		paired.Parallel = true
		for range 2 {
			q.observe(paired, Sample{s, 18 * s, 28 * s})
		}
		nodes := []Worker{host, peer}
		a := start(t, q, nodes, 47*s, Sample{s, 18 * s, 28 * s})
		b := start(t, q, nodes, 47*s, Sample{s, 18 * s, 28 * s})
		c := start(t, q, nodes, 109*s, Sample{s, 48 * s, 60 * s})
		d := start(t, q, nodes, 33*s, Sample{s, 12 * s, 20 * s})
		for i, done := range []<-chan result{a, b, c, d} {
			got := <-done
			if got.err != nil || got.Calibration != (i == 2) || (got.Worker == peer.ID) != (i == 2) ||
				got.Wait != []time.Duration{0, 0, 0, 47 * s}[i] || i == 2 && (got.Slots != 1 || got.Parallel) {
				t.Fatal("expected a single remote observation alongside the local pair", i, got)
			}
		}
	})
}

func TestOnlyReleaseAssignmentsThatChangeWithCapacity(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(8)
		mac := Worker{ID: "host", Model: "m", Slots: 2}
		peer := Worker{ID: "peer", Model: "m", Group: "g", Slots: 2, Continuous: true}
		const ms = time.Millisecond
		q.observe(mac, Sample{ms, 175 * ms, 180 * ms})
		q.observe(peer, Sample{ms, 540 * ms, 560 * ms})
		multi, remote := mac, peer
		multi.Parallel, remote.Parallel = true, true
		for range 2 {
			q.observe(multi, Sample{ms, 235 * ms, 245 * ms})
			q.observe(remote, Sample{ms, 930 * ms, 965 * ms})
		}
		tasks := []Request{{"m", 134, 512}, {"m", 134, 512}, {"m", 142, 512}, {"m", 137, 512}}
		check := func() {
			plan := q.PlanBatch(tasks, []Worker{mac, peer})
			if !slices.Equal(plan.Workers, []string{"host", "host", "host", "host"}) {
				t.Fatal("two fast local slots should finish first", plan)
			}
			one := mac
			one.Slots = 1
			reduced := q.PlanBatch(tasks, []Worker{one, peer})
			if !slices.Equal(reduced.Workers, []string{"peer", "host", "host", "host"}) {
				t.Fatal("only one short job belongs on the peer", reduced)
			}
			for i, w := range reduced.Workers {
				if plan.FitsSingleLocal(i) != (w == "host") || reduced.FitsSingleLocal(i) != (w == "host") {
					t.Fatal("released a viable local preference", i, plan, reduced)
				}
			}
		}
		check()
		// Pricing must still work when live policy suppresses remote overlap.
		q.observe(remote, Sample{ms, 1600 * ms, 1700 * ms})
		check()
	})
}
