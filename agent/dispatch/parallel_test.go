package dispatch

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strconv"
	"testing"
	"testing/synctest"
	"time"
)

type result struct {
	Placement
	worker Worker
	err    error
}

// Start an attempt and let it run until its first blocking point. Tests use
// virtual time so that both placement and actual overlap are deterministic.
func start(t *testing.T, q *Queue, ws []Worker, d time.Duration, sample Sample) <-chan result {
	t.Helper()
	done := make(chan result, 1)
	go func() {
		var worker Worker
		p, err := q.Do(t.Context(), Request{ws[0].Model, 1, 2}, offer(ws...), func(ctx context.Context, w Worker) (Sample, error) {
			worker = w
			Begin(ctx)
			time.Sleep(d)
			return sample, nil
		})
		done <- result{p, worker, err}
	}()
	synctest.Wait()
	return done
}

func TestSamePhysicalNode(t *testing.T) {
	for _, tc := range []struct {
		name                   string
		a, b                   int
		groupA, groupB, modelB string
		parallel               bool
	}{
		{"default first", 0, 2, "", "", "m", false},
		{"default next", 2, 0, "", "", "m", false},
		{"lowered capacity", 2, 1, "", "", "m", false},
		{"negative limit", -1, 2, "", "", "m", false},
		{"different model", 2, 2, "", "", "n", false},
		{"different groups", 2, 2, "one", "two", "m", false},
		{"missing group", 2, 2, "one", "", "m", false},
		{"extra group", 2, 2, "", "two", "m", false},
		{"matching group", 2, 2, "one", "one", "m", true},
		{"local", 9, 3, "", "", "m", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				q := New(3)
				a := Worker{ID: "node", Model: "m", Slots: tc.a, Group: tc.groupA, Parallel: true}
				b := Worker{ID: "node", Model: tc.modelB, Slots: tc.b, Group: tc.groupB, Parallel: true}
				first := start(t, q, []Worker{a}, time.Second, Sample{})
				next := start(t, q, []Worker{b}, time.Millisecond, Sample{})
				x, y := <-first, <-next
				if x.err != nil || y.err != nil || x.worker.Parallel || y.worker.Parallel != tc.parallel ||
					x.Parallel != tc.parallel || y.Parallel != tc.parallel || (y.Wait == 0) != tc.parallel ||
					x.worker.Slots != min(2, max(1, tc.a)) || y.worker.Slots != min(2, max(1, tc.b)) ||
					x.Slots != x.worker.Slots || y.Slots != y.worker.Slots {
					t.Fatal(x, y)
				}
			})
		})
	}
}

func TestPreferDifferentWorkersAndUseMeasurements(t *testing.T) {
	for _, tc := range []struct {
		name               string
		warmSolo, warmPair bool
		id                 string
		wait               time.Duration
		parallel           bool
	}{
		{"cold parallelism across nodes", false, false, "b", 0, false},
		{"measured wait", true, false, "a", 60 * time.Millisecond, false},
		{"measured parallelism within node", true, true, "a", 0, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				q := New(3)
				ms := time.Millisecond
				a := Worker{ID: "a", Model: "m", Slots: 2, Setup: ms}
				b := Worker{ID: "b", Model: "m", Slots: 2, Setup: time.Second}
				if tc.warmSolo {
					q.observe(a, Sample{50 * ms, 25 * ms, 25 * ms})
					q.observe(b, Sample{100 * ms, 200 * ms, 200 * ms})
				}
				if tc.warmPair {
					paired := a
					paired.Parallel = true
					q.observe(paired, Sample{60 * ms, 30 * ms, 30 * ms})
				}
				first := start(t, q, []Worker{a}, 60*ms, Sample{})
				next := start(t, q, []Worker{a, b}, 20*ms, Sample{})
				x, y := <-first, <-next
				if x.err != nil || y.err != nil || y.Worker != tc.id || y.Wait != tc.wait || y.Parallel != tc.parallel || x.Parallel != tc.parallel {
					t.Fatal(x, y)
				}
			})
		})
	}
}

func TestLocalRefillAndFixedPairs(t *testing.T) {
	for _, group := range []string{"", "grant"} {
		t.Run("group="+group, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				q := New(4)
				ms := time.Millisecond
				workers := []Worker{{ID: "a", Model: "m", Slots: 4, Group: group}}
				s := Sample{ms, ms, ms}
				leader := start(t, q, workers, 50*ms, s)
				follower := start(t, q, workers, 20*ms, s)
				third := start(t, q, workers, 15*ms, s)
				x, y, z := <-leader, <-follower, <-third
				if x.err != nil || y.err != nil || z.err != nil || !x.Parallel || !y.Parallel || y.Wait != 0 {
					t.Fatal(x, y, z)
				}
				h := q.history[key{"a", "m"}]
				if group == "" {
					// The leader overlaps for 35 ms of its 50 ms lifetime. Neither
					// of the two shorter runs individually spans half its time.
					if z.Wait != 20*ms || !z.worker.Parallel || !z.Parallel || h.parallel.count != 3 || h.count != 0 {
						t.Fatal("local slot was not refilled or overlap was lost", z, h)
					}
				} else if z.Wait != 50*ms || z.Parallel || z.worker.Parallel || h.parallel.count != 1 || h.count != 1 {
					t.Fatal("shared grant was reused or incidental overlap counted", z, h)
				}
			})
		})
	}
}

func TestOlderIncompatibleWaiterHasPriority(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(3)
		a := Worker{ID: "a", Model: "m", Slots: 2}
		b := a
		b.Group = "different"
		leader := start(t, q, []Worker{a}, time.Second, Sample{})
		older := start(t, q, []Worker{b}, time.Second, Sample{})
		younger := start(t, q, []Worker{a}, time.Second, Sample{})
		x, y, z := <-leader, <-older, <-younger
		if x.err != nil || y.err != nil || z.err != nil || y.Wait != time.Second || z.Wait != 2*time.Second || x.Parallel || y.Parallel || z.Parallel {
			t.Fatal("later compatible job jumped the queue", x, y, z)
		}
	})
}

func TestAdaptiveContention(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(3)
		ms := time.Millisecond
		a := Worker{ID: "a", Model: "m", Slots: 2}
		ws := []Worker{a}
		solo, bad := Sample{10 * ms, 10 * ms, 10 * ms}, Sample{20 * ms, 20 * ms, 20 * ms}
		baseline := <-start(t, q, ws, 30*ms, solo)
		x := start(t, q, ws, 60*ms, bad)
		y := start(t, q, ws, 60*ms, bad)
		first, second := <-x, <-y
		h := q.history[key{"a", "m"}]
		if baseline.err != nil || baseline.Parallel || first.err != nil || second.err != nil || !first.Parallel || !second.Parallel ||
			h.count != 1 || h.parallel.count != 2 || h.Sample != solo || h.parallel.Sample != bad {
			t.Fatal("inconsistent baselines", baseline, first, second, h)
		}
		x = start(t, q, ws, 30*ms, solo)
		y = start(t, q, ws, 30*ms, solo)
		first, second = <-x, <-y
		if first.Slots != 1 || second.worker.Slots != 1 || first.Parallel || second.Parallel || second.Wait != 30*ms || first.Estimate != 30*ms {
			t.Fatal("bad contention did not disable overlap", first, second)
		}
		for _, w := range []Worker{{ID: "b", Model: "m", Slots: 2}, {ID: "a", Model: "n", Slots: 2}} {
			if got := <-start(t, q, []Worker{w}, ms, solo); got.Slots != 2 {
				t.Fatal("contention leaked across nodes or models", got)
			}
		}
		time.Sleep(lifetime - 60*ms)
		if got := <-start(t, q, ws, ms, solo); got.Slots != 2 {
			t.Fatal("stale overlap restricted fresh solo timing", got)
		}
	})
}

func TestIncidentalOverlapAndBoundedHistory(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(3)
		ms := time.Millisecond
		a := Worker{ID: "a", Model: "m", Slots: 2}
		ws := []Worker{a}
		k := key{"a", "m"}
		q.observe(a, Sample{ms, ms, ms})
		prior := q.history[k]
		x := start(t, q, ws, 100*ms, Sample{time.Second, time.Second, time.Second})
		time.Sleep(99 * ms)
		y := start(t, q, ws, 100*ms, Sample{time.Second, time.Second, time.Second})
		first, second := <-x, <-y
		if !first.Parallel || !second.Parallel || q.history[k] != prior {
			t.Fatal("brief overlap distorted history", first, second, q.history[k])
		}
		a.Parallel = true
		for range 300 {
			q.observe(a, Sample{ms, ms, ms})
		}
		if q.history[k].parallel.count != math.MaxUint8 {
			t.Fatal("parallel count overflow")
		}
		time.Sleep(lifetime)
		q.observe(a, Sample{ms, ms, ms})
		if q.history[k].parallel.count != 1 {
			t.Fatal("expired count retained")
		}
	})
}

func TestErrSerialForEitherParticipant(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(3)
		a := Worker{ID: "a", Model: "m", Group: "pair", Slots: 2}
		launch := func(follower bool) (chan struct{}, <-chan result) {
			decline := make(chan struct{})
			done := make(chan result, 1)
			go func() {
				var last Worker
				p, err := q.Do(t.Context(), Request{"m", 1, 1}, offer(a), func(_ context.Context, w Worker) (Sample, error) {
					last = w
					if w.Slots == 2 {
						if w.Parallel != follower {
							t.Error("unexpected admission order", w)
						}
						<-decline
						return Sample{Setup: time.Hour}, fmt.Errorf("two slots declined: %w", ErrSerial)
					}
					time.Sleep(time.Second)
					return Sample{Setup: time.Millisecond}, nil
				})
				done <- result{p, last, err}
			}()
			synctest.Wait()
			return decline, done
		}
		lead, x := launch(false)
		join, y := launch(true)
		close(lead)
		synctest.Wait()
		if len(x) != 0 || len(y) != 0 {
			t.Fatal("first retry did not wait for cleanup")
		}
		close(join)
		first, second := <-x, <-y
		for i, got := range []result{first, second} {
			if got.err != nil || got.Attempts != 2 || got.worker.Slots != 1 || got.Slots != 1 || got.Parallel || got.worker.Parallel || got.Wait != time.Duration(i)*time.Second {
				t.Fatal("both tasks must retry serially in order", first, second)
			}
		}
		h := q.history[key{"a", "m"}]
		if h.parallel.count != 0 || h.count != 2 || h.Setup != time.Millisecond {
			t.Fatal("learned rejected admission", h)
		}
	})
}

func TestErrSerialFallbackAndBound(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(3)
		a := Worker{ID: "a", Model: "m", Group: "grant", Slots: 2}
		b := Worker{ID: "b", Model: "m", Slots: 2}
		r := Request{"m", 1, 2}
		leader := start(t, q, []Worker{a}, time.Second, Sample{})
		attempts := 0
		p, err := q.Do(t.Context(), r, func() []Worker {
			if attempts == 0 {
				return []Worker{a}
			}
			return []Worker{a, b}
		}, func(_ context.Context, w Worker) (Sample, error) {
			attempts++
			if w.ID == a.ID {
				if !w.Parallel || w.Slots != 2 {
					t.Error(w)
				}
				return Sample{}, ErrSerial
			}
			return Sample{}, nil
		})
		if err != nil || p.Worker != "b" || p.Attempts != 2 || p.Wait != 0 || p.Slots != 2 || p.Parallel {
			t.Fatal("new idle alternative should start immediately", p, err)
		}
		if first := <-leader; first.err != nil || first.Parallel {
			t.Fatal("rejected admission penalized leader", first)
		}
		calls := 0
		p, err = q.Do(t.Context(), r, offer(a, a), func(_ context.Context, w Worker) (Sample, error) {
			calls++
			if calls == 1 {
				return Sample{}, ErrSerial
			}
			return Sample{}, Retry(ErrUnavailable)
		})
		if calls != 2 || !errors.Is(err, ErrUnavailable) || p.Slots != 1 {
			t.Fatal("ordinary retry reused physical node", p, err)
		}
		reject := func(context.Context, Worker) (Sample, error) { return Sample{}, ErrSerial }
		p, err = q.Do(t.Context(), r, offer(a), reject)
		if p.Attempts != 2 || p.Slots != 1 || !errors.Is(err, ErrSerial) {
			t.Fatal("second refusal must be terminal", p, err)
		}
		n := 0
		p, err = q.Do(t.Context(), r, func() []Worker {
			n++
			return []Worker{{ID: strconv.Itoa(n), Model: "m", Slots: 2}}
		}, reject)
		if p.Attempts != 9 || !errors.Is(err, ErrSerial) {
			t.Fatal("unbounded serial fallback", p, err)
		}
	})
}

func TestCancellationKeepsBothSlotsUntilCleanup(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(3)
		a := Worker{ID: "a", Model: "m", Slots: 2}
		leader := start(t, q, []Worker{a}, time.Second, Sample{})
		ctx, cancel := context.WithCancel(t.Context())
		done := make(chan error, 1)
		release := make(chan struct{})
		go func() {
			_, err := q.Do(ctx, Request{"m", 1, 2}, offer(a), func(ctx context.Context, w Worker) (Sample, error) {
				if !w.Parallel {
					t.Error("expected second slot")
				}
				<-ctx.Done()
				<-release
				return Sample{Setup: time.Hour}, ErrSerial
			})
			done <- err
		}()
		synctest.Wait()
		cancel()
		next := start(t, q, []Worker{a}, time.Millisecond, Sample{})
		time.Sleep(100 * time.Millisecond)
		close(release)
		if err := <-done; !errors.Is(err, context.Canceled) {
			t.Fatal(err)
		}
		got, first := <-next, <-leader
		if got.err != nil || first.err != nil || got.Wait != 100*time.Millisecond || !got.Parallel || len(q.history) != 0 || len(q.jobs) != 0 {
			t.Fatal("capacity or measurement leaked after cancellation", got, first)
		}
	})
}

func TestErrSerialPersistsAcrossOtherRetries(t *testing.T) {
	q := New(2)
	a := Worker{ID: "a", Model: "m", Slots: 2}
	b := Worker{ID: "b", Model: "m", Slots: 2}
	turn := 0
	p, err := q.Do(t.Context(), Request{"m", 1, 1}, func() []Worker {
		switch turn {
		case 0:
			return []Worker{a}
		case 1:
			return []Worker{b}
		default:
			return []Worker{b, a}
		}
	}, func(_ context.Context, w Worker) (Sample, error) {
		turn++
		switch turn {
		case 1:
			return Sample{}, ErrSerial
		case 2:
			return Sample{}, Retry(ErrUnavailable)
		}
		return Sample{}, nil
	})
	if err != nil || p.Worker != "a" || p.Attempts != 3 || p.Slots != 1 || p.Parallel {
		t.Fatal("lost serial limit after retrying a different node", p, err)
	}
}

func TestDuplicateCapabilitiesCannotExpandPhysicalSlots(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(2)
		a := Worker{ID: "a", Model: "m", Slots: 2}
		a1 := a
		a1.Slots = 1
		first := start(t, q, []Worker{a}, time.Second, Sample{})
		next := start(t, q, []Worker{a, a1}, time.Millisecond, Sample{})
		x, y := <-first, <-next
		if x.err != nil || y.err != nil || x.Parallel || y.Parallel || y.Slots != 1 || y.Wait != time.Second {
			t.Fatal("duplicate worker bypassed the lower limit", x, y)
		}
	})
}

func TestColdPairsCalibrateOnce(t *testing.T) {
	for _, tc := range []struct {
		name  string
		solo  time.Duration
		slots int
	}{
		{"useful", 20 * time.Millisecond, 2},
		{"contended", 10 * time.Millisecond, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				q := New(3)
				ms := time.Millisecond
				a := Worker{ID: "a", Model: "m", Slots: 2}
				ws := []Worker{a}
				pair := Sample{20 * ms, 20 * ms, 20 * ms}
				solo := Sample{tc.solo, tc.solo, tc.solo}
				x := start(t, q, ws, 60*ms, pair)
				y := start(t, q, ws, 60*ms, pair)
				first, second := <-x, <-y
				if !first.Parallel || !second.Parallel || first.Calibration || second.Calibration {
					t.Fatal("cold pair did not run immediately", first, second)
				}
				spare := Worker{ID: "b", Model: "m", Slots: 2, Setup: time.Second}
				if got := <-start(t, q, []Worker{a, spare}, ms, solo); got.Worker != "b" || got.Calibration {
					t.Fatal("calibration took priority over spare capacity", got)
				}
				// The requested work doubles as the probe. No extra inference
				// or parallel reservation is needed to get the comparison.
				x = start(t, q, ws, 3*tc.solo, solo)
				y = start(t, q, ws, 3*tc.solo, solo)
				first, second = <-x, <-y
				if first.err != nil || second.err != nil || !first.Calibration || first.worker.Slots != 1 || first.Attempts != 1 ||
					second.Wait != 3*tc.solo || second.Calibration || second.Slots != tc.slots || first.Parallel || second.Parallel {
					t.Fatal("expected one solo comparison followed by the learned limit", first, second)
				}
			})
		})
	}
}

func TestCalibrationCooldownWithIncompleteSolo(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(2)
		a := Worker{ID: "a", Model: "m", Slots: 2}
		parallel := a
		parallel.Parallel = true
		s := Sample{time.Millisecond, time.Millisecond, time.Millisecond}
		q.observe(parallel, s)
		q.observe(parallel, s)
		check := func(want bool) {
			t.Helper()
			p, err := q.Do(t.Context(), Request{"m", 1, 2}, offer(a), func(context.Context, Worker) (Sample, error) {
				// No decode sample for a reply that stopped after one token.
				return Sample{Setup: s.Setup, Prefill: s.Prefill}, nil
			})
			if err != nil || p.Calibration != want || (p.Slots == 1) != want {
				t.Fatal(p, err)
			}
		}
		check(true)
		check(false)
		time.Sleep(lifetime - time.Second)
		q.observe(parallel, s)
		check(false)
		time.Sleep(time.Second)
		check(true)
	})
}

func TestAdmissionDeclinedAfterLeaderReturned(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(2)
		ms := time.Millisecond
		a := Worker{ID: "a", Model: "m", Group: "pair", Slots: 2, TrackStart: true}
		s := Sample{ms, ms, ms}
		leader := start(t, q, []Worker{a}, 10*ms, s)
		next, err := q.Do(t.Context(), Request{"m", 1, 2}, offer(a), func(ctx context.Context, w Worker) (Sample, error) {
			if w.Parallel {
				time.Sleep(20 * ms)
				return Sample{Setup: time.Hour}, ErrSerial
			}
			if w.Slots != 1 {
				t.Error("missing downgrade", w)
			}
			Begin(ctx)
			time.Sleep(10 * ms)
			return s, nil
		})
		first := <-leader
		h := q.history[key{"a", "m"}]
		if first.err != nil || err != nil || first.Parallel || next.Parallel || next.Attempts != 2 ||
			next.Run != 30*ms || h.count != 2 || h.parallel.count != 0 || h.Sample != s {
			t.Fatal("late rejection incorrectly counted as overlap", first, next, err, h)
		}
	})
}

func TestPairedAdmissionExcludesSetupTime(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(2)
		ms := time.Millisecond
		a := Worker{ID: "a", Model: "m", Group: "pair", Slots: 2, TrackStart: true}
		join := make(chan context.Context)
		done := make(chan struct{})
		results := make(chan result, 2)
		run := func(ctx context.Context, w Worker) (Sample, error) {
			if w.Parallel {
				join <- ctx
				<-done
			} else {
				other := <-join
				time.Sleep(100 * ms)
				Begin(ctx)
				Begin(other)
				time.Sleep(8 * ms)
				Begin(ctx) // A duplicate signal cannot shorten observed overlap.
				time.Sleep(2 * ms)
				close(done)
			}
			return Sample{100 * ms, 5 * ms, 5 * ms}, nil
		}
		for range 2 {
			go func() {
				p, err := q.Do(t.Context(), Request{"m", 1, 2}, offer(a), run)
				results <- result{Placement: p, err: err}
			}()
			synctest.Wait()
		}
		for range 2 {
			got := <-results
			if got.err != nil || !got.Parallel || got.Run != 110*ms {
				t.Fatal(got)
			}
		}
		if h := q.history[key{"a", "m"}]; h.parallel.count != 2 || h.count != 0 {
			t.Fatal("setup time diluted actual overlap", h)
		}
	})
}

func TestBeginPreventsReplay(t *testing.T) {
	q := New(2)
	a := Worker{ID: "a", Model: "m", Slots: 2, TrackStart: true}
	b := Worker{ID: "b", Model: "m", Slots: 2, TrackStart: true}
	for _, failure := range []error{ErrSerial, Retry(ErrUnavailable)} {
		p, err := q.Do(t.Context(), Request{"m", 1, 2}, offer(a, b), func(ctx context.Context, w Worker) (Sample, error) {
			Begin(ctx)
			return Sample{}, failure
		})
		if !errors.Is(err, failure) || p.Attempts != 1 || len(q.history) != 0 {
			t.Fatal("work was retried after submission", p, err)
		}
	}
}

func TestBeginScopedToAttempt(t *testing.T) {
	q := New(2)
	a := Worker{ID: "a", Model: "m", Slots: 2, TrackStart: true}
	b := Worker{ID: "b", Model: "m", TrackStart: true}
	var old context.Context
	p, err := q.Do(t.Context(), Request{"m", 1, 2}, offer(a, b), func(ctx context.Context, w Worker) (Sample, error) {
		if w.ID == a.ID && w.Slots == 2 {
			old = ctx
			return Sample{}, ErrSerial
		}
		if w.ID == a.ID {
			Begin(old)
			return Sample{}, Retry(ErrUnavailable)
		}
		// A callback that omits its marker cannot train either profile.
		return Sample{Setup: time.Second}, nil
	})
	if err != nil || p.Attempts != 3 || p.Worker != b.ID || len(q.history) != 0 {
		t.Fatal("marker leaked across attempts", p, err)
	}
}

func TestColdGrantUsesOverflow(t *testing.T) {
	for _, state := range []string{"cold", "known pair", "pair only", "partial grant", "expired grant"} {
		t.Run(state, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				q := New(3)
				grant := Worker{ID: "one", Model: "m", Group: "batch", Slots: 1}
				free := Worker{ID: "two", Model: "m", Slots: 2}
				// The unknown worker's neutral prior beats these real samples.
				s := Sample{time.Millisecond, time.Second, time.Second}
				switch state {
				case "partial grant":
					q.observe(grant, Sample{Setup: time.Millisecond, Prefill: time.Millisecond})
				case "expired grant":
					q.observe(grant, Sample{time.Millisecond, time.Millisecond, time.Millisecond})
					time.Sleep(lifetime)
				}
				if state != "cold" {
					if state != "pair only" {
						q.observe(free, s)
					}
					pair := free
					pair.Parallel = true
					q.observe(pair, s)
					q.observe(pair, s)
				}
				workers := []Worker{grant, free}
				first := start(t, q, workers, time.Second, s)
				second := start(t, q, workers, time.Second, s)
				third := start(t, q, workers, time.Second, Sample{time.Millisecond, time.Millisecond, time.Millisecond})
				for i, done := range []<-chan result{first, second, third} {
					x := <-done
					if x.err != nil || x.Attempts != 1 || x.Wait != 0 || (x.Worker == free.ID) != (i < 2) ||
						x.Parallel != (i < 2) || x.worker.Parallel != (i == 1) {
						t.Fatal("unexpected placement", i, x)
					}
				}
				if x := <-start(t, q, workers, time.Millisecond, s); x.err != nil || x.Worker != grant.ID {
					t.Fatal("real grant timing must override the cold preference", x)
				}
			})
		})
	}
}

func TestColdGrantKeepsAdmissionChecks(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(3)
		grant := Worker{ID: "one", Model: "m", Group: "batch", Slots: 1}
		free := Worker{ID: "two", Model: "m", Slots: 2}
		leader := start(t, q, []Worker{free}, time.Second, Sample{})
		p, err := q.Do(t.Context(), Request{"m", 1, 2}, offer(free, grant), func(ctx context.Context, w Worker) (Sample, error) {
			if w.ID == free.ID {
				if !w.Parallel {
					t.Fatal("expected second slot")
				}
				return Sample{}, ErrSerial
			}
			return Sample{}, nil
		})
		if err != nil || p.Worker != grant.ID || p.Attempts != 2 || p.Wait != 0 {
			t.Fatal("failed admission should use the spare grant", p, err)
		}
		free.Slots = 1
		x := <-start(t, q, []Worker{free, grant}, time.Millisecond, Sample{})
		if x.err != nil || x.Worker != grant.ID || x.Wait != 0 {
			t.Fatal("reduced capacity must not delay the spare grant", x)
		}
		<-leader
	})
}
