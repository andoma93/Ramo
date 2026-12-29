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

func offer(ws ...Worker) func() []Worker         { return func() []Worker { return ws } }
func ok(context.Context, Worker) (Sample, error) { return Sample{}, nil }

func TestParallelAndFIFO(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(4)
		local := Worker{ID: "first", Model: "m", Prefill: time.Millisecond}
		peer := Worker{ID: "second", Model: "m", Prefill: time.Second}
		other := Worker{ID: "first", Model: "n"}
		started := make(chan string, 4)
		done := make(chan error, 4)
		launch := func(name string, ws ...Worker) chan struct{} {
			release := make(chan struct{})
			go func() {
				_, err := q.Do(t.Context(), Request{ws[0].Model, 1, 1}, offer(ws...), func(_ context.Context, w Worker) (Sample, error) {
					started <- name + "/" + w.ID
					<-release
					return Sample{}, nil
				})
				done <- err
			}()
			synctest.Wait()
			return release
		}
		check := func(expected string) {
			t.Helper()
			synctest.Wait()
			select {
			case got := <-started:
				if got != expected {
					t.Fatalf("started %q, want %q", got, expected)
				}
			default:
				if expected != "" {
					t.Fatal("missing", expected)
				}
			}
		}
		a := launch("a", local, peer)
		check("a/first")
		// A second model on the same machine shares its one slot.
		b := launch("b", other)
		check("")
		// A blocked waiter for 'first' leaves 'second' free for unrelated work.
		c := launch("c", local, peer)
		check("c/second")
		d := launch("d", local)
		check("")
		if _, err := q.Do(t.Context(), Request{"m", 1, 1}, offer(peer), ok); !errors.Is(err, ErrFull) {
			t.Fatal("running and waiting jobs must both count toward the bound", err)
		}
		close(c)
		check("")
		close(a)
		check("b/first")
		close(b)
		check("d/first")
		close(d)
		for range 4 {
			if err := <-done; err != nil {
				t.Fatal(err)
			}
		}
		if len(q.jobs) != 0 {
			t.Fatal("queue retained completed jobs")
		}
	})
}

func TestCancellationAndRelease(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(2)
		jobs := offer(Worker{ID: "a", Model: "m"})
		r := Request{"m", 1, 1}
		running, cancel := context.WithCancel(t.Context())
		cleaned := make(chan struct{})
		done := make(chan error, 2)
		go func() {
			_, err := q.Do(running, r, jobs, func(ctx context.Context, _ Worker) (Sample, error) {
				<-ctx.Done()
				<-cleaned
				return Sample{}, Retry(ctx.Err())
			})
			done <- err
		}()
		synctest.Wait()
		expired, stop := context.WithTimeout(t.Context(), time.Second)
		defer stop()
		p, err := q.Do(expired, r, jobs, ok)
		if !errors.Is(err, context.DeadlineExceeded) || p.Attempts != 0 || p.Wait != time.Second {
			t.Fatalf("waiting cancellation: %+v %v", p, err)
		}
		cancel()
		go func() { _, err := q.Do(t.Context(), r, jobs, ok); done <- err }()
		synctest.Wait()
		if len(done) != 0 {
			t.Fatal("released worker before cancellation cleanup completed")
		}
		close(cleaned)
		a, b := <-done, <-done
		if a == nil {
			a, b = b, a
		}
		if !errors.Is(a, context.Canceled) || b != nil {
			t.Fatal(a, b)
		}
		if _, err := q.Do(running, r, jobs, ok); !errors.Is(err, context.Canceled) {
			t.Fatal(err)
		}
	})
}

func TestLiveRefresh(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(2)
		r := Request{"m", 1, 1}
		a := Worker{ID: "a", Model: "m"}
		done := make(chan error)
		release := make(chan struct{})
		go func() {
			_, err := q.Do(t.Context(), r, offer(a), func(context.Context, Worker) (Sample, error) {
				<-release
				return Sample{}, nil
			})
			done <- err
		}()
		synctest.Wait()
		start := time.Now()
		p, err := q.Do(t.Context(), r, func() []Worker {
			if time.Since(start) < time.Second {
				return []Worker{a}
			}
			return []Worker{{ID: "b", Model: "m"}}
		}, ok)
		if err != nil || p.Worker != "b" || p.Wait != time.Second {
			t.Fatal(p, err)
		}
		start = time.Now()
		p, err = q.Do(t.Context(), r, func() []Worker {
			if time.Since(start) < time.Second {
				return []Worker{a}
			}
			return nil
		}, ok)
		if !errors.Is(err, ErrUnavailable) || p.Attempts != 0 {
			t.Fatal(p, err)
		}
		close(release)
		if err := <-done; err != nil {
			t.Fatal(err)
		}
	})
}

func TestRetryBeforeOutputOnly(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(1)
		r := Request{"m", 2, 4}
		a := Worker{ID: "a", Model: "m"}
		b := Worker{ID: "b", Model: "m"}
		c := Worker{ID: "c", Model: "m"}
		lost := errors.New("connection failed before any output")
		calls := 0
		p, err := q.Do(t.Context(), r, func() []Worker {
			if calls == 0 {
				return []Worker{a, b}
			}
			return []Worker{a, a, c}
		}, func(_ context.Context, w Worker) (Sample, error) {
			calls++
			time.Sleep(time.Second)
			if w.ID == "a" {
				return Sample{Setup: time.Hour}, fmt.Errorf("setup: %w", Retry(lost))
			}
			return Sample{}, nil
		})
		if err != nil || p.Worker != "c" || p.Model != "m" || p.Run != 2*time.Second || p.Attempts != 2 || calls != 2 {
			t.Fatalf("fallback: %+v, %v", p, err)
		}
		if _, ok := q.history[key{"a", "m"}]; ok {
			t.Fatal("learned failed attempt")
		}
		final := errors.New("already emitted output")
		p, err = q.Do(t.Context(), r, offer(a, b), func(context.Context, Worker) (Sample, error) { return Sample{}, final })
		if err != final || p.Attempts != 1 {
			t.Fatal("unexpected replay", p, err)
		}
		p, err = q.Do(t.Context(), r, offer(a, a), func(context.Context, Worker) (Sample, error) { return Sample{}, Retry(lost) })
		if !errors.Is(err, lost) || p.Attempts != 1 {
			t.Fatal("same node retried", p, err)
		}
		candidates := 0
		p, err = q.Do(t.Context(), r, func() []Worker {
			candidates++
			return []Worker{{ID: strconv.Itoa(candidates), Model: "m"}}
		}, func(context.Context, Worker) (Sample, error) { return Sample{}, Retry(lost) })
		if !errors.Is(err, lost) || p.Attempts != 9 {
			t.Fatal("unbounded retry", p, err)
		}
	})
}

func TestLearnByWorkerAndModel(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(1)
		a := Worker{ID: "a", Model: "m", Prefill: time.Millisecond, Decode: time.Millisecond}
		b := Worker{ID: "b", Model: "m", Prefill: 10 * time.Millisecond, Decode: 10 * time.Millisecond}
		choose := func(input, output int, ws ...Worker) Placement {
			t.Helper()
			p, err := q.Do(t.Context(), Request{ws[0].Model, input, output}, offer(ws...), ok)
			if err != nil {
				t.Fatal(err)
			}
			return p
		}
		for _, s := range []Sample{
			{Setup: time.Millisecond, Prefill: time.Millisecond, Decode: 10 * time.Millisecond},
			{Setup: 3 * time.Millisecond, Prefill: 3 * time.Millisecond, Decode: 30 * time.Millisecond},
		} {
			if _, err := q.Do(t.Context(), Request{"m", 4, 4}, offer(a), func(context.Context, Worker) (Sample, error) { return s, nil }); err != nil {
				t.Fatal(err)
			}
		}
		p := choose(10, 2, a, b)
		if p.Worker != "a" || p.Estimate != 42*time.Millisecond {
			t.Fatal(p)
		}
		if p = choose(1, 10, a, b); p.Worker != "b" || p.Estimate != 100*time.Millisecond {
			t.Fatal(p)
		}
		other := a
		other.Model = "different"
		if p = choose(1, 10, other); p.Estimate != 10*time.Millisecond {
			t.Fatal(p)
		}
		time.Sleep(lifetime + time.Second)
		if p = choose(1, 10, a, b); p.Worker != "a" || p.Estimate != 10*time.Millisecond {
			t.Fatal("stale measurements", p)
		}
		a.Prefill = time.Duration(math.MaxInt64)
		if p = choose(10, 4, a, b); p.Worker != "b" {
			t.Fatal("duration overflow", p)
		}
	})
}

func TestInvalidRequestsAndSnapshot(t *testing.T) {
	q := New(1)
	for _, r := range []Request{{"", 1, 1}, {"m", 0, 1}, {"m", 1, -1}} {
		if _, err := q.Do(t.Context(), r, offer(), ok); !errors.Is(err, ErrInvalid) {
			t.Fatal(err)
		}
	}
	r := Request{"m", 1, 1}
	if _, err := q.Do(t.Context(), r, offer(Worker{ID: "a", Model: "x"}, Worker{Model: "m"}), ok); !errors.Is(err, ErrUnavailable) {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	p, err := q.Do(ctx, r, func() []Worker { cancel(); return []Worker{{ID: "w", Model: "m"}} }, ok)
	if !errors.Is(err, context.Canceled) || p.Attempts != 0 || len(q.jobs) > 0 {
		t.Fatal(p, err)
	}
}

func TestHistoryBoundAndMissingSamples(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(1)
		for i := range 65 {
			q.observe(Worker{ID: strconv.Itoa(i), Model: "m"}, Sample{Prefill: time.Second})
			time.Sleep(time.Second)
		}
		if len(q.history) != 64 || !q.history[key{"0", "m"}].at.IsZero() {
			t.Fatal("older observation was retained")
		}
		k := key{"1", "m"}
		prior := q.history[k]
		q.observe(Worker{ID: "1", Model: "m"}, Sample{})
		if q.history[k] != prior || prior.Prefill != time.Second {
			t.Fatal("empty sample changed a measurement")
		}
	})
}

func TestAbortReleasesCapacity(t *testing.T) {
	q := New(1)
	jobs := offer(Worker{ID: "a", Model: "m"})
	r := Request{"m", 1, 1}
	defer func() {
		if recover() == nil {
			t.Fatal("missing callback panic")
		}
		if _, err := q.Do(t.Context(), r, jobs, ok); err != nil {
			t.Fatal("capacity lost on panic", err)
		}
	}()
	_, _ = q.Do(t.Context(), r, jobs, func(context.Context, Worker) (Sample, error) {
		panic("abort")
	})
}

// Hold one node for a known amount of virtual time, independent of its
// estimated finish. No new observation is recorded on release.
func occupy(t *testing.T, q *Queue, r Request, w Worker, duration time.Duration) func() {
	t.Helper()
	done := make(chan struct{})
	go func() {
		defer close(done)
		_, err := q.Do(t.Context(), r, offer(w), func(context.Context, Worker) (Sample, error) {
			time.Sleep(duration)
			return Sample{}, nil
		})
		if err != nil {
			t.Errorf("occupying %s: %v", w.ID, err)
		}
	}()
	synctest.Wait()
	return func() { <-done }
}

func TestWaitForMeasuredFinish(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(3)
		ms := time.Millisecond
		fast, slow := Worker{ID: "fast", Model: "m"}, Worker{ID: "slow", Model: "m"}
		q.observe(fast, Sample{10 * ms, 20 * ms, 30 * ms})
		q.observe(slow, Sample{60 * ms, 40 * ms, 60 * ms})
		// 50 ms remain of the original 200 ms estimate. The next request
		// should take 50+80 ms here, versus 200 ms if started elsewhere.
		defer occupy(t, q, Request{"m", 5, 4}, fast, 190*ms)()
		time.Sleep(150 * ms)
		r := Request{"m", 2, 2}
		waiter := make(chan Placement, 1)
		go func() {
			p, err := q.Do(t.Context(), r, offer(slow, fast), ok)
			if err != nil {
				t.Error(err)
			}
			waiter <- p
		}()
		synctest.Wait()
		// Only the first waiter can count on the fast worker's next slot.
		// Its decision leaves the other node available immediately.
		p, err := q.Do(t.Context(), r, offer(fast, slow), ok)
		if err != nil || p.Worker != slow.ID || p.Wait != 0 || p.Estimate != 200*ms {
			t.Fatal("idle worker blocked behind an older reservation", p, err)
		}
		p = <-waiter
		if p.Worker != fast.ID || p.Wait != 40*ms || p.Estimate != 80*ms || p.Attempts != 1 {
			t.Fatal("expected early release to wake the first waiter", p)
		}
	})
}

func TestNoSpeculativeWait(t *testing.T) {
	ms := time.Millisecond
	short, long := Request{"m", 1, 1}, Request{"m", 1, 2}
	quick := Sample{10 * ms, 10 * ms, 10 * ms}
	slow := Sample{time.Second, time.Second, time.Second}
	for _, tc := range []struct {
		name          string
		running, next Request
		active, idle  Sample
	}{
		{"only ten percent faster", long, long, quick, Sample{20 * ms, 20 * ms, 26 * ms}},
		{"only hints", long, long, Sample{}, Sample{}},
		{"missing idle setup", short, short, quick, Sample{Prefill: time.Second}},
		{"missing active prefill", short, short, Sample{Setup: ms}, slow},
		{"missing running decode", long, short, Sample{Setup: ms, Prefill: ms}, slow},
		{"missing next decode", short, long, Sample{Setup: ms, Prefill: ms}, slow},
		{"missing idle decode", short, long, quick, Sample{Setup: time.Second, Prefill: time.Second}},
		{"different model in progress", Request{"n", 1, 1}, short, quick, slow},
		{"duration overflow", short, short, Sample{Setup: math.MaxInt64 / 2, Prefill: ms}, Sample{Setup: math.MaxInt64, Prefill: ms}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				q := New(2)
				a := Worker{ID: "a", Model: "m", Setup: ms, Prefill: ms, Decode: ms}
				b := Worker{ID: "b", Model: "m", Setup: time.Second, Prefill: time.Second, Decode: time.Second}
				busy := a
				busy.Model = tc.running.Model
				q.observe(a, tc.active)
				q.observe(b, tc.idle)
				if busy.Model != a.Model {
					q.observe(busy, quick)
				}
				defer occupy(t, q, tc.running, busy, 10*ms)()
				p, err := q.Do(t.Context(), tc.next, offer(a, b), ok)
				if err != nil || p.Worker != b.ID || p.Wait != 0 {
					t.Fatal("should have used the idle worker immediately", p, err)
				}
			})
		})
	}
}

func TestWaitBoundedByEstimateAndFreshness(t *testing.T) {
	for _, expire := range []bool{false, true} {
		t.Run(fmt.Sprintf("expire=%t", expire), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				q := New(3)
				ms := time.Millisecond
				a, b := Worker{ID: "a", Model: "m"}, Worker{ID: "b", Model: "m"}
				q.observe(a, Sample{10 * ms, 10 * ms, 20 * ms})
				expected := 40 * ms
				if expire {
					expected = 15 * ms
					time.Sleep(lifetime - expected)
					// Refreshing just two phases cannot extend decode's lifetime.
					q.observe(a, Sample{Setup: 10 * ms, Prefill: 10 * ms})
				}
				q.observe(b, Sample{time.Second, time.Second, time.Second})
				// A third worker would also be worth waiting for in isolation.
				// Do not start a second wait after the first prediction fails.
				c := Worker{ID: "c", Model: "m"}
				q.observe(c, Sample{Setup: 50 * ms, Prefill: 50 * ms})
				defer occupy(t, q, Request{"m", 1, 1}, c, 95*ms)()
				defer occupy(t, q, Request{"m", 1, 2}, a, 300*ms)()
				p, err := q.Do(t.Context(), Request{"m", 1, 1}, offer(c, b, a), ok)
				if err != nil || p.Worker != b.ID || p.Wait != expected {
					t.Fatal("waited past a useful estimate", p, err)
				}
			})
		})
	}
}

func TestMeasuredWaitRefreshAndCancellation(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(2)
		a, b := Worker{ID: "a", Model: "m"}, Worker{ID: "b", Model: "m"}
		// Decode is unobserved, but neither request needs it.
		q.observe(a, Sample{Setup: time.Second, Prefill: time.Second})
		q.observe(b, Sample{Setup: 10 * time.Second, Prefill: time.Second})
		r := Request{"m", 1, 1}
		defer occupy(t, q, r, a, 2*time.Second)()
		ctx, cancel := context.WithTimeout(t.Context(), 100*time.Millisecond)
		defer cancel()
		p, err := q.Do(ctx, r, offer(a, b), ok)
		if !errors.Is(err, context.DeadlineExceeded) || p.Attempts != 0 || p.Wait != 100*time.Millisecond {
			t.Fatal("reservation did not respect caller cancellation", p, err)
		}
		start := time.Now()
		p, err = q.Do(t.Context(), r, func() []Worker {
			if time.Since(start) >= time.Second {
				return []Worker{b}
			}
			return []Worker{a, b}
		}, ok)
		if err != nil || p.Worker != b.ID || p.Wait != time.Second {
			t.Fatal("reservation ignored updated capabilities", p, err)
		}
	})
}
