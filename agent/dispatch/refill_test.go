package dispatch

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"testing/synctest"
	"time"
)

func refillWorkers(q *Queue) (Worker, Worker) {
	const ms = time.Millisecond
	a := Worker{ID: "fast", Model: "m", Slots: 2, TrackStart: true}
	b := Worker{ID: "slow", Model: "m", TrackStart: true}
	q.observe(a, Sample{ms, 2 * ms, 2 * ms})
	a.Parallel = true
	q.observe(a, Sample{ms, 3 * ms, 4 * ms})
	q.observe(a, Sample{ms, 3 * ms, 4 * ms})
	a.Parallel = false
	q.observe(b, Sample{8 * ms, 8 * ms, 8 * ms})
	return a, b
}

func TestBoundedRefillWave(t *testing.T) {
	for _, size := range []int{2, 3, 4, 7, 8} {
		t.Run(fmt.Sprint(size), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				q := New(16)
				a, b := refillWorkers(q)
				const ms = time.Millisecond
				order := make([]<-chan result, size)
				for i := range order {
					out := make(chan result, 1)
					order[i] = out
					go func() {
						p, err := q.Do(t.Context(), Request{"m", 1, 2}, offer(a, b), func(ctx context.Context, w Worker) (Sample, error) {
							Begin(ctx)
							if w.ID == b.ID {
								time.Sleep(24 * ms)
							} else {
								time.Sleep(7 * ms)
							}
							return Sample{}, nil
						})
						out <- result{Placement: p, err: err}
					}()
					synctest.Wait()
				}
				for i, ch := range order {
					x := <-ch
					if x.err != nil || x.Attempts != 1 {
						t.Fatal(i, x)
					}
					if i == 4 {
						if x.Worker != b.ID || x.Wait != 0 {
							t.Fatal("spare worker started too late", i, x)
						}
					} else if x.Worker != a.ID || x.Wait > 21*ms {
						t.Fatal("unexpected placement", i, x)
					}
				}
			})
		})
	}
}

func TestMeasuredRefillBounds(t *testing.T) {
	const ms = time.Millisecond
	for _, tc := range []struct {
		name string
		wait time.Duration
	}{
		{"early release", 6 * ms},
		{"overrun", 9 * ms},
		{"expired", 3 * ms},
		{"missing parallel decode", 0},
		{"missing idle decode", 0},
		{"insufficient savings", 0},
		{"fixed grant", 0},
		{"lowered capacity", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				q := New(4)
				a, b := refillWorkers(q)
				h := q.history[key{a.ID, a.Model}]
				switch tc.name {
				case "expired":
					h.parallel.decodeAt = time.Now().Add(3*ms - lifetime)
				case "missing parallel decode":
					h.parallel.decodeAt = time.Time{}
				case "missing idle decode":
					k := key{b.ID, b.Model}
					hb := q.history[k]
					hb.decodeAt = time.Time{}
					q.history[k] = hb
				case "insufficient savings":
					q.observe(b, Sample{4 * ms, 4 * ms, 4 * ms}) // 18 ms, only 11% slower.
				case "fixed grant":
					a.Group = "batch"
				}
				q.history[key{a.ID, a.Model}] = h
				d := 12 * ms
				if tc.name == "early release" {
					d = 6 * ms
				}
				first := start(t, q, []Worker{a}, d, Sample{})
				second := start(t, q, []Worker{a}, d, Sample{})
				if tc.name == "lowered capacity" {
					a.Slots = 1
				}
				x := <-start(t, q, []Worker{a, b}, ms, Sample{})
				if x.err != nil || x.Wait != tc.wait || (x.Worker == a.ID) != (tc.name == "early release") {
					t.Fatal("unexpected refill decision", x)
				}
				if x, y := <-first, <-second; x.err != nil || y.err != nil || !x.Parallel || !y.Parallel {
					t.Fatal("expected an active pair", x, y)
				}
			})
		})
	}
}

func TestRefillAfterPeerFinishes(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const ms = time.Millisecond
		q := New(7)
		a, b := refillWorkers(q)
		// Seven requests start together. The slower peer finishes its first
		// task during the second wave. Sending a tail task there now would
		// delay the batch despite the peer being free.
		var jobs []<-chan result
		for i := range 7 {
			d := 7 * ms
			if i == 4 {
				d = 12 * ms
			}
			jobs = append(jobs, start(t, q, []Worker{a, b}, d, Sample{}))
		}
		for i, job := range jobs {
			x := <-job
			if x.err != nil || (x.Worker == b.ID) != (i == 4) || i >= 5 && x.Wait != 14*ms {
				t.Fatal("late reassignment", i, x)
			}
		}
	})
}

func TestRefillJitter(t *testing.T) {
	const ms = time.Millisecond
	for _, tc := range []struct {
		name        string
		pair, delay time.Duration
		wantWait    time.Duration
	}{
		{"five percent late", 6430 * ms, 320 * ms, 6750 * ms},
		{"ten percent late", 6430 * ms, 643 * ms, 7073 * ms},
		{"material overrun", 6430 * ms, 3 * time.Second, 6430*ms + 6430*ms/8},
		{"one second maximum", 9300 * ms, 2 * time.Second, 10300 * ms},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				q := New(4)
				a := Worker{ID: "fast", Model: "m", Slots: 2, TrackStart: true}
				b := Worker{ID: "slow", Model: "m", TrackStart: true}
				q.observe(a, Sample{170 * ms, 4 * time.Second, time.Second})
				q.observe(b, Sample{time.Second, 21 * time.Second, 2 * time.Second})
				pair := a
				pair.Parallel = true
				q.observe(pair, Sample{200 * ms, tc.pair - 1200*ms, time.Second})
				busy := tc.pair + tc.delay
				one := start(t, q, []Worker{a}, busy, Sample{})
				two := start(t, q, []Worker{a}, busy, Sample{})
				three := start(t, q, []Worker{a, b}, time.Second, Sample{})
				var four <-chan result
				if tc.wantWait == busy {
					four = start(t, q, []Worker{a, b}, time.Second, Sample{})
				}
				if x := <-three; x.err != nil || x.Wait != tc.wantWait || (x.Worker == a.ID) != (tc.wantWait == busy) {
					t.Fatal("late handoff", x)
				}
				if four != nil {
					if x := <-four; x.err != nil || x.Wait != busy || x.Worker != a.ID {
						t.Fatal("lost second refill", x)
					}
				}
				<-one
				<-two
			})
		})
	}
}

func TestRefillCancellation(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const ms = time.Millisecond
		q := New(4)
		a, b := refillWorkers(q)
		first := start(t, q, []Worker{a}, 6*ms, Sample{})
		second := start(t, q, []Worker{a}, 6*ms, Sample{})
		ctx, cancel := context.WithTimeout(t.Context(), ms)
		defer cancel()
		p, err := q.Do(ctx, Request{"m", 1, 2}, offer(a, b), ok)
		if !errors.Is(err, context.DeadlineExceeded) || p.Attempts != 0 || p.Wait != ms {
			t.Fatal("canceled refill started a worker", p, err)
		}
		if x := <-start(t, q, []Worker{a, b}, ms, Sample{}); x.err != nil || x.Worker != a.ID || x.Wait != 5*ms {
			t.Fatal("canceled reservation was not released", x)
		}
		<-first
		<-second
	})
}
