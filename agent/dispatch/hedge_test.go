package dispatch

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"
)

func TestHedgeAdmissionAndAccounting(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const ms = time.Millisecond
		local := Worker{ID: "host", Model: "m"}
		peer := Worker{ID: "peer", Model: "m", Group: "g", Continuous: true, Slots: 2, TrackStart: true}
		r := Request{"m", 16, 128}
		q := New(4)
		_, err := q.Do(t.Context(), r, offer(peer), func(ctx context.Context, _ Worker) (Sample, error) {
			try := func(ctx context.Context, n int, elapsed time.Duration) *Hedge {
				return q.TryHedge(ctx, "peer", "host", r, n, elapsed)
			}
			sample := Sample{ms, ms, ms}
			q.observe(local, sample)
			if try(ctx, 8, 7*10*ms) != nil {
				t.Fatal("started before remote submission")
			}
			Begin(ctx)
			time.Sleep(lifetime)
			if try(ctx, 8, 7*10*ms) != nil {
				t.Fatal("used expired throughput")
			}
			pair := local
			pair.Parallel = true
			q.observe(pair, sample)
			if try(ctx, 8, 7*10*ms) != nil {
				t.Fatal("one partial pair trusted")
			}
			q.observe(pair, sample)
			if try(ctx, 7, 70*ms) != nil || try(ctx, 8, 7*ms) != nil || try(ctx, 127, 1260*ms) != nil {
				t.Fatal("ignored prefix, estimated gain or remaining remote tokens")
			}
			short, stop := context.WithTimeout(ctx, 100*ms)
			if try(short, 8, 70*ms) != nil {
				t.Fatal("cannot finish before deadline")
			}
			stop()
			if try(short, 8, 70*ms) != nil {
				t.Fatal("accepted cancelled work")
			}
			first := try(ctx, 8, 70*ms)
			if first == nil || try(ctx, 8, 70*ms) != nil {
				t.Fatal("need one bounded copy")
			}
			first.Release()
			q.observe(local, sample)
			h := try(ctx, 8, 70*ms)
			if h == nil {
				t.Fatal("failed to use a measured solo profile")
			}
			first.Release()
			if try(ctx, 8, 70*ms) != nil {
				t.Fatal("stale handle released a current copy")
			}
			h.Release()
			// A full cap can be implausible for a worker's recent requests.
			for range 4 {
				q.RecordReply(Placement{Worker: "host", Model: "m"}, 128, 9)
			}
			if try(ctx, 8, 70*ms) != nil {
				t.Fatal("ignored observed early endings")
			}
			return Sample{}, nil
		})
		if err != nil || q.hedge != nil || len(q.jobs) != 0 {
			t.Fatal("leaked hedge or placement", err)
		}
		if _, ok := q.history[key{"peer", "m"}]; ok {
			t.Fatal("attributed a recovered result to the peer")
		}
	})
}

func TestHedgePreemptedByDemand(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const ms = time.Millisecond
		q := New(2)
		host := Worker{ID: "host", Model: "m", Slots: 2}
		peer := Worker{ID: "peer", Model: "m", Group: "g", Continuous: true, Slots: 2, TrackStart: true}
		r := Request{"m", 8, 128}
		q.observe(host, Sample{ms, ms, ms})
		holder := make(chan *Hedge, 1)
		stop := make(chan struct{})
		done := make(chan error, 2)
		go func() {
			_, err := q.Do(t.Context(), r, offer(peer), func(ctx context.Context, _ Worker) (Sample, error) {
				Begin(ctx)
				holder <- q.TryHedge(ctx, "peer", "host", r, 8, 70*ms)
				<-stop
				return Sample{}, nil
			})
			done <- err
		}()
		h := <-holder
		if h == nil {
			t.Fatal("no hedge")
		}
		admitted := make(chan struct{}, 1)
		go func() {
			_, err := q.Do(t.Context(), r, offer(host), func(context.Context, Worker) (Sample, error) {
				admitted <- struct{}{}
				return Sample{}, nil
			})
			done <- err
		}()
		synctest.Wait()
		if h.Ctx.Err() == nil || len(admitted) != 0 || len(done) != 0 {
			t.Fatal("incoming work should preempt the hedge then wait for its cleanup")
		}
		h.Release()
		<-admitted
		close(stop)
		for range 2 {
			if err := <-done; err != nil {
				t.Fatal(err)
			}
		}
		if len(q.jobs) != 0 || q.hedge != nil {
			t.Fatal("queue still busy")
		}
	})
}

func TestHedgeRefusesBusyOrQueuedLocal(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(4)
		const ms = time.Millisecond
		q.observe(Worker{ID: "host", Model: "m"}, Sample{ms, ms, ms})
		r := Request{"m", 8, 128}
		mark := new(atomic.Pointer[time.Time])
		ctx := context.WithValue(t.Context(), startKey{}, mark)
		Begin(ctx)
		q.jobs = []*ticket{{active: "peer", model: "m", continuous: true, mark: mark}, {}}
		for _, id := range []string{"host", ""} {
			q.jobs[1].active = id
			if q.TryHedge(ctx, "peer", "host", r, 8, 70*ms) != nil {
				t.Fatal("competed with primary work")
			}
		}
		q.jobs = q.jobs[:1]
		other := context.WithValue(t.Context(), startKey{}, new(atomic.Pointer[time.Time]))
		Begin(other)
		if q.TryHedge(other, "peer", "host", r, 8, 70*ms) != nil {
			t.Fatal("borrowed a sibling's start marker")
		}
		h := q.TryHedge(ctx, "peer", "host", r, 8, 70*ms)
		if h == nil {
			t.Fatal("expected admission once the worker is free")
		}
		h.Release()
	})
}

func TestHedgePreemptionRepricesAfterTeardown(t *testing.T) {
	for _, mode := range []string{"arrival", "retry", "cancel", "withdraw"} {
		t.Run(mode, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				const ms = time.Millisecond
				q := New(5)
				host := Worker{ID: "host", Model: "m"}
				peer := Worker{ID: "peer", Model: "m", Group: "g", Slots: 2, TrackStart: true, Continuous: true}
				slow := Worker{ID: "slow", Model: "m"}
				failing := Worker{ID: "setup", Model: "m", TrackStart: true}
				r := Request{"m", 8, 128}
				q.observe(host, Sample{ms, ms, ms})
				q.observe(slow, Sample{ms, 20 * ms, 20 * ms})
				_, err := q.Do(t.Context(), r, offer(peer), func(primary context.Context, _ Worker) (Sample, error) {
					Begin(primary)
					request, cancel := context.WithCancel(t.Context())
					defer cancel()
					type result struct {
						p   Placement
						err error
					}
					done := make(chan result, 1)
					setup := make(chan struct{})
					resume := make(chan struct{})
					var withdrawn atomic.Bool
					demand := func() {
						first := mode == "retry"
						p, err := q.Do(request, r, func() []Worker {
							if first {
								return []Worker{failing}
							}
							if withdrawn.Load() {
								return []Worker{slow}
							}
							return []Worker{slow, host}
						}, func(_ context.Context, w Worker) (Sample, error) {
							if w.ID == failing.ID {
								first = false
								close(setup)
								<-resume
								return Sample{}, Retry(ErrUnavailable)
							}
							return Sample{}, nil
						})
						done <- result{p, err}
					}
					if mode == "retry" {
						// Another worker can still be in setup when the host goes idle.
						go demand()
						<-setup
					}
					h := q.TryHedge(primary, peer.ID, host.ID, r, 8, 70*ms)
					if h == nil {
						t.Fatal("expected a live speculative worker")
					}
					if mode == "retry" {
						close(resume)
					} else {
						go demand()
					}
					synctest.Wait()
					if h.Ctx.Err() == nil || len(done) != 0 || primary.Err() != nil {
						t.Fatal("expected preemption and a wait for cleanup without rerouting")
					}
					// Waiting for local cleanup must not claim any other worker.
					for _, w := range []Worker{slow, peer} {
						p, err := q.Do(t.Context(), r, offer(w), ok)
						if err != nil || p.Worker != w.ID || p.Attempts != 1 {
							t.Fatal("blocked a healthy peer-only sibling", p, err)
						}
					}
					if mode == "cancel" {
						cancel()
						got := <-done
						if !errors.Is(got.err, context.Canceled) || got.p.Attempts != 0 || q.hedge != h {
							t.Fatal("cancelled waiter started work or released another worker", got)
						}
						h.Release()
						return Sample{}, primary.Err()
					}
					want, attempts := host.ID, 1
					if mode == "withdraw" {
						withdrawn.Store(true)
						want = slow.ID // The only remaining authorized destination.
					}
					if mode == "retry" {
						attempts++
					}
					h.Release()
					got := <-done
					if got.err != nil || got.p.Worker != want || got.p.Attempts != attempts {
						t.Fatal("did not reprice current choices", got)
					}
					return Sample{}, primary.Err()
				})
				if err != nil || q.hedge != nil || len(q.jobs) != 0 {
					t.Fatal("leaked or interrupted work", err)
				}
			})
		})
	}
}

func TestHedgeDisconnectPreservesSiblingAndNeverReplays(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const ms = time.Millisecond
		q := New(4)
		host := Worker{ID: "host", Model: "m"}
		peer := Worker{ID: "peer", Model: "m", Group: "g", Slots: 2, TrackStart: true, Continuous: true}
		r := Request{"m", 8, 128}
		q.observe(host, Sample{ms, ms, ms})
		sibling := make(chan context.Context, 1)
		finish := make(chan struct{})
		done := make(chan error, 1)
		go func() {
			_, err := q.Do(t.Context(), r, offer(peer), func(ctx context.Context, _ Worker) (Sample, error) {
				Begin(ctx)
				sibling <- ctx
				<-finish
				return Sample{ms, ms, ms}, ctx.Err()
			})
			done <- err
		}()
		stillRunning := <-sibling
		lost := errors.New("connection dropped after submission")
		for _, disconnected := range []bool{false, true} {
			request, cancel := context.WithCancel(t.Context())
			p, err := q.Do(request, r, offer(peer), func(ctx context.Context, _ Worker) (Sample, error) {
				Begin(ctx)
				h := q.TryHedge(ctx, "peer", "host", r, 8, 70*ms)
				if h == nil {
					t.Fatal("no hedge for a slow live peer")
				}
				if disconnected {
					cancel()
					if !errors.Is(h.Ctx.Err(), context.Canceled) {
						t.Fatal("disconnect left the local worker running")
					}
				}
				h.Release()
				if h.Ctx.Err() == nil || ctx.Err() != request.Err() || stillRunning.Err() != nil {
					t.Fatal("cancellation affected an unrelated context")
				}
				return Sample{}, Retry(lost)
			})
			cancel()
			if err == nil || p.Attempts != 1 || q.hedge != nil || len(q.jobs) != 1 || stillRunning.Err() != nil {
				t.Fatal("ambiguous request was retried, leaked, or affected sibling", err, p)
			}
		}
		close(finish)
		if err := <-done; err != nil || len(q.jobs) != 0 {
			t.Fatal("sibling did not finish normally", err)
		}
	})
}
