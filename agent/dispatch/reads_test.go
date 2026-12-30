package dispatch

import (
	"context"
	"errors"
	"math"
	"testing"
	"testing/synctest"
	"time"
)

// Feed a timing sample without optional read telemetry.
func (q *Queue) observe(w Worker, s Sample) {
	q.observeRun(w, s, readPhases{})
}

func TestReadCostTracksServiceRateWithoutDoubleCounting(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const ms = time.Millisecond
		q := New(2)
		w := Worker{ID: "node", Model: "m", TrackStart: true}
		other := Worker{ID: "other", Model: "m", Setup: ms, Prefill: 45 * ms, Decode: 30 * ms}
		r := Request{"m", 2, 2}
		report := func(s Sample, prefill, decode ReadSample) {
			t.Helper()
			_, err := q.Do(t.Context(), r, offer(w), func(ctx context.Context, w Worker) (Sample, error) {
				Begin(ctx)
				RecordReads(ctx, prefill, decode)
				return s, nil
			})
			if err != nil {
				t.Fatal(err)
			}
		}
		check := func(want time.Duration, winner string) {
			t.Helper()
			p, err := q.Do(t.Context(), r, offer(w), ok)
			if err != nil || p.Estimate != want {
				t.Fatalf("estimate %v, want %v, err %v", p.Estimate, want, err)
			}
			p, err = q.Do(t.Context(), r, offer(w, other), ok)
			if err != nil || p.Worker != winner {
				t.Fatalf("placement %v, want %v, err %v", p.Worker, winner, err)
			}
		}
		report(Sample{ms, 100 * ms, 50 * ms}, ReadSample{200, 160 * ms, 2}, ReadSample{100, 30 * ms, 1})
		check(251*ms, other.ID)
		// Faster reads warm the cache. An average of wall times alone would
		// still predict 171ms and place the task on the slower node.
		report(Sample{ms, 30 * ms, 30 * ms}, ReadSample{200, 20 * ms, 2}, ReadSample{100, 10 * ms, 1})
		check(91*ms, w.ID)
		// A new route reads twice the data. Forecast 150 bytes per token
		// at the new 0.5ms/byte rate plus 20ms non-read cost per token.
		report(Sample{ms, 120 * ms, 0}, ReadSample{400, 200 * ms, 2}, ReadSample{})
		check(221*ms, other.ID)
		// A phase with no read telemetry returns to smoothed wall time.
		report(Sample{ms, 30 * ms, 30 * ms}, ReadSample{}, ReadSample{})
		check(158500*time.Microsecond, other.ID)
		time.Sleep(lifetime)
		check(750*ms, other.ID)
		report(Sample{ms, 15 * ms, 10 * ms}, ReadSample{2, 10 * ms, 2}, ReadSample{1, ms, 1})
		check(41*ms, w.ID)
	})
}

func TestReadsValidateAndSaturate(t *testing.T) {
	for _, s := range []ReadSample{{}, {0, 1, 1}, {1, -1, 1}, {1, 1, 0}, {1, 1, 65537}, {1, 4, 1}} {
		var e readEstimate
		e.observe(ReadSample{1, 1, 1}, 3, true)
		e.observe(s, 3, false)
		if e != (readEstimate{}) || e.predict(42) != 42 {
			t.Fatal("invalid telemetry changed the fallback", s, e)
		}
	}
	var e readEstimate
	e.observe(ReadSample{math.MaxUint64, 1, 1}, 3, true)
	e.observe(ReadSample{1, math.MaxInt64, 1}, math.MaxInt64, false)
	if e.predict(time.Second) != math.MaxInt64 {
		t.Fatal("read forecast wrapped")
	}
}

func TestReadsNeverCrossAttemptsOrProfiles(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		q := New(4)
		a, b := Worker{ID: "first", Model: "m"}, Worker{ID: "second", Model: "m"}
		var stale context.Context
		p, err := q.Do(t.Context(), Request{"m", 1, 1}, offer(a, b), func(ctx context.Context, w Worker) (Sample, error) {
			if w.ID == a.ID {
				stale = ctx
				RecordReads(ctx, ReadSample{1, 1, 1}, ReadSample{})
				return Sample{1, 3, 0}, Retry(errors.New("before submission"))
			}
			RecordReads(stale, ReadSample{2, 2, 1}, ReadSample{})
			return Sample{1, 3, 0}, nil
		})
		if err != nil || p.Attempts != 2 || len(q.history) != 1 || q.history[key{b.ID, b.Model}].prefillReads != (readEstimate{}) {
			t.Fatal("retry leaked reads", p, err)
		}
		b.Parallel = true
		q.observeRun(b, Sample{1, 3, 0}, readPhases{prefill: ReadSample{1, 1, 1}})
		h := q.history[key{b.ID, b.Model}]
		if h.parallel.prefillReads == (readEstimate{}) || h.prefillReads != (readEstimate{}) {
			t.Fatal("overlap changed the solo forecast")
		}
		time.Sleep(lifetime)
		q.observeRun(b, Sample{1, 4, 0}, readPhases{prefill: ReadSample{2, 2, 1}})
		h = q.history[key{b.ID, b.Model}]
		if h.parallel.prefillReads.bytesPerToken != 2 {
			t.Fatal("expired demand still affects forecast")
		}
	})
}
