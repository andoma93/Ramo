package dispatch

import (
	"context"
	"math"
	"sync/atomic"
	"time"
)

// ReadSample describes one phase of one generation. Bytes counts logical
// weight reads, including hits in the OS cache. Wait is the part of elapsed
// wall time blocked on those reads and unpacking, never summed thread time.
// Tokens includes the stop step if computed. Zero values omit the phase.
type ReadSample struct {
	Bytes  uint64
	Wait   time.Duration
	Tokens int
}

type readKey struct{}
type readPhases struct{ prefill, decode ReadSample }

// RecordReads attaches optional measurements to the current Do attempt.
// Call once before returning from run. Failed, cancelled and retried attempts
// cannot train the predictor. No prompts, addresses or expert IDs are stored.
func RecordReads(ctx context.Context, prefill, decode ReadSample) {
	if dst, _ := ctx.Value(readKey{}).(*atomic.Pointer[readPhases]); dst != nil {
		dst.CompareAndSwap(nil, &readPhases{prefill, decode})
	}
}

// Weight demand varies with routing. Smooth the number of bytes and
// non-read time per step, but price those bytes at the latest observed
// service rate so that a cold disk and a warm page cache rank differently.
// Keep separate profiles by worker, model, phase and actual overlap.
type readEstimate struct {
	bytesPerToken, nsPerByte float64
	other                    time.Duration
}

func (e *readEstimate) observe(s ReadSample, unit time.Duration, expired bool) {
	if unit <= 0 {
		return // This phase was not observed. Its own timestamp still expires.
	}
	if s.Bytes == 0 || s.Wait <= 0 || s.Tokens < 1 || s.Tokens > 65536 || s.Wait/time.Duration(s.Tokens) > unit {
		*e = readEstimate{} // Missing or inconsistent telemetry: use wall time.
		return
	}
	bytes := float64(s.Bytes) / float64(s.Tokens)
	other := unit - s.Wait/time.Duration(s.Tokens)
	if !expired && e.bytesPerToken > 0 {
		bytes = (e.bytesPerToken + bytes) / 2
		other = e.other + (other-e.other)/2
	}
	*e = readEstimate{bytes, float64(s.Wait) / float64(s.Bytes), other}
}

func (e readEstimate) predict(wall time.Duration) time.Duration {
	if e.bytesPerToken == 0 {
		return wall
	}
	// Replace the embedded wait. Adding it to wall would double count I/O.
	wait := e.bytesPerToken * e.nsPerByte
	if wait >= float64(math.MaxInt64-e.other) {
		return math.MaxInt64
	}
	return max(1, e.other+time.Duration(math.Round(wait)))
}
