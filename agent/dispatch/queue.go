// Package dispatch places independent generations on approved worker/model
// pairs. It stores no prompts or answers and never opens a connection.
package dispatch

import (
	"context"
	"errors"
	"maps"
	"math"
	"slices"
	"sync"
	"time"
)

var (
	ErrFull        = errors.New("generation queue is full")
	ErrUnavailable = errors.New("no available worker for this model")
	ErrInvalid     = errors.New("invalid generation request")
)

// Request contains a pinned model ID and positive input and output token budgets.
type Request struct {
	Model         string
	Input, Output int
}

// Worker is one currently authorized capability. All models and routes for
// the same physical node must use the same nonempty ID. Optional durations
// are initial estimates for startup, each input token and each extra output
// token. A tie favors the caller's first candidate.
type Worker struct {
	ID, Model              string
	Setup, Prefill, Decode time.Duration
}

// Sample records actual setup time and per-token prefill and decode costs.
// Leave unobserved values at zero, e.g. decode for a one-token response.
type Sample struct {
	Setup, Prefill, Decode time.Duration
}

// Placement identifies the last worker and its predicted run time. Wait
// includes discovery. Wait and Run accumulate across all attempts.
type Placement struct {
	Worker, Model       string
	Attempts            int
	Wait, Run, Estimate time.Duration
}

type retryable struct{ error }

func (r retryable) Unwrap() error { return r.error }

// Retry marks a pre-output failure. Only use this when the task can safely
// move to another eligible node and the current attempt has been torn down.
func Retry(err error) error {
	if err == nil {
		return nil
	}
	return retryable{err}
}

type ticket struct {
	active, model      string
	finish, validUntil time.Time       // Only set for a fully measured run.
	eligible           map[string]bool // nil until the first capability snapshot
	waitingFor         string          // Defer an idle placement for at most one node.
}

// Queue limits total outstanding work. Requests compete for each worker
// in FIFO order. Share one queue across all models and clients that may
// use the same physical node.
type Queue struct {
	mu      sync.Mutex
	limit   int
	jobs    []*ticket
	changed chan struct{}
	history map[key]measurement
}

// New limits the number of waiting and running requests together.
func New(limit int) *Queue {
	return &Queue{limit: limit, changed: make(chan struct{}), history: make(map[key]measurement)}
}

func (q *Queue) signal() {
	close(q.changed)
	q.changed = make(chan struct{})
}

func (q *Queue) release(t *ticket, retry bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	i := slices.Index(q.jobs, t)
	q.jobs = slices.Delete(q.jobs, i, i+1)
	if retry {
		*t = ticket{}
		q.jobs = append(q.jobs, t)
	}
	q.signal()
}

// An earlier waiter has first claim even if this worker is still occupied.
// The active ticket retains exclusive use until run returns, including cleanup.
func (q *Queue) owner(t *ticket, id string) (busy *ticket, next bool) {
	ahead := true
	for _, other := range q.jobs {
		if other == t {
			ahead = false
			continue
		}
		if ahead && other.active == "" && (other.eligible == nil || other.eligible[id]) {
			return nil, false
		}
		if other.active == id {
			busy = other
		}
	}
	return busy, true
}

type wakeup struct {
	changed <-chan struct{}
	after   time.Duration
}

func (q *Queue) claim(t *ticket, r Request, choices []Worker, tried map[string]bool) (Worker, time.Duration, wakeup, error) {
	q.mu.Lock()
	defer q.mu.Unlock()
	eligible := make(map[string]bool)
	var best Worker
	var estimate, validFor time.Duration
	var preferred string
	var earliest, recheck time.Duration
	idleFresh := lifetime
	now := time.Now()
	for _, w := range choices {
		if w.ID == "" || w.Model != r.Model || tried[w.ID] {
			continue
		}
		eligible[w.ID] = true
		busy, next := q.owner(t, w.ID)
		if !next {
			continue
		}
		cost, fresh := q.history[key{w.ID, w.Model}].predict(now, w, r)
		if busy == nil {
			idleFresh = min(idleFresh, fresh)
			if best.ID == "" || cost < estimate {
				best, estimate, validFor = w, cost, fresh
			}
			continue
		}
		remaining := busy.finish.Sub(now)
		valid := min(fresh, busy.validUntil.Sub(now))
		if busy.model != r.Model || valid <= 0 || remaining <= 0 || remaining > math.MaxInt64-cost {
			continue
		}
		if preferred == "" || remaining+cost < earliest {
			preferred, earliest = w.ID, remaining+cost
			recheck = min(valid, remaining)
		}
	}
	delay := time.Second // Refresh discovery even without a queue event.
	// Require at least 15% savings including the remaining run time.
	// Reserve just that place in line so a later job can use the idle node.
	// If that run overruns or disappears, avoid chaining speculative waits.
	if best.ID != "" && idleFresh > 0 && preferred != "" && earliest <= estimate/20*17 &&
		(t.waitingFor == "" || t.waitingFor == preferred) {
		t.waitingFor = preferred
		eligible = map[string]bool{preferred: true}
		delay = min(delay, recheck, idleFresh)
	} else if best.ID != "" {
		t.active, t.eligible, t.waitingFor = best.ID, nil, ""
		if validFor > 0 {
			t.model, t.finish, t.validUntil = best.Model, now.Add(estimate), now.Add(validFor)
		}
		q.signal()
		return best, estimate, wakeup{}, nil
	}
	if len(eligible) == 0 {
		return Worker{}, 0, wakeup{}, ErrUnavailable
	}
	if !maps.Equal(t.eligible, eligible) {
		t.eligible = eligible
		q.signal()
	}
	return Worker{}, 0, wakeup{q.changed, delay}, nil
}

func (q *Queue) acquire(ctx context.Context, t *ticket, r Request, workers func() []Worker, tried map[string]bool) (Worker, time.Duration, error) {
	for {
		if ctx.Err() != nil {
			return Worker{}, 0, ctx.Err()
		}
		w, cost, wake, err := q.claim(t, r, workers(), tried)
		if ctx.Err() != nil {
			return Worker{}, 0, ctx.Err()
		}
		if wake.changed == nil {
			return w, cost, err
		}
		select {
		case <-ctx.Done():
			return Worker{}, 0, ctx.Err()
		case <-wake.changed:
		case <-time.After(wake.after):
		}
	}
}

// Do executes in the caller's goroutine. Both callbacks run outside queue
// locks. workers should quickly list eligible nodes, including ones occupied
// by this queue. It is called again while waiting and before each retry.
// run must recheck authorization at attachment, honor ctx and close its
// resources before returning. Only Retry errors allow another attempt.
// Retries join the back of the queue and never revisit a previous node.
func (q *Queue) Do(ctx context.Context, r Request, workers func() []Worker, run func(context.Context, Worker) (Sample, error)) (Placement, error) {
	var p Placement
	if r.Model == "" || r.Input <= 0 || r.Output <= 0 || workers == nil || run == nil {
		return p, ErrInvalid
	}
	if err := ctx.Err(); err != nil {
		return p, err
	}
	q.mu.Lock()
	if len(q.jobs) >= q.limit {
		q.mu.Unlock()
		return p, ErrFull
	}
	t := new(ticket)
	q.jobs = append(q.jobs, t)
	q.mu.Unlock()
	defer q.release(t, false)
	tried := make(map[string]bool)
	var last error
	for {
		start := time.Now()
		w, estimate, err := q.acquire(ctx, t, r, workers, tried)
		p.Wait += time.Since(start)
		if err != nil {
			if err == ErrUnavailable && last != nil {
				return p, last
			}
			return p, err
		}
		p.Worker, p.Model, p.Estimate = w.ID, w.Model, estimate
		p.Attempts++
		start = time.Now()
		sample, err := run(ctx, w)
		p.Run += time.Since(start)
		if ctx.Err() != nil {
			return p, ctx.Err()
		}
		if err == nil {
			q.observe(w, sample)
			return p, nil
		}
		// Bound each job to the local machine plus eight distinct peers,
		// even when discovery keeps introducing new nodes.
		var transient retryable
		if !errors.As(err, &transient) || p.Attempts >= 9 {
			return p, err
		}
		tried[w.ID], last = true, err
		q.release(t, true)
	}
}

type key struct{ worker, model string }
type measurement struct {
	Sample
	at                           time.Time
	setupAt, prefillAt, decodeAt time.Time
}

const lifetime = 15 * time.Minute

// A one-token reply can refresh startup and prefill without observing decode.
// Track their ages separately so short requests cannot keep old costs alive.
func smooth(previous, current time.Duration, at *time.Time, now time.Time) time.Duration {
	if current <= 0 {
		return previous
	}
	expired := now.Sub(*at) >= lifetime
	*at = now
	if expired {
		return current
	}
	return previous + (current-previous)/2
}

func (q *Queue) observe(w Worker, s Sample) {
	if s.Setup <= 0 && s.Prefill <= 0 && s.Decode <= 0 {
		return
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	k := key{w.ID, w.Model}
	now := time.Now()
	m := q.history[k]
	if _, ok := q.history[k]; !ok && len(q.history) >= 64 {
		var oldest key
		for id, m := range q.history {
			if oldest.worker == "" || m.at.Before(q.history[oldest].at) {
				oldest = id
			}
		}
		delete(q.history, oldest)
	}
	m.Setup = smooth(m.Setup, s.Setup, &m.setupAt, now)
	m.Prefill = smooth(m.Prefill, s.Prefill, &m.prefillAt, now)
	m.Decode = smooth(m.Decode, s.Decode, &m.decodeAt, now)
	m.at = now
	q.history[k] = m
}

// Return the predicted execution cost and how long every required phase
// remains measured. Hints and priors may rank idle nodes but never justify waiting.
func (m measurement) predict(now time.Time, w Worker, r Request) (time.Duration, time.Duration) {
	setupAge, prefillAge, decodeAge := now.Sub(m.setupAt), now.Sub(m.prefillAt), now.Sub(m.decodeAt)
	age := max(setupAge, prefillAge)
	if r.Output > 1 {
		age = max(age, decodeAge)
	}
	// With no estimate, use the same neutral prior for all devices.
	cost := func(measured, age, hint, prior time.Duration) time.Duration {
		if age < lifetime && measured > 0 {
			return measured
		}
		if hint > 0 {
			return hint
		}
		return prior
	}
	total := cost(m.Setup, setupAge, w.Setup, 0)
	add := func(unit time.Duration, n int) {
		if time.Duration(n) > (math.MaxInt64-total)/unit {
			total = math.MaxInt64
		} else {
			total += unit * time.Duration(n)
		}
	}
	add(cost(m.Prefill, prefillAge, w.Prefill, 250*time.Millisecond), r.Input)
	add(cost(m.Decode, decodeAge, w.Decode, 250*time.Millisecond), r.Output-1)
	return total, lifetime - age
}
