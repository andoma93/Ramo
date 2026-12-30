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
	"sync/atomic"
	"time"
)

var (
	ErrFull        = errors.New("generation queue is full")
	ErrUnavailable = errors.New("no available worker for this model")
	ErrInvalid     = errors.New("invalid generation request")
	// ErrSerial signals that paired admission failed before submission. Either
	// participant can return it after cleanup to allow a single-slot attempt.
	ErrSerial = errors.New("paired admission unavailable before submission")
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
	// Slots is the current limit (default one, maximum two). The callback
	// receives the effective limit after applying contention and retry policy.
	Slots int
	// Concurrent work requires an identical model, group and refill policy.
	// A nonempty group normally identifies a fixed two-task grant.
	Group string
	// Continuous permits replacements within the same group when the
	// worker supports independent sequences on a shared model.
	Continuous bool
	// Parallel is output only. It marks a callback joining an existing run.
	Parallel bool
	// TrackStart separates admission from execution. The callback must call
	// Begin when work starts. By default execution starts on reservation.
	TrackStart bool
}

func (w Worker) refillable() bool {
	return w.Group == "" || w.Continuous
}

type startKey struct{}

// Begin marks real execution on the context passed to run. Call once at
// submission for each participant, including both contexts of a paired grant.
// After Begin the attempt cannot be replayed. Repeated calls and untracked
// contexts have no effect.
func Begin(ctx context.Context) {
	mark, _ := ctx.Value(startKey{}).(*atomic.Pointer[time.Time])
	if mark != nil && ctx.Err() == nil {
		now := time.Now()
		mark.CompareAndSwap(nil, &now)
	}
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
	Slots               int  // Effective slot limit on the last attempt.
	Parallel            bool // Either participant in an overlapping run.
	Calibration         bool // A single real job reserved for a missing solo baseline.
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
	active, model, group            string
	joinable, parallel, calibration bool
	continuous                      bool
	reads                           readPhases
	reserved                        time.Time
	mark                            *atomic.Pointer[time.Time]
	overlap                         time.Duration
	finish, validUntil              time.Time       // Only set for a fully measured run.
	pairFinish, pairValidUntil      time.Time       // Also account for contention if a second job joins.
	eligible                        map[string]bool // nil until the first capability snapshot
	waitingFor                      string          // Defer an idle placement for at most one node.
	refill                          bool            // Waiting for one of two occupied, refillable slots.
}

func (t *ticket) started() time.Time {
	if t.mark == nil {
		return t.reserved
	}
	if at := t.mark.Load(); at != nil {
		return *at
	}
	return time.Time{}
}

// Queue limits total outstanding work. Requests compete for each worker
// in FIFO order. Share one queue across all models and clients that may
// use the same physical node.
type Queue struct {
	hedge   *Hedge
	mu      sync.Mutex
	limit   int
	jobs    []*ticket
	changed chan struct{}
	history map[key]history
}

// New limits the number of waiting and running requests together.
func New(limit int) *Queue {
	return &Queue{limit: limit, changed: make(chan struct{}), history: make(map[key]history)}
}

func (q *Queue) signal() {
	close(q.changed)
	q.changed = make(chan struct{})
}

// A retry after failed admission has the same priority over speculative
// work as a new request. Only Release frees the local worker.
func (q *Queue) enqueueLocked(t *ticket) {
	if q.hedge != nil {
		q.hedge.Cancel()
	}
	q.jobs = append(q.jobs, t)
}

func (q *Queue) release(t *ticket, p *Placement, sample *Sample, retry, refused bool) {
	now := time.Now()
	q.mu.Lock()
	defer q.mu.Unlock()
	i := slices.Index(q.jobs, t)
	q.jobs = slices.Delete(q.jobs, i, i+1)
	if t.active != "" {
		start := t.started()
		if !start.IsZero() && (!refused || t.mark != nil) {
			// Each overlap interval ends with the first callback to return.
			// A long local task can span several shorter partners.
			for _, other := range q.jobs {
				if other.active == t.active {
					otherStart := other.started()
					if otherStart.IsZero() || otherStart.After(now) {
						break // The other slot is still in admission.
					}
					shared := min(now.Sub(start), now.Sub(otherStart))
					t.parallel, other.parallel = true, true
					t.overlap += shared
					other.overlap += shared
					break
				}
			}
		}
		p.Parallel, p.Calibration = t.parallel, t.calibration
		// Incidental overlap is evidence for neither profile. In particular,
		// a late arrival must not inflate an existing solo measurement.
		if sample != nil && !start.IsZero() && (!t.parallel || t.overlap >= max(time.Millisecond, now.Sub(start)/2)) {
			q.observeRun(Worker{ID: t.active, Model: t.model, Parallel: t.parallel}, *sample, t.reads)
		}
	}
	if retry {
		*t = ticket{}
		q.enqueueLocked(t)
	}
	q.signal()
}

// An earlier waiter has first claim even if this worker is still occupied.
// Each active ticket retains its slot until run returns, including cleanup.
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
			if busy != nil {
				return nil, false // Both slots are occupied.
			}
			busy = other
		}
	}
	return busy, true
}

// Forecast one refill wave only. At most two tickets can defer an idle
// alternative behind a pair. This leaves the next arrival free to start on
// another node immediately instead of sending it there late in a large batch.
// Never reserve a slot behind a fixed two-task grant or another model.
func (q *Queue) refillWait(t *ticket, w Worker, now time.Time) (time.Duration, time.Duration) {
	active, prior, ahead := 0, 0, true
	var remaining time.Duration
	valid := lifetime
	for _, other := range q.jobs {
		if other == t {
			ahead = false
			continue
		}
		if ahead && other.active == "" && (other.eligible == nil || other.eligible[w.ID]) {
			if prior != 0 || !other.refill || other.waitingFor != w.ID || other.model != w.Model {
				return 0, 0
			}
			prior++
		}
		if other.active != w.ID {
			continue
		}
		if other.model != w.Model || other.group != w.Group || other.continuous != w.Continuous || !other.joinable ||
			!other.pairFinish.After(now) || !other.pairValidUntil.After(now) {
			return 0, 0
		}
		active++
		// Conservatively expect both jobs to finish before the next wave.
		remaining = max(remaining, other.pairFinish.Sub(now))
		valid = min(valid, other.pairValidUntil.Sub(now), other.pairFinish.Sub(now))
	}
	// On release both waiters wake. Keep the second one's place while the
	// first rechecks admission, even if the second goroutine wakes first.
	if active < 2 && !(prior == 1 && t.refill && t.waitingFor == w.ID) {
		return 0, 0
	}
	return remaining, valid
}

type wakeup struct {
	changed <-chan struct{}
	after   time.Duration
}

type candidate struct {
	Worker
	cost, fresh time.Duration
	partner     *ticket
	calibration bool
}

type attemptPolicy byte

const (
	serialOnly attemptPolicy = iota + 1
	exhausted
)

// Duplicate routes for one physical capability cannot expand its limit.
func (q *Queue) slots(w Worker, choices []Worker, policy attemptPolicy) int {
	if q.limit < 2 || w.Slots < 2 || policy == serialOnly {
		return 1
	}
	for _, other := range choices {
		if other.ID == w.ID && other.Model == w.Model && (other.Slots < 2 || other.Group != w.Group || other.Continuous != w.Continuous) {
			return 1
		}
	}
	return 2
}

func (q *Queue) claim(t *ticket, r Request, choices []Worker, tried map[string]attemptPolicy) (Worker, time.Duration, wakeup, error) {
	q.mu.Lock()
	defer q.mu.Unlock()
	eligible := make(map[string]bool)
	var idle, paired, refillable candidate
	var preferred string
	var refill bool
	var earliest, recheck time.Duration
	idleFresh := lifetime
	now := time.Now()
	// A batch preference can expire while both local slots are occupied.
	// With long outputs an unpriced second stream can then delay both
	// peer replies. Allow one overflow job and re-evaluate on refill.
	longOverflow := r.Output >= 128 && slices.ContainsFunc(choices, func(w Worker) bool {
		return w.Group == "" && w.ID != "" && w.Model == r.Model && tried[w.ID] != exhausted
	})
	// Learn a new continuous peer's solo speed before allowing two jobs
	// to block each other when the local device has a single lane or
	// already has measured pair throughput. Use actual overflow only.
	probePeer := len(choices) == 2 && slices.ContainsFunc(choices, func(w Worker) bool {
		if w.Group != "" || w.ID == "" || w.Model != r.Model || tried[w.ID] == exhausted {
			return false
		}
		if w.Slots == 1 {
			return true
		}
		h := q.history[key{w.ID, w.Model}]
		_, valid := h.parallel.predict(now, w, r)
		return w.Slots == 2 && h.parallel.count >= 2 && valid > 0
	})
	for _, w := range choices {
		if w.ID == "" || w.Model != r.Model || tried[w.ID] == exhausted {
			continue
		}
		eligible[w.ID] = true
		if q.hedge != nil && q.hedge.id == w.ID {
			continue
		}
		busy, next := q.owner(t, w.ID)
		w.Parallel = false
		w.Slots = q.slots(w, choices, tried[w.ID])
		h := q.history[key{w.ID, w.Model}]
		cost, fresh := h.predict(now, w, r)
		sharedCost, sharedFresh := h.parallel.predict(now, w, r)
		calibrate := probePeer && w.Slots == 2 && w.Group != "" && w.Continuous &&
			fresh <= 0 && sharedFresh <= 0 && now.Sub(h.lastProbe) >= lifetime
		if calibrate || longOverflow && w.Continuous && w.Group != "" && (h.parallel.count < 2 || sharedFresh <= 0) {
			w.Slots = 1
		}
		if w.Slots == 2 && h.parallel.count >= 2 && sharedFresh > 0 {
			// A stream of pairs might never yield a solo baseline. Use one
			// real request to measure it, at most once per history lifetime.
			calibrate = fresh <= 0 && now.Sub(h.lastProbe) >= lifetime
			// Don't surrender a usable slot to an unmeasured grant on
			// the second wave. A lone local task still supplies a solo
			// baseline without deliberately serializing its siblings.
			if calibrate && w.Group == "" {
				for _, alt := range choices {
					if alt.ID == "" || alt.Group == "" || alt.Model != r.Model || alt.ID == w.ID || alt.Slots > 1 && !alt.Continuous || tried[alt.ID] == exhausted {
						continue
					}
					if _, valid := q.history[key{alt.ID, alt.Model}].predict(now, alt, r); valid <= 0 {
						calibrate = false
						break
					}
				}
			}
			if calibrate || fresh > 0 && float64(sharedCost) >= 1.8*float64(cost) {
				w.Slots = 1
			}
		}
		if !next {
			if w.Slots == 2 && w.refillable() && fresh > 0 && sharedFresh > 0 {
				remaining, valid := q.refillWait(t, w, now)
				run := max(cost, sharedCost)
				if valid > 0 && remaining <= math.MaxInt64-run && (preferred == "" || remaining+run < earliest) {
					preferred, earliest, refill = w.ID, remaining+run, true
					recheck = min(valid, fresh, sharedFresh)
				}
			}
			continue
		}
		if busy == nil {
			idleFresh = min(idleFresh, fresh)
			option := candidate{Worker: w, cost: cost, fresh: fresh, calibration: calibrate}
			if w.Slots == 2 && w.Group == "" && (refillable.ID == "" || cost < refillable.cost) {
				refillable = option
			}
			// Use a spare node before spending an admission on calibration.
			if idle.ID == "" || idle.calibration && !calibrate || idle.calibration == calibrate && cost < idle.cost {
				idle = option
			}
			continue
		}
		if busy.model != w.Model {
			continue
		}
		if w.Slots == 2 && busy.joinable && w.Group == busy.group && busy.continuous == w.Continuous {
			if sharedFresh <= 0 {
				sharedCost = cost
			}
			w.Parallel = true
			option := candidate{Worker: w, cost: sharedCost, fresh: sharedFresh, partner: busy}
			if w.Group == "" && (refillable.ID == "" || sharedCost < refillable.cost) {
				refillable = option
			}
			if paired.ID == "" || sharedCost < paired.cost {
				paired = option
			}
		}
		remaining := busy.finish.Sub(now)
		valid := min(fresh, busy.validUntil.Sub(now))
		if busy.parallel || valid <= 0 || remaining <= 0 || remaining > math.MaxInt64-cost {
			continue
		}
		if preferred == "" || remaining+cost < earliest {
			preferred, earliest, refill = w.ID, remaining+cost, false
			recheck = min(valid, remaining)
		}
	}
	// A neutral token prior can make an unmeasured remote worker look
	// faster than even a known good pair. Fill immediately available,
	// refillable slots first. Once full, let actual overflow measure the
	// grant. Never wait, open an extra session or replay a task to learn.
	best := idle
	if idle.Group != "" && (idle.Slots == 1 || idle.Continuous) && idle.fresh <= 0 && refillable.ID != "" {
		best = refillable
	} else if paired.ID != "" && (idle.ID == "" || idleFresh > 0 && paired.fresh > 0 && paired.cost <= idle.cost/20*17) {
		best = paired
		idleFresh = min(idleFresh, paired.fresh)
	}
	delay := time.Second // Refresh discovery even without a queue event.
	// If we could use the preempted worker, refresh all choices after
	// teardown instead of routing around a transiently occupied slot.
	// Reserve only its place in line so peer-only siblings can proceed.
	if q.hedge != nil && eligible[q.hedge.id] {
		eligible = map[string]bool{q.hedge.id: true}
	} else if best.ID != "" && idleFresh > 0 && preferred != "" && earliest <= best.cost/20*17 &&
		(t.waitingFor == "" || t.waitingFor == preferred) {
		// Require at least 15% savings including the remaining run time.
		// Reserve one place per slot so a later job can use the idle node.
		// If that run overruns or disappears, avoid chaining speculative waits.
		t.waitingFor, t.refill, t.model = preferred, refill, r.Model
		eligible = map[string]bool{preferred: true}
		delay = min(delay, recheck, idleFresh)
	} else if best.ID != "" {
		t.active, t.eligible, t.waitingFor = best.ID, nil, ""
		t.reserved, t.model, t.group = now, best.Model, best.Group
		t.continuous = best.Continuous
		if best.TrackStart {
			// A fresh marker prevents a late signal from a prior attempt
			// starting a replacement that reuses the same queue ticket.
			t.mark = new(atomic.Pointer[time.Time])
		}
		t.joinable = best.Slots == 2
		if best.calibration {
			// Start the cooldown on admission. Failure, cancellation or an
			// answer too short to measure decode must not repeat the probe.
			t.calibration = true
			k := key{best.ID, best.Model}
			h := q.history[k]
			h.lastProbe = now
			q.history[k] = h
		}
		if best.partner != nil && !best.refillable() {
			t.joinable, best.partner.joinable = false, false
		}
		if best.fresh > 0 {
			t.finish, t.validUntil = now.Add(best.cost), now.Add(best.fresh)
			if best.Slots == 2 && best.refillable() {
				h := q.history[key{best.ID, best.Model}]
				if cost, fresh := h.parallel.predict(now, best.Worker, r); fresh > 0 {
					// Include modest runtime jitter in the 15% comparison.
					// A slightly late release should not launch a long job
					// elsewhere. The grace never extends measurement validity.
					run := max(cost, best.cost)
					grace := min(run/8, time.Second, math.MaxInt64-run)
					t.pairFinish = now.Add(run + grace)
					t.pairValidUntil = now.Add(min(fresh, best.fresh))
				}
			}
		}
		q.signal()
		return best.Worker, best.cost, wakeup{}, nil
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

func (q *Queue) acquire(ctx context.Context, t *ticket, r Request, workers func() []Worker, tried map[string]attemptPolicy) (Worker, time.Duration, error) {
	for {
		if ctx.Err() != nil {
			return Worker{}, 0, ctx.Err()
		}
		choices := workers()
		if ctx.Err() != nil {
			return Worker{}, 0, ctx.Err()
		}
		w, cost, wake, err := q.claim(t, r, choices, tried)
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
// resources before returning. Retries join the back of the queue. Retry
// excludes the failed node. ErrSerial permits one return to the same node
// at a reduced limit, only when two-slot admission failed before submission.
func (q *Queue) Do(ctx context.Context, r Request, workers func() []Worker, run func(context.Context, Worker) (Sample, error)) (p Placement, err error) {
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
	q.enqueueLocked(t)
	q.mu.Unlock()
	var completed *Sample
	defer func() { q.release(t, &p, completed, false, errors.Is(err, ErrSerial)) }()
	tried := make(map[string]attemptPolicy)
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
		p.Worker, p.Model, p.Estimate, p.Slots = w.ID, w.Model, estimate, w.Slots
		p.Attempts++
		start = time.Now()
		runCtx := ctx
		if t.mark != nil || ctx.Value(startKey{}) != nil {
			runCtx = context.WithValue(ctx, startKey{}, t.mark)
		}
		reads := new(atomic.Pointer[readPhases])
		sample, err := run(context.WithValue(runCtx, readKey{}, reads), w)
		p.Run += time.Since(start)
		if ctx.Err() != nil {
			return p, ctx.Err()
		}
		if err == nil {
			if r := reads.Load(); r != nil {
				t.reads = *r
			}
			// An answer recovered by a different device carries no
			// observation of the original worker's full execution.
			if sample != (Sample{}) {
				completed = &sample
			}
			return p, nil
		}
		// Bound retries even when discovery keeps introducing new nodes.
		var transient retryable
		refused := errors.Is(err, ErrSerial)
		switch {
		case p.Attempts >= 9 || t.mark != nil && t.mark.Load() != nil:
			return p, err
		case refused && w.Slots == 2:
			tried[w.ID] = serialOnly
		case !refused && errors.As(err, &transient):
			tried[w.ID] = exhausted
		default:
			return p, err
		}
		last = err
		q.release(t, &p, nil, true, refused)
	}
}

type key struct{ worker, model string }
type history struct {
	replies     replyWindow
	measurement // solo
	parallel    measurement
	lastProbe   time.Time
}

func (h history) latest() time.Time {
	if h.parallel.at.After(h.at) {
		return h.parallel.at
	}
	return h.at
}

type measurement struct {
	Sample
	prefillReads, decodeReads    readEstimate
	count                        uint8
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

// Called under the queue lock at release so a new job cannot join a
// completed run between recording the measurement and freeing its slot.
func (q *Queue) observeRun(w Worker, s Sample, reads readPhases) {
	if s.Setup <= 0 && s.Prefill <= 0 && s.Decode <= 0 {
		return
	}
	k := key{w.ID, w.Model}
	now := time.Now()
	h, exists := q.history[k]
	if !exists && len(q.history) >= 64 {
		var oldest key
		for id, entry := range q.history {
			if oldest.worker == "" || entry.latest().Before(q.history[oldest].latest()) {
				oldest = id
			}
		}
		delete(q.history, oldest)
	}
	m := &h.measurement
	if w.Parallel {
		m = &h.parallel
	}
	if now.Sub(m.at) >= lifetime {
		m.count = 0
	}
	if m.count < math.MaxUint8 {
		m.count++
	}
	m.prefillReads.observe(reads.prefill, s.Prefill, now.Sub(m.prefillAt) >= lifetime)
	m.decodeReads.observe(reads.decode, s.Decode, now.Sub(m.decodeAt) >= lifetime)
	m.Setup = smooth(m.Setup, s.Setup, &m.setupAt, now)
	m.Prefill = smooth(m.Prefill, s.Prefill, &m.prefillAt, now)
	m.Decode = smooth(m.Decode, s.Decode, &m.decodeAt, now)
	m.at = now
	q.history[k] = h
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
	add(cost(m.prefillReads.predict(m.Prefill), prefillAge, w.Prefill, 250*time.Millisecond), r.Input)
	add(cost(m.decodeReads.predict(m.Decode), decodeAge, w.Decode, 250*time.Millisecond), r.Output-1)
	return total, lifetime - age
}
