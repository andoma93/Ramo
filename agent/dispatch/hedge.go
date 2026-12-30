package dispatch

import (
	"context"
	"time"
)

// Hedge reserves an otherwise idle worker for one local copy of a running
// job. Normal admissions preempt this copy and never spend a queue slot on it.
type Hedge struct {
	Ctx    context.Context
	Cancel context.CancelFunc
	queue  *Queue
	id     string
}

// Release follows actual teardown. A cancelled worker still occupies its
// resources until this call, just like a regular queue ticket.
func (h *Hedge) Release() {
	h.Cancel()
	q := h.queue
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.hedge == h {
		q.hedge = nil
		q.signal()
	}
}

// TryHedge never waits for a slot. Price an entire local generation against
// just the unfinished part of a live remote generation. No default rates
// or hints are strong enough evidence to duplicate work.
func (q *Queue) TryHedge(ctx context.Context, primary, local string, r Request, generated int, decode time.Duration) *Hedge {
	if ctx.Err() != nil || primary == "" || local == "" || primary == local || r.Model == "" ||
		r.Input < 1 || r.Output > 65536 || generated < 8 || generated >= r.Output || decode <= 0 || decode > 30*time.Minute {
		return nil
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.hedge != nil || len(q.jobs) >= q.limit {
		return nil
	}
	// Only the specific submitted attempt can reserve its own copy. A
	// sibling on the same connection cannot stand in for an unsent job.
	mark := ctx.Value(startKey{})
	live := false
	for _, j := range q.jobs {
		if j.active == "" || j.active == local {
			return nil
		}
		if j.active == primary && j.model == r.Model && j.continuous && j.mark != nil && j.mark == mark && !j.started().IsZero() {
			live = true
		}
	}
	if !live {
		return nil
	}
	now := time.Now()
	worker := Worker{ID: local, Model: r.Model}
	h := q.history[key{local, r.Model}]
	cost, valid := h.predict(now, worker, r)
	if valid <= 0 && h.parallel.count >= 2 {
		// Paired measurements are conservative for an otherwise idle host.
		cost, valid = h.parallel.predict(now, worker, r)
	}
	if valid <= 0 || cost <= 0 || cost > 30*time.Minute {
		return nil
	}
	if d, ok := ctx.Deadline(); ok && d.Sub(now) <= cost {
		return nil
	}
	remote := q.history[key{primary, r.Model}]
	steps := min(remote.replies.typical(now, r.Output), h.replies.typical(now, r.Output)) - generated
	if steps <= 0 {
		return nil
	}
	// The first output belongs to prefill. Require a 20% expected saving
	// after reprocessing the entire input, including a possible cold start.
	remaining := decode / time.Duration(generated-1) * time.Duration(steps)
	if cost > remaining/5*4 {
		return nil
	}
	run, stop := context.WithCancel(ctx)
	q.hedge = &Hedge{Ctx: run, Cancel: stop, queue: q, id: local}
	return q.hedge
}
