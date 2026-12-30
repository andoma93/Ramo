package dispatch

import (
	"cmp"
	"slices"
	"time"
)

// BatchPlan is a short-lived first-attempt preference, never a reservation.
// The caller must still check live capabilities and authorize every task.
type BatchPlan struct {
	Workers []string
	Order   []int
	Until   time.Time
}

type durations struct{ solo, paired, peer time.Duration }

// A pair may slow down while later requests are still waiting in the
// queue. Stop restricting those requests as soon as the pair loses a slot.
func (q *Queue) PairStillFits(w Worker, r Request) bool {
	if w.Slots != 2 || w.Group != "" || w.Model != r.Model {
		return false
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	h := q.history[key{w.ID, w.Model}]
	now := time.Now()
	solo, s := h.predict(now, w, r)
	pair, p := h.parallel.predict(now, w, r)
	return s > 0 && p > 0 && h.parallel.count >= 2 && float64(pair) < 1.8*float64(solo)
}

// Estimate the last completion for two refillable slots and one slower
// worker. On the fast machine the longer slot finishes its unmatched tail
// at solo speed. The queue still handles admission and actual start order.
func completion(costs []durations, order []int, mask int) time.Duration {
	var lanes [2]time.Duration
	var last [2]int
	var other time.Duration
	for _, i := range order {
		c := costs[i]
		if mask&(1<<i) != 0 {
			other += c.peer
			continue
		}
		slot := 0
		if lanes[1] < lanes[0] {
			slot = 1
		}
		lanes[slot] += c.paired
		last[slot] = i
	}
	long := 0
	if lanes[1] > lanes[0] {
		long = 1
	}
	tail := lanes[long] - lanes[1-long]
	c := costs[last[long]]
	return max(other, lanes[1-long]+time.Duration(float64(tail)*float64(c.solo)/float64(c.paired)))
}

// PlanBatch orders a refillable pair's work and, when there is one
// measured, slower worker, estimates placements at the start of a batch.
// Empty worker IDs and a zero deadline only control registration order.
// At most eight tasks means only 256 assignments. Never make a slower
// machine responsible for a long answer just because it happened to be free.
func (q *Queue) PlanBatch(requests []Request, choices []Worker) BatchPlan {
	if len(requests) < 2 || len(requests) > 8 || len(choices) < 1 || len(choices) > 2 {
		return BatchPlan{}
	}
	fast := choices[0]
	var peer Worker
	if len(choices) == 2 {
		peer = choices[1]
		if fast.Slots != 2 {
			fast, peer = peer, fast
		}
		if peer.ID == "" || fast.ID == peer.ID || peer.Slots != 1 || fast.Model != peer.Model {
			return BatchPlan{}
		}
	}
	if fast.ID == "" || fast.Model == "" || fast.Slots != 2 || fast.Group != "" {
		return BatchPlan{}
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	h := q.history[key{fast.ID, fast.Model}]
	p := q.history[key{peer.ID, peer.Model}]
	if len(q.jobs) != 0 || q.limit < len(requests) {
		return BatchPlan{}
	}
	now := time.Now()
	fresh := lifetime
	coldGrant := peer.Group != ""
	measured := h.parallel.count >= 2
	costs := make([]durations, len(requests))
	order := make([]int, len(requests))
	for i, r := range requests {
		if r.Model != fast.Model || r.Input <= 0 || r.Output <= 0 {
			return BatchPlan{}
		}
		solo, s := h.predict(now, fast, r)
		pair, a := h.parallel.predict(now, fast, r)
		if min(solo, pair) <= 0 || max(solo, pair) > 30*time.Minute {
			return BatchPlan{}
		}
		// Contention takes a slot away. A missing solo sample does not
		// trigger calibration while a single-slot grant is unmeasured.
		if peer.ID != "" && h.parallel.count >= 2 && a > 0 && s > 0 && pair*10 >= solo*18 {
			return BatchPlan{}
		}
		// Missing parallel costs must not mask actual solo measurements.
		costs[i] = durations{solo: solo, paired: solo}
		if a > 0 {
			costs[i].paired = pair
			if s > 0 {
				costs[i].paired = max(solo, pair)
			}
		}
		if peer.ID != "" {
			remote, b := p.predict(now, peer, r)
			coldGrant = coldGrant && b <= 0
			fresh = min(fresh, s, a, b)
			measured = measured && fresh > 0 && remote >= 2*max(solo, pair) && remote <= 30*time.Minute
			costs[i].peer = remote
		}
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(costs[b].paired, costs[a].paired) })
	if peer.ID == "" || coldGrant {
		if len(order) < 3 {
			return BatchPlan{}
		}
		// Fill the two slots longest first. Give the first overflow
		// position to the shortest task if a grant still needs timings.
		// Keep ties stable. The live queue chooses every worker.
		if coldGrant {
			i := len(order) - 1
			for i > 2 && costs[order[i-1]].paired == costs[order[i]].paired {
				i--
			}
			shortest := order[i]
			copy(order[3:i+1], order[2:i])
			order[2] = shortest
		}
		return BatchPlan{Workers: make([]string, len(order)), Order: order}
	}
	if !measured {
		return BatchPlan{}
	}
	alone := completion(costs, order, 0)
	if alone >= fresh {
		return BatchPlan{}
	}
	best, finish := 0, alone
	for mask := 1; mask < 1<<len(costs); mask++ {
		if end := completion(costs, order, mask); end < finish {
			best, finish = mask, end
		}
	}
	// Require a five percent predicted improvement for the entire batch.
	if finish > alone*95/100 {
		best = 0
	}
	plan := BatchPlan{Workers: make([]string, len(costs)), Order: order, Until: now.Add(min(fresh, 2*alone))}
	for i := range plan.Workers {
		plan.Workers[i] = fast.ID
		if best&(1<<i) != 0 {
			plan.Workers[i] = peer.ID
		}
	}
	return plan
}
