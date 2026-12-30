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

type durations struct{ solo, paired, peer, peerPaired time.Duration }

// Keep only the last eight reply sizes at the same cap. A maximum length
// is a poor estimate for every local task in a batch of short answers.
type replyWindow struct {
	limit, next int
	sizes       [8]int
	times       [8]time.Time
}

// RecordReply is called after successful, authorized completion. It does
// not create workers or extend the lifetime of any timing measurement.
func (q *Queue) RecordReply(p Placement, limit, tokens int) {
	if limit < 1 || limit > 65536 || tokens < 1 || tokens > limit {
		return
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	k := key{p.Worker, p.Model}
	h, ok := q.history[k]
	if !ok {
		return
	}
	window := &h.replies
	if window.limit != limit {
		*window = replyWindow{limit: limit}
	}
	i := window.next
	window.sizes[i], window.times[i] = tokens, time.Now()
	window.next = (i + 1) % len(window.sizes)
	q.history[k] = h
}

func (w *replyWindow) typical(now time.Time, limit int) int {
	if w.limit != limit {
		return limit
	}
	total, n := 0, 0
	for i, t := range w.times {
		if !t.IsZero() && now.Sub(t) < lifetime {
			total += w.sizes[i]
			n++
		}
	}
	if n < 4 {
		return limit
	}
	// Add a possible stop-token step and round up. The generation limit
	// itself never changes.
	return min(limit, (total+n-1)/n+1)
}

// A pair may slow down while later requests are still waiting in the
// queue. Stop restricting those requests as soon as the pair loses a slot.
func (q *Queue) PairStillFits(w Worker, r Request) bool {
	if w.Slots != 2 || !w.refillable() || w.Model != r.Model {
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

type wave struct {
	lanes [2]time.Duration
	tail  [2]float64
}

func (w *wave) add(solo, paired time.Duration) {
	slot := 0
	if w.lanes[1] < w.lanes[0] {
		slot = 1
	}
	w.lanes[slot] += paired
	w.tail[slot] = float64(solo) / float64(paired)
}

// Once one lane drains, the other finishes its unmatched tail at solo speed.
func (w wave) finish() time.Duration {
	long := 0
	if w.lanes[1] > w.lanes[0] {
		long = 1
	}
	tail := w.lanes[long] - w.lanes[1-long]
	return w.lanes[1-long] + time.Duration(float64(tail)*w.tail[long])
}

func completion(costs []durations, order []int, mask int) time.Duration {
	var local, remote wave
	var serial time.Duration
	for _, i := range order {
		c := costs[i]
		if mask&(1<<i) == 0 {
			local.add(c.solo, c.paired)
		} else if c.peerPaired > 0 {
			remote.add(c.peer, c.peerPaired)
		} else {
			serial += c.peer
		}
	}
	return max(local.finish(), remote.finish(), serial)
}

// PlanBatch orders a refillable pair's work and estimates placements with
// one measured, slower worker or a second continuously refillable pair.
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
		if fast.Slots != 2 || fast.Continuous && fast.Group != "" {
			fast, peer = peer, fast
		}
		if peer.ID == "" || fast.ID == peer.ID || fast.Model != peer.Model ||
			peer.Slots != 1 && !(peer.Slots == 2 && peer.Continuous && peer.Group != "") {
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
	continuous := peer.Slots == 2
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
			measured = measured && fresh > 0 && remote > 0 && remote <= 30*time.Minute
			costs[i].peer = remote
			if continuous {
				shared, valid := p.parallel.predict(now, peer, r)
				fresh = min(fresh, valid)
				measured = measured && fresh > 0 && p.parallel.count >= 2 && shared > 0 &&
					shared <= 30*time.Minute && shared*10 < remote*18
				costs[i].peerPaired = max(remote, shared)
			} else {
				measured = measured && remote >= 2*max(solo, pair)
			}
		}
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(costs[b].paired, costs[a].paired) })
	if peer.ID == "" || coldGrant {
		if len(order) < 3 {
			return BatchPlan{}
		}
		// Fill the two slots longest first. Give each unmeasured remote
		// slot a short overflow task if a grant still needs timings.
		// Keep ties stable. The live queue chooses every worker.
		for slot := 2; coldGrant && slot < min(2+peer.Slots, len(order)); slot++ {
			i := len(order) - 1
			for i > slot && costs[order[i-1]].paired == costs[order[i]].paired {
				i--
			}
			shortest := order[i]
			copy(order[slot+1:i+1], order[slot:i])
			order[slot] = shortest
		}
		return BatchPlan{Workers: make([]string, len(order)), Order: order}
	}
	if !measured {
		return BatchPlan{}
	}
	// Estimate replies separately on each refillable worker. Keep the full
	// budget for the slower single-slot peer to avoid a long tail. Use this
	// only for measured planning, never for admission or generation limits.
	for i, r := range requests {
		if continuous {
			remote := r
			remote.Output = p.replies.typical(now, r.Output)
			solo, _ := p.predict(now, peer, remote)
			pair, _ := p.parallel.predict(now, peer, remote)
			costs[i].peer, costs[i].peerPaired = solo, max(solo, pair)
		}
		if typical := h.replies.typical(now, r.Output); typical < r.Output {
			r.Output = typical
			solo, _ := h.predict(now, fast, r)
			pair, _ := h.parallel.predict(now, fast, r)
			costs[i].solo, costs[i].paired = solo, max(solo, pair)
		}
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
