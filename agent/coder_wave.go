package main

import "time"

// Compare predicted finishes across all slots at the start of a burst and
// on each refill. In particular a medium job can finish sooner in a second
// local wave than in the first wave on a slower peer. A shorter job can
// then use that peer immediately. Commit only the head of each idle lane.
func (n *coderNode) firstWave(now time.Time, peers []clusterRoute, local bool) map[*coderCall]clusterRoute {
	if !local || len(peers) == 0 || len(n.queue)+n.occupied[""] <= 4 {
		return nil
	}
	type lane struct {
		target clusterRoute
		free   time.Duration
		first  *coderCall
		busy   bool
	}
	var slots []lane
	add := func(target clusterRoute, capacity int) bool {
		used := 0
		for _, c := range n.running {
			if c.pin != target.pin || c.started.IsZero() {
				continue
			}
			left := c.estimate - now.Sub(c.started)
			if c.estimate <= 0 || left < -time.Second {
				return false // No reliable finish time for this slot.
			}
			slots = append(slots, lane{target: target, free: max(left, time.Millisecond), busy: true})
			used++
		}
		if used != n.occupied[target.pin] || used > capacity {
			return false // A review or another reservation holds a slot.
		}
		for i := used; i < capacity; i++ {
			slots = append(slots, lane{target: target})
		}
		return true
	}
	if !add(clusterRoute{}, 4) {
		return nil
	}
	for _, p := range peers {
		if p.coderSlots != 2 && p.coderSlots != 4 || !add(p, p.coderSlots) {
			return nil
		}
	}
	// The caller promotes jobs after two seconds. A promoted job still
	// benefits from a faster slot due soon, but never wait indefinitely.
	for _, c := range n.queue {
		if c.localOnly || now.Sub(c.queued) >= 30*time.Second {
			return nil
		}
		best := -1
		var finish time.Duration
		for i, s := range slots {
			cost := n.forecast.predict(now, c, s.target)
			if cost <= 0 || cost > coderTimeout {
				return nil
			}
			end := s.free + n.quality.adjust(now, c.limit, s.target, cost)
			if best < 0 || end < finish || end == finish && s.free < slots[best].free {
				best, finish = i, end
			}
		}
		s := &slots[best]
		s.free = finish
		if !s.busy && s.first == nil {
			s.first = c
		}
	}
	assignments := make(map[*coderCall]clusterRoute)
	for _, s := range slots {
		if s.first != nil {
			assignments[s.first] = s.target
		}
	}
	return assignments
}
