package main

import "time"

const (
	coderDeliveryHorizon = 4 * time.Minute
	coderRefillWait      = 5 * time.Second
)

// A delivery window covers one simultaneous burst with equal long budgets.
// Keep only counts and last response times. No requests, text or task IDs
// are retained after completion. Index 0 is local, index 1 is the peer.
type coderDelivery struct {
	group, pin, run     string
	count, limit, slots int
	start, until        time.Time
	done                [2]int
	last                [2]time.Time
	invalid             bool
}

func (d coderDelivery) end() time.Time {
	if d.last[0].After(d.last[1]) {
		return d.last[0]
	}
	return d.last[1]
}

func (d coderDelivery) samePeer(p clusterRoute) bool {
	return p.pin == d.pin && p.peer == d.run && p.coderSlots == d.slots
}

// Unlike the initial coalescing timer, this timer must not prevent a real
// completion from dispatching the held work earlier. Arm it only when the
// planner first sets the deadline. The callback rechecks live permissions,
// capacity and routes and does nothing if the original burst has drained.
func (a *agent) planCoderWaveLocked(now time.Time, peers []clusterRoute, local bool) map[*coderCall]clusterRoute {
	n := a.coder
	d := n.queue[0].delivery
	first := d != nil && d.until.IsZero()
	plan := n.firstWave(now, peers, local)
	if first && !d.until.IsZero() {
		time.AfterFunc(time.Until(d.until), func() {
			a.mu.Lock()
			defer a.mu.Unlock()
			if a.coder == n {
				for _, c := range n.queue {
					if c.delivery == d {
						a.launchCoderLocked()
						return
					}
				}
			}
		})
	}
	return plan
}

func (n *coderNode) trackDelivery(now time.Time, peers []clusterRoute, local bool) {
	if !local || len(peers) != 1 || n.forecast.group == "" ||
		len(n.queue) != len(n.running) || len(n.queue) <= 4+peers[0].coderSlots {
		return
	}
	p, first := peers[0], n.queue[0]
	if first.delivery != nil || first.limit < 384 || !validCoderWidth(p.coderSlots) {
		return
	}
	for _, c := range n.queue {
		if c.localOnly || c.limit != first.limit || now.Sub(c.queued) >= 2*time.Second ||
			max(c.size, first.size) > 2*min(c.size, first.size) {
			return
		}
	}
	d := &coderDelivery{group: n.forecast.group, pin: p.pin, run: p.peer, slots: p.coderSlots,
		count: len(n.queue), limit: first.limit, start: now}
	for _, c := range n.queue {
		c.delivery = d
	}
}

// A cancellation, retry or incomplete burst cannot replace a measured pair.
func (f *coderForecast) delivered(now time.Time, d *coderDelivery, p clusterRoute) {
	if d.invalid || d.group != f.group || !now.After(d.start) || now.Sub(d.start) > coderTimeout {
		return
	}
	i := 0
	if p.pin != "" {
		if !d.samePeer(p) {
			return
		}
		i = 1
	}
	d.done[i]++
	d.last[i] = now
	if d.done[0]+d.done[1] == d.count && d.done[0] >= 4 && d.done[1] >= d.slots {
		f.last = *d
	}
}

// At full occupancy, a device that finishes late can receive fewer refills
// next time. Use time to its last delivery divided by its completed jobs.
// Blend this with per-slot costs so changed load still affects placement.
// A recent burst is not proof the engine is still warm.
func (n *coderNode) deliveryCost(now time.Time, d *coderDelivery, i int, p clusterRoute, slots int) time.Duration {
	c := n.queue[0]
	cost := n.forecast.predict(now, c, p)
	if cost > coderTimeout {
		return 0
	}
	cost /= time.Duration(slots)
	h := n.forecast.last
	if h.count == d.count && h.limit == d.limit && h.group == d.group &&
		h.pin == d.pin && h.run == d.run && h.slots == d.slots && h.done[i] >= slots &&
		now.Sub(h.end()) < coderDeliveryHorizon {
		observed := h.last[i].Sub(h.start) / time.Duration(h.done[i])
		if cost == 0 {
			// A pair of local runs can outlast the token-rate history. Reuse
			// the previous share only on refill, never as a slot release time.
			cost = observed
		} else {
			cost = (cost + min(2*cost, max(cost/2, observed))) / 2
		}
	}
	return n.quality.adjust(now, c.limit, p, cost)
}

// For similar long jobs a second full decode on a slow GPU can outlast
// waiting a few seconds for the other device. Only delay an actual refill,
// with a bounded wait and a running job on the preferred device. The
// deadline wakes held work even if a peer never responds.
func (n *coderNode) balanceDelivery(now time.Time, peer clusterRoute) map[*coderCall]clusterRoute {
	d := n.queue[0].delivery
	if d.invalid || !d.samePeer(peer) || d.group != n.forecast.group || d.done[0]+d.done[1] == 0 ||
		now.Sub(d.start) >= 30*time.Second+coderRefillWait {
		return nil
	}
	for _, c := range n.running {
		if c.delivery != d || c.localOnly {
			return nil
		}
	}
	here, there := n.occupied[""], n.occupied[peer.pin]
	if d.done[0]+d.done[1]+here+there+len(n.queue) != d.count {
		return nil
	}
	a, b := n.deliveryCost(now, d, 0, clusterRoute{}, 4), n.deliveryCost(now, d, 1, peer, d.slots)
	if a == 0 || b == 0 {
		return nil
	}
	// Solve (N - remote) * a = remote * b, rounding to a whole job.
	remote := int((time.Duration(d.count)*a + (a+b)/2) / (a + b))
	remoteLeft := remote - d.done[1] - there
	localLeft := len(n.queue) - remoteLeft
	plan := make(map[*coderCall]clusterRoute)
	for _, c := range n.queue {
		switch {
		case localLeft > 0 && here < 4:
			plan[c] = clusterRoute{}
			localLeft--
			here++
		case remoteLeft > 0 && there < d.slots:
			plan[c] = peer
			remoteLeft--
			there++
		}
	}
	if len(plan) > 0 {
		return plan
	}
	if here >= 4 && there >= d.slots {
		return nil
	}
	want := ""
	if here < 4 {
		want = peer.pin
	}
	for _, c := range n.running {
		if c.delivery != d || c.pin != want || c.started.IsZero() || c.estimate <= 0 {
			continue
		}
		remaining := c.estimate - now.Sub(c.started)
		wait := min(coderRefillWait, c.estimate/5)
		if remaining > wait || remaining < -c.estimate/3 {
			continue
		}
		if d.until.IsZero() {
			d.until = now.Add(wait)
			if stop := d.start.Add(30*time.Second + coderRefillWait); stop.Before(d.until) {
				d.until = stop
			}
		}
		return map[*coderCall]clusterRoute{}
	}
	return nil
}
