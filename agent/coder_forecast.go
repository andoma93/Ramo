package main

import (
	"slices"
	"time"
)

// Only aggregate costs survive a completion. Prompt text, hashes and exact
// sizes are never keys. All access is under the desktop agent's lock.
type coderForecast struct {
	group string
	rates map[string]coderRate
	fill  [3]float64    // fraction of reply budget normally used
	last  coderDelivery // one completed burst, independent of warm token rates
}

type coderRate struct {
	run     string
	seen    time.Time
	step    time.Duration
	samples int
}

func coderBand(limit int) int {
	switch {
	case limit <= 128:
		return 0
	case limit <= 256:
		return 1
	default:
		return 2
	}
}

// A prompt token is less expensive than a generated token under batched
// prefill. Count part of its cost so short, context-heavy requests are not
// mistaken for slow decoding. The estimate never affects output limits.
func (f *coderForecast) units(c *coderCall) int {
	fill := f.fill[coderBand(c.limit)]
	if fill == 0 {
		fill = 0.75
	}
	return max(1, int(float64(c.limit)*fill+0.5)+c.size/64)
}

func (f *coderForecast) record(now time.Time, pin, run string, limit int, elapsed time.Duration, answer coderAnswer) {
	// Ignore small probes and transient failures. Cap the influence of a
	// cold reload, a network stall or an implausible usage receipt.
	if answer.CompletionTokens < 24 || !validCoderReply(answer, limit) || elapsed <= 0 {
		return
	}
	step := elapsed / time.Duration(answer.CompletionTokens+answer.PromptTokens/16)
	if step < 100*time.Microsecond || step > 2*time.Second {
		return
	}
	if f.rates == nil {
		f.rates = make(map[string]coderRate)
	}
	r := f.rates[pin]
	if r.run != run || now.Sub(r.seen) > 3*time.Minute || r.samples == 0 {
		r = coderRate{run: run, step: step}
	} else {
		// Track changing device load without letting one request dominate.
		step = min(2*r.step, max(r.step/2, step))
		r.step += (step - r.step) / time.Duration(min(r.samples+1, 5))
	}
	r.seen = now
	r.samples = min(100, r.samples+1)
	f.rates[pin] = r
	band := coderBand(limit)
	ratio := float64(answer.CompletionTokens) / float64(limit)
	if f.fill[band] == 0 {
		f.fill[band] = ratio
	} else {
		f.fill[band] += (ratio - f.fill[band]) / 6
	}
}

func (f *coderForecast) predict(now time.Time, c *coderCall, target clusterRoute) time.Duration {
	r := f.rates[target.pin]
	if r.samples < 3 || r.run != target.peer || now.Sub(r.seen) > 3*time.Minute {
		return 0
	}
	return time.Duration(f.units(c)) * r.step
}

// Remove old peers, including a provider that restarted with a new run ID.
// Retain at most the selected cluster's live members and the coordinator.
func (f *coderForecast) refresh(group string, peers []clusterRoute, now time.Time) {
	if f.group != group {
		*f = coderForecast{group: group}
		return
	}
	if d := &f.last; d.count != 0 && (now.Sub(d.end()) >= coderDeliveryHorizon ||
		!slices.ContainsFunc(peers, d.samePeer)) {
		f.last = coderDelivery{}
	}
	for pin, r := range f.rates {
		if now.Sub(r.seen) > 3*time.Minute || pin != "" && !slices.ContainsFunc(peers, func(p clusterRoute) bool {
			return p.pin == pin && p.peer == r.run
		}) {
			delete(f.rates, pin)
		}
	}
	if len(f.rates) == 0 {
		f.fill = [3]float64{}
	}
}

// Estimate when the next local lane can actually finish a waiting job.
// Never hold a request without a running local completion to wake it up.
func (n *coderNode) localFinish(now time.Time, c *coderCall) time.Duration {
	duration := n.quality.adjust(now, c.limit, clusterRoute{}, n.forecast.predict(now, c, clusterRoute{}))
	if duration == 0 || n.occupied[""] < 4 {
		return duration
	}
	var first time.Duration
	for _, active := range n.running {
		if active.started.IsZero() || active.pin != "" || active.link != "" {
			continue
		}
		remaining := active.estimate - now.Sub(active.started)
		if remaining > 0 && (first == 0 || remaining < first) {
			first = remaining
		}
	}
	if first == 0 {
		return 0
	}
	return first + duration
}
