package main

import (
	"cmp"
	"context"
	"errors"
	"net/http"
	"slices"
	"strconv"
	"time"
)

// Each admission represents a single independent OpenCode conversation.
// A queue spans sessions, never cluster selections. Keep the input on the
// caller's stack. The scheduler sees only size, limit, age and capacity.
type coderCall struct {
	batch       *agentBatch
	pin, link   string
	localOnly   bool
	deferred    bool
	limit, size int
	queued      time.Time
	started     time.Time
	estimate    time.Duration
	delivery    *coderDelivery
	ready       chan clusterRoute
	reviewWake  chan struct{}
}

func (c *coderCall) priority(now time.Time) int {
	// Keep a stream of large requests from starving short replies.
	if now.Sub(c.queued) >= 2*time.Second {
		return 1 << 30
	}
	return c.limit*16384 + c.size
}

func (a *agent) coderTargetsLocked(now time.Time) []clusterRoute {
	s := a.cluster
	if s == nil || s.invalid || s.ActiveID == "" || !a.browse {
		return nil
	}
	var peers []clusterRoute
	for pin, r := range s.online {
		if r.coder && pin == r.pin && r.OS == "Linux" && !now.Before(a.coder.cooldown[pin]) &&
			a.inClusterLocked(pin) && a.trustsLocked(pin) && a.validRouteLocked(r) {
			peers = append(peers, r)
		}
	}
	slices.SortFunc(peers, func(a, b clusterRoute) int { return cmp.Compare(a.latency, b.latency) })
	return peers
}

// Keep the longest jobs on the coordinator when a full wave of smaller
// work can occupy a wide peer. The shorter tails leave that peer earlier
// slots for refills. Avoid bringing another GPU into a group that fits
// in the free local slots. A busy peer can still take refills.
func (n *coderNode) choose(c *coderCall, peers []clusterRoute, local bool) (clusterRoute, bool) {
	return n.chooseAt(time.Now(), c, peers, local)
}

func (n *coderNode) chooseAt(now time.Time, c *coderCall, peers []clusterRoute, local bool) (clusterRoute, bool) {
	c.deferred = false
	running := n.occupied[""]
	available := local && running < 4
	var best clusterRoute
	var fastest time.Duration
	var here time.Duration
	if local {
		here = n.localFinish(now, c)
	}
	if !c.localOnly {
		for _, p := range peers {
			used := n.occupied[p.pin]
			if used >= p.coderSlots {
				continue
			}
			if available && used == 0 && running+len(n.queue) <= 4 {
				continue
			}
			there := n.quality.adjust(now, c.limit, p, n.forecast.predict(now, c, p))
			faster := here > 0 && there > 0 && there*5 < here*4
			// A nearly free local lane can beat a slower peer for the last
			// request. Keep filling devices while more work waits behind it.
			if len(n.queue) == 1 && here > 0 && there*4 > here*5 && now.Sub(c.queued) < 2*time.Second {
				c.deferred = !available
				continue
			}
			if !faster && available && p.coderSlots >= 4 && len(n.queue) > 0 && running+len(n.queue) >= 4+p.coderSlots &&
				n.forecast.units(n.queue[len(n.queue)-1])*5 < n.forecast.units(c)*4 && used == 0 {
				continue
			}
			if !available || faster || used < running && len(n.queue)+running+used >= 3 {
				// With no comparable history, retain authenticated latency
				// order. Leave a margin for timing noise between similar GPUs.
				if best.pin == "" || (there > 0 && fastest > 0 && there*10 < fastest*9) {
					best, fastest = p, there
				}
			}
		}
	}
	if best.pin != "" {
		c.deferred = false
		return best, true
	}
	return clusterRoute{}, available
}

func (a *agent) launchCoderLocked() {
	n := a.coder
	if n.wake != nil || len(n.queue) == 0 {
		return
	}
	now := time.Now()
	peers := a.coderTargetsLocked(now)
	if a.cluster != nil {
		n.forecast.refresh(a.cluster.ActiveID, peers, now)
		n.quality.refresh(a.cluster.ActiveID, peers, now)
	}
	local := a.coderCapacityLocked(false)
	slices.SortStableFunc(n.queue, func(a, b *coderCall) int {
		if now.Sub(a.queued) < 2*time.Second && now.Sub(b.queued) < 2*time.Second {
			if order := cmp.Compare(n.forecast.units(b), n.forecast.units(a)); order != 0 {
				return order
			}
		}
		return b.priority(now) - a.priority(now)
	})
	n.trackDelivery(now, peers, local)
	n.limitWidths(peers)
	plan := a.planCoderWaveLocked(now, peers, local)
	for i := 0; i < len(n.queue); {
		c := n.queue[i]
		if !a.coderAllowedLocked(c) {
			a.team.active[c.batch]()
			plan = nil
			n.queue = slices.Delete(n.queue, i, i+1)
			continue
		}
		target, ok := plan[c]
		if plan == nil {
			target, ok = n.chooseAt(now, c, peers, local)
		} else {
			c.deferred = !ok
		}
		if !ok {
			if !local && (c.localOnly || len(peers) == 0) {
				a.team.active[c.batch]()
				n.queue = slices.Delete(n.queue, i, i+1)
				continue
			}
			i++
			continue
		}
		c.pin = target.pin
		c.started, c.estimate = now, n.forecast.predict(now, c, target)
		n.occupied[target.pin]++
		n.queue = slices.Delete(n.queue, i, i+1)
		if target.pin == "" {
			a.team.local++
		} else {
			a.team.reserved[target.pin] = time.Time{}
		}
		c.ready <- target
	}
	a.changed()
}

func (a *agent) enqueueCoderLocked(c *coderCall) {
	n := a.coder
	n.queue = append(n.queue, c)
	// A short coalescing window only when starting an idle queue. Do not
	// wait for a fixed number of jobs or hold a finished lane for a sibling.
	if len(n.running) == 1 && n.wake == nil {
		n.wake = time.AfterFunc(55*time.Millisecond, func() {
			a.mu.Lock()
			defer a.mu.Unlock()
			n.wake = nil
			a.launchCoderLocked()
		})
	} else {
		a.launchCoderLocked()
	}
}

func (a *agent) releaseCoderLocked(c *coderCall) {
	n := a.coder
	c.started = time.Time{}
	n.occupied[c.pin]--
	if c.pin == "" {
		a.team.local--
	} else if n.occupied[c.pin] == 0 {
		delete(a.team.reserved, c.pin)
	}
	a.launchCoderLocked()
	for _, waiting := range n.running {
		if waiting.reviewWake != nil {
			close(waiting.reviewWake)
			waiting.reviewWake = nil
		}
	}
}

func (b *openCodeBridge) queueCoder(ctx context.Context, localOnly bool, limit, size int) (*coderCall, int) {
	a := b.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	n := a.coder
	if !n.permitted("") {
		return nil, 404
	}
	if ctx.Err() != nil || a.openCode != b || !a.openCodeReadyLocked() || a.cluster == nil || a.cluster.invalid ||
		a.stopGeneration != nil || a.in != nil || a.connecting != nil || len(a.out) != 0 || a.team.busy() && !n.busy() ||
		a.pressureSamples != 0 {
		return nil, 503
	}
	if len(n.running) >= 16 {
		return nil, 429
	}
	a.purgeIdleLocked()
	batch := b.reserveBatchLocked(ctx, 1)
	c := &coderCall{batch: batch, localOnly: localOnly, limit: limit, size: size, queued: time.Now(), ready: make(chan clusterRoute, 1)}
	n.running[batch] = c
	a.enqueueCoderLocked(c)
	return c, 0
}

func (c *coderCall) close() {
	a := c.batch.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	n := a.coder
	if i := slices.Index(n.queue, c); i >= 0 {
		n.queue = slices.Delete(n.queue, i, i+1)
	}
	// A cancellation can win the select after a slot was assigned.
	select {
	case <-c.ready:
		a.releaseCoderLocked(c)
	default:
	}
	delete(n.running, c.batch)
	c.batch.closeLocked()
}

func (c *coderCall) run(turns []openCodeTurn) (coderAnswer, time.Time, error) {
	a, ctx := c.batch.owner, c.batch.ctx
	for {
		select {
		case <-ctx.Done():
			return coderAnswer{}, time.Time{}, ctx.Err()
		case target := <-c.ready:
			start := time.Now()
			var answer coderAnswer
			var err error
			submitted := true
			if c.allowed() {
				if target.pin != "" {
					answer, submitted, err = a.remoteCoder(ctx, target, turns, c.limit)
				} else {
					answer, err = c.generate(ctx, turns, c.limit)
				}
			} else {
				err = errUnavailable
			}
			a.mu.Lock()
			if err == nil && a.coderAllowedLocked(c) {
				now := time.Now()
				a.coder.forecast.record(now, target.pin, target.peer, c.limit, now.Sub(start), answer)
				if c.delivery != nil && !c.localOnly && validCoderReply(answer, c.limit) {
					a.coder.forecast.delivered(now, c.delivery, target)
				}
				a.coder.quality.record(now, target.pin, target.peer, c.limit, answer)
			}
			retry := err != nil && !submitted && a.coderAllowedLocked(c)
			if retry {
				if c.delivery != nil {
					c.delivery.invalid = true
				}
				a.coder.cooldown[target.pin] = time.Now().Add(20 * time.Second)
			}
			a.releaseCoderLocked(c)
			if retry {
				c.pin, c.localOnly = "", true
				a.enqueueCoderLocked(c)
			}
			a.mu.Unlock()
			if !retry {
				return answer, start, err
			}
		}
	}
}
func (c *coderCall) allowed() bool {
	a := c.batch.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.coderAllowedLocked(c)
}

func (b *openCodeBridge) serveCoderChat(w http.ResponseWriter, r *http.Request, req openCodeRequest, prompt string) {
	reject := func(code int, msg string) { openCodeJSON(w, code, openCodeError(msg)) }
	turns, ok := coderTranscript(prompt)
	only := r.Header.Values("X-Ramo-Local-Only")
	review := r.Header.Values("X-Ramo-Review")
	if len(review) > 0 && (len(review) != 1 || review[0] != "1" || len(only) > 0) {
		reject(400, "Request peer review once, without the local-only header.")
		return
	}
	if !ok || len(only) > 0 && (len(only) != 1 || only[0] != "1") {
		reject(400, "Use the dedicated ramo-coder text profile without tools or additional system instructions.")
		return
	}
	ctx, stop := context.WithTimeout(r.Context(), 5*time.Minute)
	defer stop()
	call, code := b.queueCoder(ctx, len(only) > 0, req.limit(), len(prompt))
	if code != 0 {
		reject(code, map[int]string{404: "Prepare Qwen Coder on this Mac first.", 429: "The coder queue is full.", 503: "Check Ramo access, active sessions and memory."}[code])
		return
	}
	defer call.close()
	answer, start, err := call.run(turns)
	if errors.Is(err, errCoderInput) {
		reject(400, "Shorten the conversation to fit the 1536-token input limit.")
		return
	}
	if err != nil || !call.allowed() || !validCoderReply(answer, req.limit()) {
		reject(503, "Qwen Coder stopped. Check model files, GPU memory, network and cluster access.")
		return
	}
	placement := "local"
	if call.pin != "" {
		placement = "remote"
	}
	w.Header().Set("X-Ramo-Placement", placement)
	if call.estimate > 0 {
		w.Header().Set("X-Ramo-Estimate-Ms", strconv.FormatInt(call.estimate.Milliseconds(), 10))
	}
	w.Header().Set("X-Ramo-Queue-Ms", strconv.FormatInt(start.Sub(call.queued).Milliseconds(), 10))
	w.Header().Set("X-Ramo-Run-Ms", strconv.FormatInt(time.Since(start).Milliseconds(), 10))
	if len(review) > 0 {
		updated, receipt := call.peerReview(turns, answer)
		if !call.allowed() {
			reject(503, "Qwen Coder access stopped.")
			return
		}
		receipt.write(w.Header(), answer.CompletionTokens)
		answer = updated
	}
	job := &openCodeJob{limit: req.limit(), promptTokens: answer.PromptTokens, updates: make(chan openCodeUpdate, 1), allowed: call.allowed}
	job.finish = answer.Finish
	job.publish(&clusterGeneration{Text: answer.Text, Tokens: answer.CompletionTokens, Status: "Complete"})
	job.respond(ctx, w, req)
}
