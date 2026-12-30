package main

import (
	"context"
	"encoding/binary"
	"sync"
	"time"

	"github.com/andoma93/Ramo/agent/dispatch"
)

// The queue admits each job independently. A grant belongs to one trusted
// node, cluster, bridge and precision. Only its pump touches the TLS stream.
type continuousGrant struct {
	ctx               context.Context
	cancel            context.CancelFunc
	pin, group, model string
	bridge            *openCodeBridge
	slots             [2]*generationSlot // guarded by owner.mu
	accepted          int
	closing           bool
	closed            chan struct{}
}

type generationSlot struct {
	hedge *localHedge
	ctx   context.Context
	task  preparedTask
	done  chan peerAnswer
	start time.Time
	pos   int
	token uint32
	reads [2]dispatch.ReadSample
	row   []byte
	count int
}

func (b *agentBatch) continuousTask(ctx context.Context, pin string, t preparedTask) peerAnswer {
	a := b.owner
	job := &generationSlot{ctx: ctx, task: t, done: make(chan peerAnswer, 1)}
	for {
		a.mu.Lock()
		if ctx.Err() != nil || !b.allowedLocked(t.m, pin) {
			a.mu.Unlock()
			return peerAnswer{err: errAgent}
		}
		g := a.team.streams[pin]
		if g != nil && (g.closing || g.ctx.Err() != nil || g.accepted >= maxBatchStarts) {
			a.mu.Unlock()
			select {
			case <-ctx.Done():
				return peerAnswer{err: ctx.Err()}
			case <-g.closed:
				continue
			}
		}
		if g == nil {
			run, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
			g = &continuousGrant{ctx: run, cancel: cancel, pin: pin, group: b.group, model: t.Model, bridge: b.openCodeBridge, closed: make(chan struct{})}
			if a.team.streams == nil {
				a.team.streams = make(map[string]*continuousGrant)
			}
			a.team.streams[pin] = g
		}
		if g.model != t.Model || g.group != b.group || g.bridge != b.openCodeBridge || g.slots[0] != nil && g.slots[1] != nil {
			a.mu.Unlock()
			return peerAnswer{err: dispatch.Retry(errAgent)}
		}
		slot := 0
		if g.slots[0] != nil {
			slot = 1
		}
		g.slots[slot] = job
		g.accepted++
		if g.accepted == 1 {
			go g.serve(t.m)
		}
		a.mu.Unlock()
		stop := context.AfterFunc(ctx, g.cancelIfEmpty)
		answer := <-job.done
		// Join here, outside the shared pump. A slow local teardown must
		// not hold another child's next Vulkan frame.
		if job.hedge != nil {
			joined := time.Now()
			answer.hedgeStarted = job.finishHedge()
			answer.localCleanup = time.Since(joined)
		}
		stop()
		return answer
	}
}

// One cancelled OpenCode child must not abort a live sibling. If the last
// child leaves, interrupt even a blocked model open or network read.
func (g *continuousGrant) cancelIfEmpty() {
	a := g.bridge.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	for _, j := range g.slots {
		if j != nil && j.ctx.Err() == nil {
			return
		}
	}
	g.cancel()
}

func (g *continuousGrant) serve(m largeModel) {
	a := g.bridge.owner
	failure := dispatch.Retry(errAgent)
	defer func() {
		g.cancel()
		a.mu.Lock()
		defer a.mu.Unlock()
		delete(a.team.streams, g.pin)
		close(g.closed)
		for _, j := range g.slots {
			if j != nil {
				j.done <- peerAnswer{err: failure}
			}
		}
	}()
	// Do not give the first child's cancellation authority over its sibling.
	b := &agentBatch{openCodeBridge: g.bridge, ctx: g.ctx, group: g.group}
	g.cancelIfEmpty()
	child, routes, label := b.attach(m, g.pin, false)
	if child == nil {
		return
	}
	defer b.release(g.pin)
	reset := sync.OnceFunc(func() { child.action(command{Op: "reset"}) })
	defer reset()
	defer context.AfterFunc(g.ctx, reset)()
	s, problem := child.modelSession(g.ctx, routes, largeBudgetMiB)
	g.cancelIfEmpty()
	if s == nil || problem != "" || s.Fingerprint != g.pin || !b.allowed(m, g.pin) {
		return
	}
	mode := batchBF16
	if g.model == mixedDeepSeek {
		mode = batchQ4
	} else if g.model == q4DeepSeek {
		mode = batchQ4Long
	}
	if _, err := child.expertCall(s, m.header(batchInit, mode, 0)); err != nil {
		return
	}
	started := time.Now()
	for g.ctx.Err() == nil {
		current, frame, active := g.next(b, m)
		if active == 0 {
			return
		}
		// A failure after Begin is ambiguous and can never trigger a replay.
		reply, err := child.expertCall(s, append(m.header(batchStep, 0, 0), frame...))
		if err != nil || len(reply) != stepReply {
			return
		}
		now := time.Now()
		bytes, us := binary.LittleEndian.Uint64(reply[9:]), binary.LittleEndian.Uint64(reply[17:])
		if us > uint64(time.Minute/time.Microsecond) || bytes > 64<<30 {
			failure = errProtocol
			return
		}
		var ready [2]peerAnswer
		for i, j := range current {
			if j == nil {
				continue
			}
			if j.ctx.Err() != nil {
				ready[i].err = j.ctx.Err()
				continue
			}
			if !b.allowed(m, g.pin) {
				return
			}
			token := binary.LittleEndian.Uint32(reply[1+i*4:])
			// Both slots waited the full wall interval. Attribute the shared
			// traffic once across the active requests, including an odd byte.
			share := bytes / uint64(active)
			if active == 2 && i == 0 {
				share += bytes % 2
			}
			complete, err := j.advance(token, now, share, time.Duration(us)*time.Microsecond)
			if err != nil {
				ready[i].err = err
			} else if complete {
				ready[i] = peerAnswer{data: j.row, label: label, reads: j.reads}
			} else if local := j.speculate(b, g.pin, now); local != nil {
				// Retire only this slot. An active sibling keeps its lease.
				ready[i] = peerAnswer{data: local, label: label, reads: j.reads, hedgeWon: true}
			}
		}
		a.mu.Lock()
		for i, r := range ready {
			if r.err != nil || r.data != nil {
				if h := current[i].hedge; h != nil {
					// Stop the loser before waiting for a final peer ACK.
					h.reservation.Cancel()
				}
				g.slots[i] = nil
			}
		}
		g.closing = g.slots == [2]*generationSlot{}
		closing := g.closing
		a.mu.Unlock()
		if closing {
			// Acknowledgement permits KV erasure and a short warm handoff.
			// Completed tokens have already arrived, so never replay on failure.
			if _, err := child.expertCall(s, m.header(batchFinish, 0, 0)); err == nil {
				b.markCompleted(g.pin, started)
			}
			reset()
		}
		for i, r := range ready {
			if r.err != nil || r.data != nil {
				current[i].done <- r
			}
		}
		if closing {
			return
		}
	}
}

// Take a stable set of slots and check the shared authorization before
// marking any of them submitted. A late join waits for the next step.
func (g *continuousGrant) next(b *agentBatch, m largeModel) ([2]*generationSlot, []byte, int) {
	a := g.bridge.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	frame := batchFrame()
	active := 0
	if b.allowedLocked(m, g.pin) {
		for i, j := range g.slots {
			if j != nil && j.ctx.Err() == nil {
				j.input(frame[6*i:])
				active++
			}
		}
	}
	if active == 0 {
		g.closing = true
	}
	return g.slots, frame, active
}

func (s *generationSlot) input(data []byte) {
	if s.pos == 0 {
		s.start = time.Now()
		dispatch.Begin(s.ctx)
		binary.LittleEndian.PutUint16(data, uint16(len(s.task.input.ids)-1))
	}
	token := s.token
	if s.pos < len(s.task.input.ids) {
		token = s.task.input.ids[s.pos]
	}
	binary.LittleEndian.PutUint32(data[2:], token)
}

func (s *generationSlot) advance(token uint32, now time.Time, bytes uint64, wait time.Duration) (bool, error) {
	if s.task.MaxTokens < 1 || s.task.MaxTokens > answerBudget(s.task.Model) || s.count >= s.task.MaxTokens {
		return false, errProtocol
	}
	n := len(s.task.input.ids)
	phase := 0
	if s.pos >= n {
		phase = 1
	}
	s.reads[phase].Bytes += bytes
	s.reads[phase].Wait += wait
	s.reads[phase].Tokens++
	s.pos++
	if s.pos < n {
		if token != idleToken {
			return false, errProtocol
		}
		return false, nil
	}
	if token >= s.task.m.vocabulary {
		return false, errProtocol
	}
	elapsed := now.Sub(s.start)
	if !s.task.input.codec.stop(token) {
		if s.count == 0 {
			s.row = newAnswer(s.task.MaxTokens)
			binary.BigEndian.PutUint64(s.row[2:], uint64(elapsed))
		}
		s.token = token
		binary.LittleEndian.PutUint32(s.row[18+4*s.count:], token)
		s.count++
		setAnswerCount(s.row, s.count)
		if s.count < s.task.MaxTokens {
			return false, nil
		}
	}
	if s.count == 0 {
		return false, errAgent
	}
	binary.BigEndian.PutUint64(s.row[10:], uint64(elapsed))
	return true, nil
}
