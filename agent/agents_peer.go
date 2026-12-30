package main

import (
	"context"
	"encoding/binary"
	"sync"
	"time"

	"github.com/andoma93/Ramo/agent/dispatch"
)

// A provider owns one incoming lease. Two same-model tasks from one batch
// may share the grant, never a helper, KV cache or result channel.
type peerPartner struct {
	ctx  context.Context
	task preparedTask
	done chan peerAnswer
}

type peerAnswer struct {
	hedgeStarted, hedgeWon bool
	reads                  [2]dispatch.ReadSample
	data                   []byte
	label                  string
	err                    error
	pairedTotal            time.Duration
	localCleanup           time.Duration
}

// Both results arrive together. Do not attribute time spent waiting for the
// longer answer to the shorter task's startup cost.
func (a peerAnswer) split() (peerAnswer, peerAnswer) {
	if a.err != nil {
		return a, a
	}
	if len(a.data) != 2*agentReplySize {
		failure := peerAnswer{err: errProtocol}
		return failure, failure
	}
	a.pairedTotal = time.Duration(max(binary.BigEndian.Uint64(a.data[10:]), binary.BigEndian.Uint64(a.data[agentReplySize+10:])))
	other := a
	a.data, other.data = a.data[:agentReplySize:agentReplySize], a.data[agentReplySize:]
	return a, other
}

// Only wait for a sibling that is ready to start now. If the first request
// has moved on, the queue can reconsider the second one as serial work.
func (b *agentBatch) peerTask(ctx context.Context, w dispatch.Worker, t preparedTask) peerAnswer {
	if w.Continuous {
		return b.continuousTask(ctx, w.ID, t)
	}
	if w.Slots > 1 {
		b.owner.mu.Lock()
		join := b.joins[w.ID]
		if join == nil {
			join = make(chan peerPartner)
			b.joins[w.ID] = join
		}
		b.owner.mu.Unlock()
		timeout := time.NewTimer(25 * time.Millisecond)
		defer timeout.Stop()
		if w.Parallel {
			second := peerPartner{ctx: ctx, task: t, done: make(chan peerAnswer, 1)}
			select {
			case <-ctx.Done():
				return peerAnswer{err: ctx.Err()}
			case <-timeout.C:
				return peerAnswer{err: dispatch.ErrSerial}
			case join <- second:
				// Both calls belong to the same runPrepared context. Wait for
				// teardown even on cancellation before releasing either slot.
				return <-second.done
			}
		}
		select {
		case <-ctx.Done():
			return peerAnswer{err: ctx.Err()}
		case partner := <-join:
			if partner.task.m != t.m {
				partner.done <- peerAnswer{err: errAgent}
				return peerAnswer{err: errAgent}
			}
			answer, other := b.peerExchange(ctx, w.ID, t, &partner).split()
			partner.done <- other
			return answer
		case <-timeout.C:
		}
	}
	return b.peerExchange(ctx, w.ID, t, nil)
}

func (b *agentBatch) peerExchange(ctx context.Context, pin string, t preparedTask, second *peerPartner) peerAnswer {
	failure := peerAnswer{err: errAgent}
	setupFailure := peerAnswer{err: dispatch.Retry(errAgent)}
	budget, collect, size := largeBudgetMiB, agentCollect, agentReplySize
	init := t.m.header(agentInit, 0, uint16(len(t.input.ids)-1))
	if second != nil {
		budget, collect, size = agentPairBudgetMiB, agentPairCollect, 2*agentReplySize
		init = pairInitFrame(t.m, len(t.input.ids), len(second.task.input.ids))
		setupFailure.err = dispatch.ErrSerial
	}
	child, routes, label := b.attach(t.m, pin, second != nil)
	if child == nil {
		return setupFailure
	}
	defer b.release(pin)
	reset := sync.OnceFunc(func() { child.action(command{Op: "reset"}) })
	defer reset()
	defer context.AfterFunc(ctx, reset)()
	s, problem := child.modelSession(ctx, routes, budget)
	if problem != "" || s == nil || s.Fingerprint != pin {
		return setupFailure
	}
	allowed := func() bool { return ctx.Err() == nil && b.allowed(t.m, pin) }
	if !allowed() {
		return failure
	}
	if _, err := child.expertCall(s, init); err != nil {
		return setupFailure
	}
	if !allowed() {
		return failure
	}
	var body []byte
	if second == nil {
		body = t.tokenBytes(t.m.header(agentSubmit, byte(t.MaxTokens), uint16(len(t.input.ids))))
	} else {
		body = pairSubmitFrame(t.m, t.input.ids, second.task.input.ids, t.MaxTokens, second.task.MaxTokens)
	}
	// A lost submission acknowledgement is ambiguous. Never replay a prompt.
	if _, err := child.expertCall(s, body); err != nil {
		return failure
	}
	submitted := time.Now()
	dispatch.Begin(ctx)
	if second != nil {
		dispatch.Begin(second.ctx)
	}
	for allowed() {
		data, err := child.expertCall(s, t.m.header(collect, 0, 0))
		if err != nil || len(data) != size {
			return failure
		}
		if data[1] != 0 {
			b.markCompleted(pin, submitted)
			return peerAnswer{data: data, label: label}
		}
	}
	return failure
}

// A probe while our own task was running saw zero free capacity. Let the
// next agent batch consider this worker immediately instead of adding it
// halfway through the batch. The next authenticated probe replaces the
// entire route. A new task still needs a fresh grant and capacity check.
func (b *agentBatch) markCompleted(pin string, submitted time.Time) {
	a := b.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.cluster == nil || b.group != a.cluster.ActiveID {
		return
	}
	r, ok := a.cluster.online[pin]
	if ok && r.agents && r.MiB == 0 && r.observed.After(submitted) {
		r.agentFinished = true
		a.cluster.online[pin] = r
	}
}
