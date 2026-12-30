package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"time"

	"github.com/andoma93/Ramo/agent/dispatch"
)

// The stream pump owns the slot. Only the local goroutine writes the
// candidate, publishing it by closing done. Nothing caches either answer.
type localHedge struct {
	reservation *dispatch.Hedge
	done        chan struct{}
	row         []byte
}

func (s *generationSlot) finishHedge() bool {
	if s.hedge == nil {
		return false
	}
	s.hedge.reservation.Cancel()
	<-s.hedge.done
	return true
}

// Called only after a valid, nonterminal token. A broken or stalled
// connection cannot trigger a replay or be mistaken for a local success.
func (s *generationSlot) speculate(b *agentBatch, pin string, now time.Time) []byte {
	t := s.task
	if !t.allowHedge || t.Model != q4DeepSeek || t.MaxTokens < 128 || t.MaxTokens > longAnswer ||
		s.count < 8 || s.count >= t.MaxTokens || len(s.row) != longReplySize || answerCount(s.row) != s.count || s.ctx.Err() != nil {
		return nil
	}
	if s.hedge != nil {
		select {
		case <-s.hedge.done:
			if matchesPrefix(s.row, s.hedge.row, t.MaxTokens) && b.allowed(t.m, pin) {
				return s.hedge.row
			}
		default:
		}
		return nil
	}
	// Limit lock traffic while the local machine is doing ordinary work.
	if s.count%4 != 0 {
		return nil
	}
	a := b.owner
	a.mu.Lock()
	ok := a.team.local == 0 && a.in == nil && a.stopGeneration == nil && a.q4 != nil && a.pressureSamples == 0 && b.allowedLocked(t.m, pin) && a.localModelLocked(t.m.id)
	a.mu.Unlock()
	if !ok {
		return nil
	}
	decode := now.Sub(s.start) - time.Duration(binary.BigEndian.Uint64(s.row[2:]))
	r := dispatch.Request{Model: t.Model, Input: len(t.input.ids), Output: t.MaxTokens}
	res := a.team.queue.TryHedge(s.ctx, pin, "local", r, s.count, decode)
	if res == nil {
		return nil
	}
	h := &localHedge{reservation: res, done: make(chan struct{})}
	s.hedge = h
	// Only the pump can read the live row. The copy can reject a mismatch
	// early, but never substitutes for the full check at delivery.
	prefix := bytes.Clone(s.row[18 : 18+4*s.count])
	// Either the individual request or the shared grant may disappear
	// during model startup. Neither cancellation can affect a sibling.
	stop := context.AfterFunc(b.ctx, res.Cancel)
	go func() {
		defer close(h.done)
		defer res.Release()
		defer stop()
		h.row = b.recoverLocal(res, pin, t, prefix)
		if res.Ctx.Err() != nil {
			h.row = nil
		}
	}()
	return nil
}

// The first acceptable completion must agree with the entire peer prefix
// already received and terminate naturally. A local answer at the cap is
// truncated and cannot replace a peer that may still return a full answer.
func matchesPrefix(remote, local []byte, limit int) bool {
	n, m := answerCount(remote), answerCount(local)
	if n < 8 || n >= m || m >= limit || limit > longAnswer || len(remote) != longReplySize || len(local) != longReplySize {
		return false
	}
	return bytes.Equal(remote[18:18+4*n], local[18:18+4*n])
}

// Only the pinned local Q4 model can participate. This path never enters
// peer selection, never opens a second grant and never changes token limits.
func (b *agentBatch) recoverLocal(res *dispatch.Hedge, pin string, t preparedTask, prefix []byte) []byte {
	ctx := res.Ctx
	a := b.owner
	if ctx.Err() != nil || !b.allowed(t.m, pin) || b.acquireLocal(t.m, dispatch.Worker{ID: "local", Model: t.Model, Slots: 1}) != nil {
		return nil
	}
	defer b.releaseLocal()
	e, err := a.openLargeMode(ctx, t.m, 0, t.m.layers, uint16(len(t.input.ids)-1), nil, localQ4)
	if err != nil {
		return nil
	}
	if !e.reused {
		a.trackAgent(e.modelProcess)
	}
	row, reusable := generateHedge(ctx, t, prefix, func() bool { return b.allowed(t.m, pin) }, e.largeStep)
	a.finishLocal(reusable, e)
	return row
}

// A healthy helper may disagree with the peer. Stop at that exact frame
// and allow the usual KV reset and acknowledgment, never a partial answer.
func generateHedge(ctx context.Context, t preparedTask, prefix []byte, allowed func() bool, step func([]byte, int) ([]byte, error)) ([]byte, bool) {
	skip := len(t.input.ids) - 1 // The final prompt step predicts token zero.
	diverged := false
	started := time.Now()
	row := generateAgent(ctx, t.m, t.tokenBytes(nil), t.MaxTokens, allowed, func(in []byte, size int) ([]byte, error) {
		out, err := step(in, size)
		if err != nil || len(out) != 5 || out[0] != 1 {
			return out, err // generateAgent rejects failed and malformed frames.
		}
		if skip > 0 {
			skip--
		} else if len(prefix) >= 4 {
			id := binary.LittleEndian.Uint32(out[1:])
			codec := t.input.codec
			if id >= t.m.vocabulary || !codec.stop(id) && (id >= uint32(len(codec.pieces)) || codec.pieces[id] == "") {
				return nil, errProtocol
			}
			if id != binary.LittleEndian.Uint32(prefix) {
				diverged = true
				return nil, errAgent
			}
			prefix = prefix[4:]
		}
		return out, nil
	})
	if !diverged {
		if _, err := unpackAgent(t, row, time.Since(started), &agentResult{}); err != nil {
			return nil, false
		}
	}
	if ctx.Err() != nil || !allowed() {
		return nil, false
	}
	if diverged || answerCount(row) >= t.MaxTokens {
		return nil, true
	}
	return row, true
}
