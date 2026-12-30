package main

import (
	"context"
	"encoding/binary"
	"sync"
	"time"
)

const (
	agentPairInit      byte = 6
	agentPairSubmit    byte = 7
	agentPairCollect   byte = 8
	agentPairBudgetMiB      = 2 * largeBudgetMiB
	agentPairHeader         = largeHeader + 3
)

// Both lanes use the same pinned revision. Each header entry has a one-byte
// answer limit and a big-endian prompt length. Only submit carries token IDs.
func pairInitFrame(m largeModel, n1, n2 int) []byte {
	if n1 < 1 || n1 > maxPrompt || n2 < 1 || n2 > maxPrompt {
		return nil
	}
	return binary.BigEndian.AppendUint16(append(m.header(agentPairInit, 0, uint16(n1)), 0), uint16(n2))
}

func pairSubmitFrame(m largeModel, ids1, ids2 []uint32, limit1, limit2 int) []byte {
	frame := pairInitFrame(m, len(ids1), len(ids2))
	if frame == nil || limit1 < 1 || limit1 > maxAnswer || limit2 < 1 || limit2 > maxAnswer {
		return nil
	}
	frame[22], frame[23], frame[26] = agentPairSubmit, byte(limit1), byte(limit2)
	for _, ids := range [2][]uint32{ids1, ids2} {
		for _, id := range ids {
			frame = binary.LittleEndian.AppendUint32(frame, id)
		}
	}
	return frame
}

func pairLengths(body []byte) [2]uint16 {
	return [2]uint16{binary.BigEndian.Uint16(body[24:]), binary.BigEndian.Uint16(body[27:])}
}

func (bank expertBank) planAgentPair(m largeModel, body []byte) (expertBank, int, error) {
	if body[22] == agentPairCollect {
		if bank.largeCode != m.code || bank.pairLengths[0] == 0 || bank.largePosition != bank.pairLengths[0] ||
			bank.size != agentPairBudgetMiB*MiB || len(body) != largeHeader || body[23] != 0 || binary.BigEndian.Uint16(body[24:]) != 0 {
			return bank, 0, errProtocol
		}
		return bank, 2 * agentReplySize, nil
	}
	if len(body) < agentPairHeader {
		return bank, 0, errProtocol
	}
	n := pairLengths(body)
	if n[0] < 1 || n[0] > maxPrompt || n[1] < 1 || n[1] > maxPrompt {
		return bank, 0, errProtocol
	}
	ready := expertBank{largeCode: m.code, pairLengths: n, size: agentPairBudgetMiB * MiB}
	if body[22] == agentPairInit {
		if bank != (expertBank{}) || len(body) != agentPairHeader || body[23] != 0 || body[26] != 0 {
			return bank, 0, errProtocol
		}
		return ready, 1, nil
	}
	if body[22] != agentPairSubmit || bank != ready || len(body) != agentPairHeader+4*int(n[0]+n[1]) ||
		body[23] < 1 || body[23] > maxAnswer || body[26] < 1 || body[26] > maxAnswer {
		return bank, 0, errProtocol
	}
	for p := agentPairHeader; p < len(body); p += 4 {
		if binary.LittleEndian.Uint32(body[p:]) >= m.vocabulary {
			return bank, 0, errProtocol
		}
	}
	bank.largePosition = n[0] // Only one submission, even after the answer is collected.
	return bank, 1, nil
}

// Open sequentially so the second helper sees the first one's footprint.
// Both inherit the same lease cancellation. Either exit ends the entire lease.
func (a *agent) openAgentPair(s *session, m largeModel, n [2]uint16) ([]byte, error) {
	var workers [2]*modelUse
	var pending sync.WaitGroup
	for i := range workers {
		a.mu.Lock()
		ok := s.Mib == agentPairBudgetMiB && !s.vulkan && a.authorizedLocked(s) && a.catalog.allowed(m.id) &&
			a.canReserveLocked((2-i)*largeBudgetMiB, "catalog") && (i != 0 || a.dualMetalLocked())
		if i == 0 && ok {
			// Keep the count positive while a child can still start, including
			// a cancellation racing the second openLarge call.
			pending.Add(1)
			s.pairWorkers = &pending
			s.pairRelease = make(chan struct{})
			defer pending.Done()
		}
		a.mu.Unlock()
		if !ok {
			a.end(s, "Access or available memory changed. Both tasks stopped.")
			return nil, errUnavailable
		}
		e, err := a.openLarge(s.ctx, m, 0, m.layers, n[i]-1, s)
		if err != nil {
			a.end(s, "Could not start both model workers.")
			return nil, err
		}
		workers[i] = e
		pending.Go(func() { a.watchUse(s, e) })
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if !a.authorizedLocked(s) || !a.catalog.allowed(m.id) {
		a.endLocked(s, "Model access ended.")
		return nil, errUnavailable
	}
	s.modelUses = workers
	s.compute, s.pairCompute = workers[0].engine, workers[1].engine
	return []byte{1}, nil
}

// Withdraw access immediately. Keep the provider busy until both processes
// have exited, without holding the agent lock across a process wait.
func (a *agent) stopAgentPairLocked(s *session, reason string) {
	if s.pairClosing {
		return
	}
	s.pairClosing = true
	s.cancel()
	s.Reason = "Stopping both model workers."
	a.changed()
	go func() {
		s.pairWorkers.Wait()
		a.mu.Lock()
		defer a.mu.Unlock()
		s.pairWorkers = nil
		a.endLocked(s, reason)
		close(s.pairRelease)
	}()
}

// A following task can reach the provider just before the previous control
// connection closes. Wait only for that lease and never reserve its successor.
func (a *agent) waitForAgentPair(ctx context.Context, pin string) {
	a.mu.Lock()
	s := a.in
	if s == nil || s.pairRelease == nil || s.Fingerprint != pin || !s.Trusted || !a.trustsLocked(pin) {
		a.mu.Unlock()
		return
	}
	released := s.pairRelease
	a.mu.Unlock()
	select {
	case <-ctx.Done():
	case <-released:
	case <-time.After(time.Second):
	}
}

func (a *agent) generateAgentPair(s *session, m largeModel, body []byte, allowed func() bool) []byte {
	split := agentPairHeader + 4*int(pairLengths(body)[0])
	prompts := [2][]byte{body[agentPairHeader:split:split], body[split:]}
	var results [2][]byte
	var wg sync.WaitGroup
	for i, worker := range [2]*engine{s.compute, s.pairCompute} {
		wg.Go(func() {
			results[i] = generateAgent(s.ctx, m, prompts[i], int(body[23+3*i]), allowed, worker.largeStep)
			if results[i] == nil {
				a.end(s, "A model worker stopped. Both tasks were canceled.")
			}
		})
	}
	wg.Wait()
	if results[0] == nil || results[1] == nil || !allowed() {
		return nil
	}
	return append(results[0], results[1]...)
}
