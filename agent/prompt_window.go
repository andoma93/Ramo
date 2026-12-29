package main

import (
	"context"
	"encoding/binary"
	"sync"
	"time"
)

const maxPromptWindow = 8

// Keep two known rows in flight even on a short link. Allow one more
// per 5 ms of observed latency, using the same median/p95 midpoint as
// rowCost. This is a queue bound, not an estimate of GPU throughput.
func promptWindow(metrics []linkMetric, discard int) int {
	width := 2
	for _, m := range metrics {
		if m.Selected && m.Samples >= 3 && m.RTTMS > 0 && m.P95MS >= m.RTTMS {
			width += int(min(float64(maxPromptWindow-2), (m.RTTMS+m.P95MS)/10))
			break
		}
	}
	return min(width, discard)
}

// Pipeline ordinary phase-2 frames over the already authenticated data
// connection. Only the known prompt prefix has discard replies. The final
// prompt row and every prediction still run through synchronous expertCall.
func (a *agent) singlePrompt(ctx context.Context, s *session, m largeModel, split byte, n int,
	rows <-chan []byte, allowed func() bool, progress func(int)) (int, error) {
	discard := n - 1
	if n < 1 || n > maxPrompt {
		return 0, errProtocol
	}
	if discard < 2 {
		return 0, nil
	}
	a.mu.Lock()
	if !a.live(s) || s == a.in || s.State != "active" || !s.attached || s.data == nil ||
		s.bank.largePosition != 0 || s.bank.largeCode != m.code || s.bank.largeSplit != split ||
		int(s.bank.largeLimit)-maxAnswer != discard {
		a.mu.Unlock()
		return 0, errUnavailable
	}
	c, deadline, width := s.data, s.deadline, promptWindow(s.Metrics, discard)
	a.mu.Unlock()

	// A serial provider may block writing the previous response until we
	// read it. Drain concurrently, with one ticket per completed write.
	// Both queues fit the entire window, so the reader can always finish
	// when the writer aborts. Only the caller commits or checks permission.
	issued := make(chan expertBank, width)
	acked := make(chan expertBank, width)
	done := make(chan struct{})
	closeSocket := sync.OnceFunc(func() { c.Close() })
	defer context.AfterFunc(ctx, closeSocket)()
	defer context.AfterFunc(s.ctx, closeSocket)()
	go func() {
		defer close(done)
		defer close(acked)
		for bank := range issued {
			if c.SetReadDeadline(minTime(deadline, time.Now().Add(90*time.Second))) != nil {
				closeSocket()
				return
			}
			reply, err := readExpert(c, 5)
			if err != nil || binary.LittleEndian.Uint32(reply[1:]) != ^uint32(0) {
				closeSocket() // Interrupt a concurrent write to a failed stream.
				return
			}
			acked <- bank
		}
	}()
	sent, received := 0, 0
	defer func() {
		if received != discard {
			closeSocket()
		}
		close(issued)
		<-done
	}()
	for received < discard {
		if ctx.Err() != nil || s.ctx.Err() != nil || !allowed() {
			return 0, errUnavailable
		}
		var next <-chan []byte
		if sent < discard && sent-received < width {
			next = rows
		}
		select {
		case <-ctx.Done():
			return 0, ctx.Err()
		case <-s.ctx.Done():
			return 0, s.ctx.Err()
		case bank, ok := <-acked:
			if !ok || int(bank.largePosition) != received+1 {
				return 0, errProtocol
			}
			if ctx.Err() != nil || s.ctx.Err() != nil || !allowed() || !a.commitExpert(s, bank) {
				return 0, errUnavailable
			}
			received++
		case row := <-next:
			if len(row) != stageRowBytes+1 || row[0] != 1 || ctx.Err() != nil || s.ctx.Err() != nil || !allowed() {
				return 0, errUnavailable
			}
			body := append(m.header(2, split, uint16(sent)), row[1:]...)
			a.mu.Lock()
			bank, expected, err := a.planExpertLocked(s, body, sent-received)
			a.mu.Unlock()
			if err != nil || expected != 5 {
				return 0, errProtocol
			}
			if c.SetWriteDeadline(minTime(deadline, time.Now().Add(90*time.Second))) != nil || writeExpert(c, body) != nil {
				return 0, errUnavailable
			}
			issued <- bank
			sent++
			progress(sent)
		}
	}
	return received, nil
}
