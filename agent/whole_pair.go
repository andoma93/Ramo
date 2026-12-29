package main

import (
	"bufio"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"net"
	"path/filepath"
	"time"
)

// Whole Qwen benchmarks only accept coordinates in the two bundled orders.
// No prompt, user text, model location or generation option crosses the link.
const wholeOp byte = 13

// A public order uses the existing trusted catalog lease. Only the owner
// can stop a job from the desktop, and a stale click cannot stop its successor.
func (a *agent) stopWholeLocked(c command) {
	s := a.in
	if a.caller == "desktop" && a.me.path != "" && c.Fingerprint == a.me.fingerprint &&
		s != nil && s.whole && c.Id == s.Id {
		a.endLocked(s, "Public benchmark stopped.")
	}
}

func (a *agent) wholeAllowedLocked(s *session) bool {
	return s != nil && a.caller == "desktop" && s.State == "active" && s.Caller == "sdk" &&
		s.Workload == "catalog" && s.catalogApproved && s.Mib == wholeBudgetMiB &&
		s.Trusted && s.Unlimited && s.Automatic && a.authorizedLocked(s) &&
		a.trustsLocked(s.Fingerprint) && a.catalog.allowed(qwenModel)
}

// Phases 0 through 4 mean start, three distinct groups and final release.
// Once claimed a grant cannot be reused for another operation or order.
func (bank expertBank) planWhole(body []byte) (expertBank, int, error) {
	if len(body) != cacheHeader+2 || body[0] != wholeOp || body[1] != 1 || body[22] > 1 || body[23] > 4 ||
		body[23] != bank.wholePhase {
		return bank, 0, errProtocol
	}
	if _, err := modelFor(body); err != nil {
		return bank, 0, errProtocol
	}
	if body[23] == 0 {
		if bank != (expertBank{}) {
			return bank, 0, errProtocol
		}
		return expertBank{wholeOrder: body[22], wholePhase: 1, size: wholeBudgetMiB * MiB}, 1, nil
	}
	if bank.size != wholeBudgetMiB*MiB || bank.wholeOrder != body[22] {
		return bank, 0, errProtocol
	}
	bank.wholePhase++
	if body[23] == 4 {
		bank.size = 0
		return bank, 1 + 7*8, nil
	}
	return bank, 1 + 4*8 + 128*4, nil
}

func (a *agent) claimWhole(s *session, order byte) (*engine, bool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if order > 1 || !a.wholeAllowedLocked(s) || s.compute == nil || s.whole || s.bank != (expertBank{}) ||
		a.pressureSamples != 0 || len(a.out) != 0 || a.connecting != nil {
		return nil, false
	}
	s.whole = true
	// An approved catalog lease starts with an empty expert helper. Reap
	// it before starting the whole worker so their memory never overlaps.
	old := s.compute
	s.compute = nil
	s.WorkerRSSBytes = 0
	a.changed()
	return old, true
}

func wholeMetrics(fields ...uint64) []byte {
	reply := []byte{1}
	for _, value := range fields {
		reply = binary.BigEndian.AppendUint64(reply, value)
	}
	return reply
}

func wholeAnswer(f wholeFixture, r wholeResult) ([]byte, error) {
	if !wholeMatches(f, r) {
		return nil, errProtocol
	}
	reply := wholeMetrics(r.FirstTokenNs, r.ElapsedNs, r.KVBytes, r.PeakBytes)
	for _, row := range r.Tokens {
		for _, id := range row {
			reply = binary.BigEndian.AppendUint32(reply, id)
		}
	}
	return reply, nil
}

// Find the first rejected lane using the original full-answer digests.
func wholeMismatchLane(f wholeFixture, r wholeResult) int {
	if len(f.Hashes) == 4 && len(f.Prompts) == 4 && len(r.Tokens) == 4 {
		for i, ids := range r.Tokens {
			if !wholeLaneMatches(ids, f.Output, f.Hashes[i]) {
				return i + 1
			}
		}
	}
	return 0
}

// Each side renders its own text. The 24 names follow the public provider
// schedule in examples/whole_requests.py, in order, group and lane order.
func wholeMismatchNotice(order byte, phase, lane int, at wholePosition) string {
	names := [2][3][4]string{
		{{"A5", "A6", "A7", "A8"}, {"B1", "B2", "B3", "B4"}, {"B9", "B10", "B11", "B12"}},
		{{"B8", "B7", "B6", "B5"}, {"A12", "A11", "A10", "A9"}, {"A4", "A3", "A2", "A1"}},
	}
	if int(order) < len(names) && phase >= 1 && phase <= len(names[order]) && lane >= 1 && lane <= 4 {
		where := ""
		if at > 0 && at <= 32 {
			where = fmt.Sprintf(" at token %d", at)
		}
		return fmt.Sprintf("Qwen3 order %d, group %d, lane %d (%s) differed from the public reference%s. No group result was sent.",
			order+1, phase, lane, names[order][phase-1][lane-1], where)
	}
	return wholeFailureNotice(order, phase, errWholeMismatch)
}

const (
	// Reasons 1..4 identify a mismatched public lane.
	wholeWorkerStopped = 5
	wholeMemoryStopped = 6
	wholeReasonCount   = 6
)

// Legacy closes omit the position. Only reasons 1..4 may add a position.
func (p packet) validWholeFailure() bool {
	if p.QwenFailure == 0 {
		return p.QwenMismatchAt == 0
	}
	return p.Op == "closed" && p.QwenFailure <= 6*wholeReasonCount &&
		(p.QwenMismatchAt == 0 || (p.QwenMismatchAt <= 32 && (p.QwenFailure-1)%wholeReasonCount < 4))
}

// The code binds the close to the unacknowledged group on this TLS grant.
func (s *session) wholeFailureCode(reason int) byte {
	b := s.bank
	if s.State != "active" || s.Workload != "catalog" || s.Caller != "sdk" || !s.Trusted || !s.Unlimited ||
		s.Mib != wholeBudgetMiB || !validID(s.wire, 32) || b.size != wholeBudgetMiB*MiB ||
		b.wholeOrder > 1 || b.wholePhase < 1 || b.wholePhase > 3 || reason < 1 || reason > wholeReasonCount {
		return 0
	}
	return (b.wholeOrder*3+b.wholePhase-1)*wholeReasonCount + byte(reason)
}

func (a *agent) finishWholeFailure(s *session, notice string, reason int, at wholePosition) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if reason != 0 && s.whole && a.wholeAllowedLocked(s) {
		s.wholeFailure = s.wholeFailureCode(reason)
		if s.wholeFailure != 0 && reason <= 4 && at <= 32 {
			s.wholeMismatchAt = at
		}
	}
	a.endLocked(s, notice)
}

func (a *agent) wholeCloseNoticeLocked(s *session, p packet) string {
	if a.caller != "sdk" || a.sdkLinks == nil || !a.live(s) || s == a.in || s.wholePending == 0 ||
		s.wholePending != s.bank.wholePhase || !a.catalog.allowed(qwenModel) || p.QwenFailure == 0 || !p.validWholeFailure() {
		return ""
	}
	reason := int((p.QwenFailure-1)%wholeReasonCount) + 1
	if p != (packet{Op: "closed", Id: s.wire, QwenFailure: s.wholeFailureCode(reason), QwenMismatchAt: p.QwenMismatchAt}) {
		return ""
	}
	order, phase := s.bank.wholeOrder, int(s.bank.wholePhase)
	switch reason {
	case wholeMemoryStopped:
		return fmt.Sprintf("The provider stopped Qwen3 order %d, group %d to protect memory.", order+1, phase)
	case wholeWorkerStopped:
		return fmt.Sprintf("The provider's Qwen3 worker stopped during order %d, group %d.", order+1, phase)
	default:
		return wholeMismatchNotice(order, phase, reason, p.QwenMismatchAt)
	}
}

// Listen for loss of the data channel while verification or generation
// runs. The control channel and desktop revocation independently cancel s.ctx.
func readWholeCommands(ctx context.Context, c net.Conn, in *bufio.Reader, out chan<- []byte, stop context.CancelFunc) {
	defer stop()
	// Reading starts while the prior job is still running. Its duration
	// must not eat into the worker's idle window between completed jobs.
	until, _ := ctx.Deadline()
	for {
		c.SetReadDeadline(until)
		if _, err := in.Peek(1); err != nil {
			return
		}
		c.SetReadDeadline(time.Now().Add(timeout))
		body, err := readExpert(in, 0)
		if err != nil || len(body) != cacheHeader+2 || body[0] != wholeOp {
			return
		}
		select {
		case out <- body:
		case <-ctx.Done():
			return
		}
	}
}

// Only a fixed code and optional token position may leave the provider. Never send
// process output, paths, or partial results to the requester.
func wholeFailureNotice(order byte, phase int, cause error) string {
	switch {
	case errors.Is(cause, errWholeCapacity):
		return "Qwen3 stopped to protect local memory. Check the host reserve and memory pressure."
	case phase < 0:
		return "Qwen3 checkpoint verification failed. Prepare the model again."
	case phase == 0:
		return "The Qwen3 worker could not start. Check the verified files and bundled Metal helper."
	case phase > 3:
		return "The Qwen3 worker stopped before final release was confirmed."
	case errors.Is(cause, errWholeMismatch):
		return fmt.Sprintf("Qwen3 order %d, group %d differed from the public references. No result was sent for this group.", order+1, phase)
	default:
		return fmt.Sprintf("The Qwen3 worker stopped during order %d, group %d. Check the local benchmark.", order+1, phase)
	}
}

func (a *agent) serveWhole(c net.Conn, in *bufio.Reader, s *session, body []byte) {
	if len(body) != cacheHeader+2 || body[23] != 0 {
		return
	}
	order := body[22]
	orders, err := wholeFixtures()
	if err != nil || order > 1 {
		return
	}
	old, ok := a.claimWhole(s, order)
	if !ok {
		return
	}
	ctx, stop := context.WithCancel(s.ctx)
	defer stop()
	// Reap the worker before ending the grant. Keep the existing reason
	// if the control channel has already cancelled this session.
	var notice string
	var failure int
	var at wholePosition
	defer func() {
		if notice != "" && ctx.Err() == nil {
			a.finishWholeFailure(s, notice, failure, at)
		}
	}()
	cancel := context.AfterFunc(ctx, func() { c.Close() })
	defer cancel()
	next := make(chan []byte)
	go readWholeCommands(ctx, c, in, next, stop)
	old.cancel()
	select {
	case <-old.done:
	case <-ctx.Done():
		return
	}
	// The job is bounded by the worker's own lifetime and idle limits.
	// Recheck capacity after reaping the empty helper, before touching disk.
	a.mu.Lock()
	allowed := a.wholeAllowedLocked(s)
	room := allowed && a.canReserveLocked(wholeBudgetMiB, "catalog") &&
		a.hardware.AvailableMiB >= wholeBudgetMiB+wholeReserveMiB(a.hardware.TotalMiB)
	a.mu.Unlock()
	if !allowed {
		return
	}
	if !room {
		notice = wholeFailureNotice(order, 0, errWholeCapacity)
		return
	}
	verifyCtx, cancelVerify := context.WithTimeout(ctx, wholeIdle)
	path, err := a.catalog.verifiedWhole(verifyCtx)
	cancelVerify()
	if err != nil {
		notice = wholeFailureNotice(order, -1, err)
		return
	}
	worker, err := openWholeWorker(ctx, filepath.Dir(path), a.expert)
	if err != nil {
		notice = wholeFailureNotice(order, 0, err)
		return
	}
	defer worker.Close()
	for phase := 0; phase < 5; phase++ {
		bank, expected, err := a.planExpert(s, body)
		if err != nil || ctx.Err() != nil {
			return
		}
		reply := []byte{1}
		switch phase {
		case 0:
		case 4:
			stats, err := worker.Close()
			if err != nil {
				notice = wholeFailureNotice(order, phase, err)
				return
			}
			reply = wholeMetrics(uint64(stats.VerifyNs), uint64(stats.SetupNs), uint64(stats.CloseNs),
				uint64(stats.ReserveMiB), uint64(stats.HeadroomMiB), uint64(stats.MinHeadroomMiB), stats.ObservedPeakBytes)
		default:
			f := orders[order][phase-1]
			result, err := worker.Run(f.wholeGroup)
			if err != nil {
				failure = wholeWorkerStopped
				if errors.Is(err, errWholeCapacity) {
					failure = wholeMemoryStopped
				}
				notice = wholeFailureNotice(order, phase, err)
				return
			}
			reply, err = wholeAnswer(f, result)
			if err != nil {
				failure = wholeMismatchLane(f, result)
				at = wholeMismatchAt(order, phase, failure, f, result)
				notice = wholeMismatchNotice(order, phase, failure, at)
				return
			}
		}
		a.mu.Lock()
		allowed := a.wholeAllowedLocked(s)
		a.mu.Unlock()
		if !allowed || ctx.Err() != nil || len(reply) != expected || !a.commitExpert(s, bank) {
			return
		}
		c.SetWriteDeadline(time.Now().Add(timeout))
		if writeExpert(c, reply) != nil {
			return
		}
		if phase == 4 {
			a.mu.Lock()
			s.wholeSent = true
			a.mu.Unlock()
			// Let the requester observe zero usage before it releases the grant.
			select {
			case <-ctx.Done():
			case <-next:
			case <-time.After(30 * time.Second):
			}
			return
		}
		var done <-chan struct{}
		var idle <-chan time.Time
		if phase < 3 {
			done = worker.done
		} else {
			// The third group reaps the worker before the final receipt.
			idle = time.After(wholeIdle)
		}
		select {
		case <-ctx.Done():
			return
		case <-done:
			return
		case <-idle:
			return
		case body = <-next:
		}
	}
}
