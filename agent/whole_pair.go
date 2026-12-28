package main

import (
	"bufio"
	"context"
	"encoding/binary"
	"net"
	"path/filepath"
	"time"
)

// Whole Qwen benchmarks only accept coordinates in the two bundled orders.
// No prompt, user text, model location or generation option crosses the link.
const wholeOp byte = 13

type wholePermit struct {
	pin   string
	until time.Time
	used  byte
}

type wholeView struct {
	Fingerprint string `json:"fingerprint"`
	Seconds     int    `json:"seconds"`
	Orders      int    `json:"orders"`
}

func (a *agent) wholeViewLocked() *wholeView {
	p := a.whole
	if p == nil || !time.Now().Before(p.until) {
		return nil
	}
	return &wholeView{p.pin, max(1, int(time.Until(p.until).Seconds())), 2 - int(p.used&1) - int(p.used>>1)}
}

func (a *agent) stopWholeLocked() {
	p := a.whole
	a.whole = nil
	if p != nil {
		a.notice = "Public benchmark permission ended."
		a.changed()
	}
	if p != nil && a.in != nil && a.in.whole == p {
		a.endLocked(a.in, "Public benchmark stopped.")
	}
}

func (a *agent) wholeAllowedLocked() bool {
	p := a.whole
	return p != nil && time.Now().Before(p.until) && a.caller == "desktop" &&
		a.offer && len(a.enabled) != 0 && a.limit >= wholeBudgetMiB && a.trustsLocked(p.pin) &&
		a.catalog.allowed(qwenModel)
}

func (a *agent) changeWholeLocked(c command) {
	if a.caller != "desktop" || a.me.path == "" || c.Fingerprint != a.me.fingerprint {
		return
	}
	if c.Op == "stopWholeBenchmark" {
		a.stopWholeLocked()
		return
	}
	if a.whole != nil || c.Op != "armWholeBenchmark" || !validID(c.TargetFingerprint, 64) ||
		c.TargetFingerprint == a.me.fingerprint || !a.settingsReadyLocked() || !a.offer ||
		len(a.enabled) == 0 || a.in != nil || len(a.out) != 0 || a.connecting != nil ||
		!a.trustsLocked(c.TargetFingerprint) || !validExpertHelper(a.expert) ||
		!a.canReserveLocked(wholeBudgetMiB, "catalog") ||
		a.hardware.AvailableMiB < wholeBudgetMiB+wholeReserveMiB(a.hardware.TotalMiB) {
		a.notice = "Check your sharing limit, available memory, active network and trusted computer."
		return
	}
	for _, m := range a.catalog.view() {
		if m.ID == qwenModel && m.Enabled && m.State == "ready" {
			a.whole = &wholePermit{pin: c.TargetFingerprint, until: time.Now().Add(10 * time.Minute)}
			a.notice = ""
			return
		}
	}
	a.notice = "Enable and verify the Qwen checkpoint first."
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

func (a *agent) claimWhole(s *session, order byte) (*engine, time.Time, bool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if order > 1 || !a.wholeAllowedLocked() || s.Fingerprint != a.whole.pin || s.Caller != "sdk" ||
		s.Workload != "catalog" || s.Mib != wholeBudgetMiB || !s.Trusted || !s.Unlimited ||
		!a.authorizedLocked(s) || s.compute == nil || s.whole != nil || s.bank != (expertBank{}) ||
		a.whole.used&(1<<order) != 0 {
		return nil, time.Time{}, false
	}
	a.whole.used |= 1 << order
	s.whole = a.whole
	// An approved catalog lease starts with an empty expert helper. Reap
	// it before starting the whole worker so their memory never overlaps.
	old := s.compute
	s.compute = nil
	s.WorkerRSSBytes = 0
	a.changed()
	return old, a.whole.until, true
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

func (a *agent) serveWhole(c net.Conn, in *bufio.Reader, s *session, body []byte) {
	if len(body) != cacheHeader+2 || body[23] != 0 {
		return
	}
	order := body[22]
	orders, err := wholeFixtures()
	if err != nil || order > 1 {
		return
	}
	old, until, ok := a.claimWhole(s, order)
	if !ok {
		return
	}
	ctx, stop := context.WithDeadline(s.ctx, until)
	defer stop()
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
	path, err := a.catalog.verified(ctx, qwenModel)
	if err != nil {
		return
	}
	worker, err := openWholeWorker(ctx, filepath.Dir(path), a.expert)
	if err != nil {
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
				return
			}
			reply = wholeMetrics(uint64(stats.VerifyNs), uint64(stats.SetupNs), uint64(stats.CloseNs),
				uint64(stats.ReserveMiB), uint64(stats.HeadroomMiB), uint64(stats.MinHeadroomMiB), stats.ObservedPeakBytes)
		default:
			f := orders[order][phase-1]
			result, err := worker.Run(f.wholeGroup)
			if err != nil {
				return
			}
			reply, err = wholeAnswer(f, result)
			if err != nil {
				return
			}
		}
		a.mu.Lock()
		allowed := a.wholeAllowedLocked() && s.whole == a.whole && a.authorizedLocked(s)
		a.mu.Unlock()
		if !allowed || ctx.Err() != nil || len(reply) != expected || !a.commitExpert(s, bank) {
			return
		}
		c.SetWriteDeadline(minTime(until, time.Now().Add(timeout)))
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
