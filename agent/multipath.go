package main

import (
	"context"
	"encoding/binary"
	"net"
	"time"
)

// Both endpoints must explicitly negotiate this on the primary data
// connection. No addresses, identity hints or extra permissions are sent.
const promptLinkOp = "prompt-pair-v1"
const promptSingleOp = "prompt-single-v1"
const promptSameInterface = -1

// Requester: one measured alternative and a break-even test. Provider:
// one completion signal per paired position, fixed before the first row.
type promptLinks struct {
	other         route
	saving, setup time.Duration
	committed     []chan struct{}
}

// Estimate the cost of a 4096-byte activation and its small reply. Treat
// the midpoint of median and p95 as a latency penalty, then account for
// serialization. It is a ranking heuristic, never a throughput measurement.
func (m score) rowCost() time.Duration {
	const wireBytes = 5 + largeHeader + stageRowBytes + 5 + 5
	return m.delay + m.jitter/2 + time.Duration(float64(wireBytes)*float64(time.Second)/(MiB*m.speed))
}

func generationRoutes(scores []score) (score, promptLinks) {
	better := func(x, y score) bool {
		if x.rowCost() != y.rowCost() {
			return x.rowCost() < y.rowCost()
		}
		return x.betterThan(y, "catalog")
	}
	best := scores[0]
	for _, m := range scores[1:] {
		if better(m, best) {
			best = m
		}
	}
	var second score
	for _, m := range scores {
		x, y := best.route, m.route
		if best.count < 21 || m.count < 21 || x.run == "" || x.run != y.run || x.link == y.link ||
			x.index > 0 && x.index == y.index || y.scope == nil || y.scope.Err() != nil {
			continue
		}
		if second.route.link == "" || better(m, second) {
			second = m
		}
	}
	if second.route.link == "" {
		return best, promptLinks{}
	}
	// At most two independent prompt rows can be on the wire. An alternative
	// slower than two primary exchanges cannot pay for itself even ideally.
	saving := 2*best.rowCost() - second.rowCost()
	if saving <= 0 {
		return best, promptLinks{}
	}
	return best, promptLinks{other: second.route, saving: saving, setup: 4 * second.rowCost()}
}

func (p *promptLinks) worthPairing(pairs int) bool {
	return p != nil && p.other.scope != nil && p.other.scope.Err() == nil && pairs > 0 &&
		time.Duration(pairs)*p.saving > max(time.Millisecond, p.setup)
}

func isPromptStep(body []byte) bool {
	return len(body) == largeHeader+stageRowBytes && body[0] == largeOp && body[22] == 2
}

func (a *agent) promptEligibleLocked(s *session) bool {
	return a.live(s) && s == a.in && s.Workload == "catalog" && s.State == "active" &&
		s.attached && s.catalogApproved && (s.compute != nil || s.pendingVulkan()) && s.Trusted && s.Unlimited &&
		s.Caller == "sdk" && s.Mib == largeBudgetMiB && !s.scoped && a.authorizedLocked(s)
}

func (a *agent) acceptPromptLinkLocked(s *session, p packet, pin, link string) int {
	if !a.promptEligibleLocked(s) || s.Fingerprint != pin || s.promptLinks == nil ||
		s.promptLinks.committed != nil || !a.enabled[link] || !s.allowsLink(link) ||
		p != (packet{Op: promptLinkOp, Id: s.wire, Run: a.run}) || s.bank.largePosition != 0 {
		return 0
	}
	m, ok := largeModels[s.bank.largeCode]
	discard := int(s.bank.largeLimit) - maxAnswer
	if !ok || !a.catalog.allowed(m.id) || discard < 2 || discard >= maxPrompt {
		return 0
	}
	// Two local interfaces can reach the same remote adapter. Keep the
	// primary usable and explicitly decline the extra lane before any row.
	if link == s.Route {
		s.promptLinks = nil
		return promptSameInterface
	}
	// Leave the last prompt row (first output token), any unpaired row
	// and every autoregressive step on the original connection.
	pairs := discard / 2
	s.promptLinks.committed = make([]chan struct{}, pairs*2)
	for i := range s.promptLinks.committed {
		s.promptLinks.committed[i] = make(chan struct{})
	}
	s.Reason = "Reading the prompt over " + s.Route + " and " + link + "."
	a.changed()
	return pairs
}

// One reader per authenticated connection. Each position belongs to just
// one lane. The next frame may arrive first, but the normal bank planner
// and worker can run only after the previous commit. No retries or replay.
func (a *agent) promptTurn(s *session, body []byte, secondary bool) (chan struct{}, bool) {
	if !isPromptStep(body) {
		return nil, !secondary
	}
	a.mu.Lock()
	p := s.promptLinks
	if p == nil || p.committed == nil {
		s.promptLinks = nil // Once the first row starts, the link set is final.
		a.mu.Unlock()
		return nil, !secondary
	}
	pos := int(binary.BigEndian.Uint16(body[24:]))
	next := int(s.bank.largePosition)
	a.mu.Unlock()
	if pos >= len(p.committed) {
		return nil, !secondary && pos == next
	}
	if secondary != (pos%2 == 1) || pos < next || pos > next+1 {
		return nil, false
	}
	if pos > 0 {
		timer := time.NewTimer(90 * time.Second)
		defer timer.Stop()
		select {
		case <-p.committed[pos-1]:
		case <-s.ctx.Done():
			return nil, false
		case <-timer.C:
			return nil, false
		}
	}
	return p.committed[pos], true
}

// The ordinary data channel remains attached for the entire lease. No
// secondary connection is attempted for a legacy peer or a short prompt.
// Failure to dial before requesting attachment leaves the primary untouched.
// After requesting attachment, ambiguity ends the job instead of replaying KV.
func (a *agent) pairedPrompt(ctx context.Context, s *session, m largeModel, split byte, n int,
	rows <-chan []byte, allowed func() bool, progress func(int)) (int, string, error) {
	a.mu.Lock()
	p := s.promptLinks
	pairs := (n - 1) / 2
	if !a.live(s) || !p.worthPairing(pairs) || s.bank.largePosition != 0 || s.bank.largeCode != m.code ||
		s.bank.largeSplit != split || int(s.bank.largeLimit)-maxAnswer != n-1 {
		a.mu.Unlock()
		return 0, "", nil
	}
	r := p.other
	a.mu.Unlock()
	if ctx.Err() != nil || !allowed() {
		return 0, "", errUnavailable
	}
	dial, stop := context.WithTimeout(s.ctx, 4*time.Second)
	stopDial := context.AfterFunc(ctx, stop)
	c, _, err := a.connect(dial, r, s.Fingerprint)
	stopDial()
	stop()
	if err != nil {
		return 0, "", nil
	}
	closeSocket := func() { c.NetConn().Close() }
	defer closeSocket()
	defer context.AfterFunc(s.ctx, closeSocket)()
	defer context.AfterFunc(ctx, closeSocket)()
	defer context.AfterFunc(r.scope, closeSocket)()
	if !allowed() || ctx.Err() != nil || s.ctx.Err() != nil || r.scope.Err() != nil {
		return 0, "", errUnavailable
	}
	if send(c, packet{Op: promptLinkOp, Id: s.wire, Run: r.run}) != nil {
		return 0, "", errUnavailable
	}
	ack, err := receive(c)
	if err == nil && ack == (packet{Op: promptSingleOp}) {
		return 0, "", nil
	}
	if err != nil || ack != (packet{Op: promptLinkOp}) {
		return 0, "", errProtocol
	}
	defer context.AfterFunc(ctx, func() { s.data.Close() })()
	if err = a.streamPrompt(ctx, s, m, split, pairs*2, c, rows, allowed, progress); err != nil {
		return 0, "", err
	}
	return pairs * 2, r.link, nil
}

// Maintain a two-entry window, with at most one outstanding row on each
// socket. Validate and commit replies in order even if the second arrives
// first. Prompt-only replies must contain the agreed discard sentinel.
func (a *agent) streamPrompt(ctx context.Context, s *session, m largeModel, split byte, count int,
	other net.Conn, rows <-chan []byte, allowed func() bool, progress func(int)) error {
	lanes := [2]net.Conn{s.data, other}
	var pending [2]expertBank
	for sent, received := 0, 0; received < count; {
		if ctx.Err() != nil || s.ctx.Err() != nil || !allowed() {
			return errUnavailable
		}
		if sent < count && sent-received < 2 {
			var row []byte
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-s.ctx.Done():
				return s.ctx.Err()
			case row = <-rows:
			}
			if len(row) != stageRowBytes+1 || row[0] != 1 || !allowed() || ctx.Err() != nil || s.ctx.Err() != nil {
				return errUnavailable
			}
			body := append(m.header(2, split, uint16(sent)), row[1:]...)
			bank, expected, err := a.planQueuedExpert(s, body, sent > received)
			if err != nil || expected != 5 {
				return errProtocol
			}
			lane := lanes[sent%2]
			if lane.SetDeadline(minTime(s.deadline, time.Now().Add(90*time.Second))) != nil || writeExpert(lane, body) != nil {
				return errUnavailable
			}
			pending[sent%2] = bank
			sent++
			progress(sent)
			continue
		}
		reply, err := readExpert(lanes[received%2], 5)
		if err != nil || binary.LittleEndian.Uint32(reply[1:]) != ^uint32(0) {
			return errProtocol
		}
		if ctx.Err() != nil || !allowed() || !a.commitExpert(s, pending[received%2]) {
			return errUnavailable
		}
		received++
	}
	return nil
}
