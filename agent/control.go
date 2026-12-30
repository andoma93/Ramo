package main

import (
	"context"
	"crypto/tls"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net"
	"slices"
	"time"
)

var errProtocol = errors.New("invalid peer message")

const timeout = 9 * time.Second

// Echo a capability in the existing identify ID slot. A legacy provider
// ignores it, so its strict decoder receives an ordinary timed request.
const trustCapability = "trust-v1"

// Use an existing field only on identify/identity so older strict v3
// decoders still negotiate trust-v1. No caller details enter DNS-SD.
const callerCapability = "caller-v1"

func receive(c net.Conn) (packet, error) {
	var header [2]byte
	var p packet
	c.SetReadDeadline(time.Now().Add(timeout))
	if _, e := io.ReadFull(c, header[:]); e != nil {
		return p, e
	}
	n := binary.BigEndian.Uint16(header[:])
	if n == 0 || n > 1024 {
		return p, errProtocol
	}
	b := make([]byte, n)
	if _, e := io.ReadFull(c, b); e != nil {
		return p, e
	}
	err := strictJSON(b, &p)
	if !p.validWholeFailure() || p.Node != nil && p.Op != "nodeStatusReply" {
		return packet{}, errProtocol
	}
	return p, err
}
func send(c net.Conn, p packet) error {
	body, e := json.Marshal(p)
	if e != nil || len(body) > 1024 {
		return errProtocol
	}
	c.SetWriteDeadline(time.Now().Add(3 * time.Second))
	_, e = c.Write(append(binary.BigEndian.AppendUint16(nil, uint16(len(body))), body...))
	return e
}

func (a *agent) connect(ctx context.Context, r route, pin string) (*tls.Conn, string, error) {
	if r.scope == nil || r.scope.Err() != nil {
		return nil, "", context.Canceled
	}
	dial, cancel := context.WithCancel(ctx)
	defer cancel()
	stop := context.AfterFunc(r.scope, cancel)
	defer stop()
	raw, e := r.dial(dial)
	if e != nil {
		return nil, "", e
	}
	cfg := a.me.config(false, pin)
	if a.sdkLinks != nil {
		// Check the server against the immutable desktop pairing snapshot
		// during TLS, before presenting the computer's client certificate.
		verify := cfg.VerifyConnection
		cfg.VerifyConnection = func(cs tls.ConnectionState) error {
			if err := verify(cs); err != nil {
				return err
			}
			blocked, paired := a.known[fingerprint(cs.PeerCertificates[0].Raw)]
			if !paired || blocked {
				return errIdentity
			}
			return nil
		}
	}
	c := tls.Client(raw, cfg)
	c.SetDeadline(time.Now().Add(4 * time.Second))
	if e = c.HandshakeContext(dial); e != nil {
		raw.Close()
		return nil, "", e
	}
	return c, fingerprint(c.ConnectionState().PeerCertificates[0].Raw), nil
}
func (a *agent) serve(ctx context.Context, raw net.Conn, link string) {
	defer raw.Close()
	unregister := context.AfterFunc(ctx, func() { raw.Close() })
	defer unregister()
	c := tls.Server(raw, a.me.config(true, ""))
	raw.SetDeadline(time.Now().Add(4 * time.Second))
	if c.HandshakeContext(ctx) != nil {
		return
	}
	pin := fingerprint(c.ConnectionState().PeerCertificates[0].Raw)
	p, e := receive(c)
	if e != nil || (p.Run != "" && p.Run != a.run) {
		return
	}
	if p.Op == "request" && p.Workload == "catalog" && p.Caller == "sdk" && p.TrustV1 && p.Unlimited {
		a.waitForAgentPair(ctx, pin)
	}
	a.mu.Lock()
	if ctx.Err() != nil || !a.offer || !a.enabled[link] || a.deniedLocked(pin) {
		a.mu.Unlock()
		return
	}
	switch p.Op {
	case coderCapability:
		ok := p == coderHello(a.run)
		a.mu.Unlock()
		if ok {
			a.serveCoder(ctx, c, link, pin)
		}
	case "nodeStatus":
		response := a.nodeResponseLocked(p, pin)
		a.mu.Unlock()
		if response != nil && ctx.Err() == nil {
			send(c, *response)
		}
	case "requestUpdate":
		allowed := p == (packet{Op: "requestUpdate", Run: a.run, Caller: "sdk"}) && a.canRequestUpdateLocked(ctx, link, pin)
		a.mu.Unlock()
		if allowed {
			a.serveUpdate(ctx, c, link, pin)
		}
	case "capacitySnapshot":
		response := a.capacityReplyLocked(p, pin)
		a.mu.Unlock()
		if response != nil && ctx.Err() == nil {
			send(c, *response)
		}
	case "identify":
		answer := packet{Op: "identity", Run: a.run}
		if p.Id == trustCapability {
			answer.Id = trustCapability
			if p.Revision == callerCapability {
				answer.Revision = callerCapability
				answer.Trusted = a.trustsLocked(pin)
			}
		}
		a.mu.Unlock()
		send(c, answer)
	case "request":
		if !validID(p.Id, 32) || !validTerms(p.Mib, p.Seconds) || !p.validWorkload() ||
			p.Trusted || (p.Unlimited && !p.TrustV1) ||
			(p.Caller != "" && (!p.TrustV1 || !validCaller(p.Caller))) ||
			a.stopGeneration != nil || a.team.busy() || a.in != nil || a.remoteRestartReadyLocked() || (mlxWorkload(p.Workload) && !a.supportsExpertsLocked(p.Workload, p.Mib)) {
			a.mu.Unlock()
			send(c, packet{Op: "busy"})
			return
		}
		s := a.newSession(pin, link, p.Mib, p.Seconds)
		s.Caller = p.Caller
		s.wireTrust, s.RequestedUnlimited = p.TrustV1, p.Unlimited
		s.Workload, s.Adaptive = p.Workload, p.Adaptive
		s.wire = p.Id
		s.State = "pending"
		if s.Workload == "catalog" {
			s.vulkan = a.vulkan != ""
			s.catalogApproved = s.Caller == "sdk" && s.wireTrust && s.RequestedUnlimited && a.catalog.allowed("") && a.trustsLocked(pin)
		}
		approval, automatic := a.savedApprovalLocked(s)
		if s.Workload == "catalog" && (!automatic || !approval.Trust || !s.catalogApproved) {
			s.cancel()
			a.mu.Unlock()
			send(c, packet{Op: "busy"})
			return
		}
		if !automatic && time.Since(a.lastPrompt) < 3*time.Second {
			s.cancel()
			a.mu.Unlock()
			send(c, packet{Op: "busy"})
			return
		}
		a.in = s
		a.notice = ""
		if automatic {
			a.approveLocked(s, approval, true)
			// A user's quota or live memory budget can prevent a trusted
			// grant. Repeating consent cannot fix capacity.
			if approval.Trust && s.State == "pending" {
				a.endLocked(s, a.notice)
				a.mu.Unlock()
				if p.Caller != "" {
					send(c, packet{Op: "capacity"})
				} else {
					send(c, packet{Op: "busy"})
				}
				return
			}
		}
		if s.State == "pending" {
			a.lastPrompt = time.Now()
		}
		a.changed()
		a.mu.Unlock()
		a.control(c, s, true)
	case "profile":
		s := a.in
		if !a.live(s) || !s.allowsLink(link) || s.State != "active" || s.profileSent || p.Id != s.wire || s.Fingerprint != pin {
			a.mu.Unlock()
			return
		}
		s.profileSent = true
		profile := sharedProfile(a.hardware)
		a.mu.Unlock()
		stop := context.AfterFunc(s.ctx, func() { raw.Close() })
		defer stop()
		if s.ctx.Err() == nil {
			send(c, packet{Op: "profile", Hardware: &profile})
		}
	case promptLinkOp:
		s := a.in
		count := a.acceptPromptLinkLocked(s, p, pin, link)
		a.mu.Unlock()
		if count == 0 {
			return
		}
		stop := context.AfterFunc(s.ctx, func() { raw.Close() })
		defer stop()
		if count == promptSameInterface {
			send(c, packet{Op: promptSingleOp})
			return
		}
		if send(c, packet{Op: promptLinkOp}) != nil || !a.serveExpertStream(c, s, count) {
			a.end(s, "Prompt connection lost. Memory released.")
		}
	case "probe", "probe4", "data":
		s := a.in
		if !a.live(s) || !s.allowsLink(link) || s.State != "active" || (s.worker == nil && s.compute == nil && !s.pendingVulkan()) || p.Id != s.wire || s.Fingerprint != pin || s.attached {
			a.mu.Unlock()
			return
		}
		if p.Op == "probe" || p.Op == "probe4" {
			if s.attempts >= 16 {
				a.mu.Unlock()
				return
			}
			s.attempts++
			a.mu.Unlock()
			stop := context.AfterFunc(s.ctx, func() { raw.Close() })
			defer stop()
			if p.Op == "probe4" {
				serveProbe4(c)
			} else {
				serveProbe(c)
			}
			return
		}
		s.attached = true
		s.Route = link
		s.Reason = "Verified data connection on this link."
		answer := packet{Op: "data"}
		if p == (packet{Op: "data", Id: s.wire, Run: a.run, Revision: promptLinkOp}) && a.promptEligibleLocked(s) {
			s.promptLinks = &promptLinks{}
			answer.Revision = promptLinkOp
		}
		a.changed()
		a.mu.Unlock()
		stop := context.AfterFunc(s.ctx, func() { raw.Close() })
		defer stop()
		if send(c, answer) == nil {
			switch s.Workload {
			case "qwen", "stage", "catalog":
				a.serveExperts(c, s)
			case "moe":
				a.serveCompute(c, s)
			case "", "blocks":
				a.forward(c, s)
			}
		}
		a.end(s, "Data connection lost. Memory released.")
	default:
		a.mu.Unlock()
	}
}

func (a *agent) startReviewLocked(routes []route, request command) {
	ctx, stop := context.WithCancel(context.Background())
	a.connecting = stop
	a.notice = "Checking peer identities on selected links…"
	go func() {
		defer stop()
		var verified []route
		var wireTrust, wireCaller, trustedThere bool
		var pin string
		// At most one usable address per interface. A discovery hint is never
		// enough to merge two devices with different certificates.
		type answer struct {
			r                        route
			fp                       string
			wireTrust                bool
			wireCaller, trustedThere bool
		}
		ch := make(chan answer, len(routes))
		for _, r := range routes {
			go func() {
				result := answer{r: r}
				defer func() { ch <- result }()
				c, fp, e := a.connect(ctx, r, "")
				if e != nil {
					return
				}
				defer c.Close()
				stop := context.AfterFunc(ctx, func() { c.NetConn().Close() })
				defer stop()
				if send(c, packet{Op: "identify", Run: r.run, Id: trustCapability, Revision: callerCapability}) != nil {
					return
				}
				p, e := receive(c)
				if e == nil && p.Op == "identity" && validID(p.Run, 32) && (r.run == "" || p.Run == r.run) {
					result.r.run = p.Run
					result.fp = fp
					result.wireTrust = p.Id == trustCapability
					result.wireCaller = result.wireTrust && p.Revision == callerCapability
					result.trustedThere = result.wireCaller && p.Trusted
				}
			}()
		}
		conflict := false
		for range routes {
			r := <-ch
			if r.fp == "" {
				continue
			}
			if pin != "" && pin != r.fp {
				conflict = true
			}
			pin = r.fp
			if len(verified) == 0 {
				wireTrust = r.wireTrust
				wireCaller, trustedThere = r.wireCaller, r.trustedThere
			}
			if !slices.ContainsFunc(verified, func(v route) bool { return v.link == r.r.link }) {
				verified = append(verified, r.r)
			}
		}
		a.mu.Lock()
		defer a.mu.Unlock()
		if ctx.Err() != nil {
			return
		}
		a.connecting = nil
		defer a.changed()
		if conflict {
			a.notice = "Different identities on these routes. Select one link and verify both screens."
			return
		}
		if len(verified) == 0 || a.deniedLocked(pin) {
			a.notice = "No eligible Ramo peer responded. Check the link, port and version."
			if a.sdkLinks != nil {
				a.notice = "No eligible paired provider responded. Pair the device in Ramo and check the selected network."
			}
			return
		}
		for _, open := range a.out {
			if open.Fingerprint == pin {
				a.notice = "This provider already has a request or lease."
				return
			}
		}
		s := a.newSession(pin, verified[0].link, request.Mib, request.Seconds)
		s.RequestID = request.Id
		s.wireCaller, s.Caller = wireCaller, a.caller
		s.Reconnect = (a.sdkLinks == nil || request.Reconnect) && a.reconnectLocked(s, trustedThere)
		s.wireTrust, s.RequestedUnlimited = wireTrust, request.Unlimited
		s.Workload, s.Adaptive, s.Peer = request.Workload, request.Adaptive, verified[0].run
		s.wire = randomID()
		s.routes = verified
		s.State = "verify"
		a.out = append(a.out, s)
		a.notice = ""
	}()
}

func (a *agent) request(s *session) {
	r := s.routes[0]
	c, _, e := a.connect(s.ctx, r, s.Fingerprint)
	if e != nil {
		a.end(s, "Could not verify this peer again.")
		return
	}
	defer c.NetConn().Close()
	if s.ctx.Err() != nil {
		return
	}
	req := s.terms("request")
	req.Id = s.wire
	req.Run = r.run
	if send(c, req) != nil {
		a.end(s, "Could not send this request.")
		return
	}
	a.control(c, s, false)
}

// A separate control socket keeps expiry, decline and revocation independent
// of bulk transfer backpressure. Every transition belongs to one TLS session.
func (a *agent) control(c *tls.Conn, s *session, provider bool) {
	done := make(chan struct{})
	go func() {
		defer close(done)
		defer c.NetConn().Close()
		beat := time.NewTicker(2 * time.Second)
		defer beat.Stop()
		for {
			var p packet
			select {
			case <-s.ctx.Done():
				// Cancellation publishes the provider's final, immutable code.
				p.Op = "closed"
				if provider && s.wholeFailure != 0 {
					p.Id, p.QwenFailure, p.QwenMismatchAt = s.wire, s.wholeFailure, s.wholeMismatchAt
				}
				send(c, p)
				return
			case <-beat.C:
				p.Op = "ping"
			case p = <-s.send:
			}
			if send(c, p) != nil {
				return
			}
		}
	}()
	reason := "Control connection lost. Access ended."
	for {
		p, e := receive(c)
		if e != nil {
			break
		}
		if p.Op == "ping" {
			continue
		}
		if p.Op == "busy" {
			reason = "Peer busy. Try again later."
			break
		}
		if p.Op == "capacity" && !provider && s.wireCaller {
			reason = "Trusted access is still saved. The request exceeds the provider's limit or available memory."
			break
		}
		if p.Op == "closed" {
			reason = "The other peer declined or stopped sharing."
			if !provider && p.QwenFailure != 0 {
				a.mu.Lock()
				if notice := a.wholeCloseNoticeLocked(s, p); notice != "" {
					reason = notice
				}
				a.mu.Unlock()
			}
			break
		}
		if !a.transition(s, p, provider) {
			reason = "Session expired or unexpected response."
			break
		}
	}
	a.end(s, reason)
	<-done
}

// The provider starts the lease when it receives accept, before starting
// the worker. Use the send time locally so readiness never adds time back.
func (s *session) acceptOfferLocked() {
	now := time.Now()
	s.accepted = true
	s.State = "waiting"
	if !s.Unlimited {
		s.leaseEnd = now.Add(time.Duration(s.Seconds) * time.Second)
	}
	s.deadline = minTime(s.leaseEnd, now.Add(reviewTime))
	s.send <- s.terms("accept")
}

func (a *agent) transition(s *session, p packet, provider bool) bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	defer a.changed()
	if !a.live(s) || s.State != "waiting" || !validTerms(p.Mib, p.Seconds) || !p.validWorkload() || p.Workload != s.Workload || p.Adaptive != s.Adaptive {
		return false
	}
	if p.Caller != "" || p.TrustV1 || (!s.wireTrust && (p.Trusted || p.Unlimited)) ||
		(p.Unlimited && (!s.RequestedUnlimited || !p.Trusted)) {
		return false
	}
	if (provider || p.Op == "ready") && (p.Unlimited != s.Unlimited || p.Trusted != (s.wireTrust && s.Trusted)) {
		return false
	}
	if provider {
		if p.Op != "accept" || s.accepted || p.Mib != s.Mib || p.Seconds != s.Seconds || !a.admitLocked(s) {
			return false
		}
		a.evictCoderLocked()
		// Idle workers have no claim on a new grant. Retain at most the
		// matching caller's eligible workers while the model is selected.
		for _, idle := range slices.Clone(a.idle) {
			if !s.catalogApproved || idle.key.pin != s.Fingerprint || len(a.idle)*largeBudgetMiB > s.Mib {
				a.evictLocked(idle)
			}
		}
		s.accepted = true
		if s.Unlimited {
			s.deadline = time.Time{}
		} else {
			s.deadline = time.Now().Add(time.Duration(s.Seconds) * time.Second)
		}
		if s.vulkan {
			if !s.pendingVulkan() || !a.vulkanReadyLocked() {
				return false
			}
			a.providerReadyLocked(s)
			return true
		}
		if mlxWorkload(s.Workload) {
			// Keep reading the control channel during MLX and Metal startup.
			// A lost connection or a local revocation cancels the child immediately.
			go a.startExperts(s)
			return true
		}
		a.mu.Unlock()
		ok := false
		if s.Workload == "moe" {
			ok = a.startCompute(s)
		} else {
			ok = a.launch(s) != nil
		}
		a.mu.Lock()
		if !ok || !a.live(s) {
			a.endLocked(s, "Worker unavailable. No memory granted.")
			return false
		}
		a.providerReadyLocked(s)
		return true
	}
	switch p.Op {
	case "offer":
		if s.clusterBorrow && (!p.Trusted || !p.Unlimited || p.Mib != s.Mib || p.Seconds != s.Seconds || !a.trustsLocked(s.Fingerprint) || !a.inClusterLocked(s.Fingerprint)) {
			return false
		}
		if s.accepted || p.Mib > s.Mib || p.Seconds > s.Seconds {
			return false
		}
		s.Unlimited, s.Trusted = p.Unlimited, p.Trusted
		if p.Mib != s.Mib || p.Seconds != s.Seconds {
			s.Mib, s.Seconds = p.Mib, p.Seconds
			s.State = "offer"
			return true
		}
		s.acceptOfferLocked()
	case "ready":
		if !s.accepted || s.leaseEnd.IsZero() != s.Unlimited || p.Mib != s.Mib || p.Seconds != s.Seconds {
			return false
		}
		s.State = "active"
		if s.batch != "" && !slices.ContainsFunc(a.out, func(x *session) bool { return x.batch == s.batch && x.State != "active" }) {
			batch := s.batch
			for _, p := range a.out {
				if p.batch == batch {
					p.batch = ""
				}
			}
		}
		s.deadline = s.leaseEnd
		a.rememberLocked(s)
		go a.fetchProfile(s)
	default:
		return false
	}
	return true
}

func (a *agent) providerReadyLocked(s *session) {
	if !a.admitLocked(s) {
		a.endLocked(s, "Access or available memory changed. No grant activated.")
		return
	}
	s.State = "active"
	a.rememberLocked(s)
	if !a.live(s) {
		return
	}
	s.send <- s.terms("ready")
}
