package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net"
	"slices"
	"strings"
	"time"
	"unicode/utf8"
)

// Each conversation uses one fresh, mutually authenticated Ramo connection.
// Only a peer advertising this exact profile can receive text. No endpoints,
// model paths, sampling options or tools travel with a request.
const (
	coderCapability     = "qwen-coder-v1"
	coderFourCapability = "qwen-coder-4-v1"
	coderTimeout        = 5 * time.Minute
	coderInputFrame     = 16 << 10
	coderReplyFrame     = 100 << 10 // Up to six JSON bytes per UTF-8 byte.
)

type coderSubmission struct {
	ID    string         `json:"id"`
	Turns []openCodeTurn `json:"turns"`
	Limit int            `json:"limit"`
}

func coderHello(run string) packet {
	return packet{Op: coderCapability, Run: run, Caller: "desktop", Revision: coderModel}
}

func coderReady(run, id string) packet {
	return packet{Op: "coderReady", Run: run, Id: id, Revision: coderModel}
}

func validCoderReply(answer coderAnswer, limit int) bool {
	return limit > 0 && limit <= coderMaxReply && answer.PromptTokens >= 1 && answer.PromptTokens <= coderMaxPrompt &&
		answer.CompletionTokens >= 1 && answer.CompletionTokens <= limit &&
		(answer.Finish == "stop" || answer.Finish == "length" && answer.CompletionTokens == limit) &&
		len(answer.Text) <= 16384 && utf8.ValidString(answer.Text) && strings.TrimSpace(answer.Text) != ""
}

func writeCoderFrame(c net.Conn, value any, bound int) error {
	body, err := json.Marshal(value)
	if err != nil || len(body) > bound {
		return errProtocol
	}
	c.SetWriteDeadline(time.Now().Add(timeout))
	n, err := c.Write(append(binary.BigEndian.AppendUint32(nil, uint32(len(body))), body...))
	if err != nil || n != 4+len(body) {
		return errUnavailable
	}
	return nil
}

func readCoderFrame(c net.Conn, value any, bound int, wait time.Duration) error {
	c.SetReadDeadline(time.Now().Add(wait))
	var header [4]byte
	if _, err := io.ReadFull(c, header[:]); err != nil {
		return errUnavailable
	}
	n := binary.BigEndian.Uint32(header[:])
	if n == 0 || n > uint32(bound) {
		return errProtocol
	}
	body := make([]byte, n)
	if _, err := io.ReadFull(c, body); err != nil {
		return errUnavailable
	}
	if strictJSON(body, value) != nil {
		return errProtocol
	}
	// The versioned wire format has exactly one encoding. Reject duplicate
	// fields, invalid Unicode and implicit scalar conversions as well.
	encoded, err := json.Marshal(value)
	if err != nil || !bytes.Equal(encoded, body) {
		return errProtocol
	}
	return nil
}

func (a *agent) coderProviderLocked(scope context.Context, link, pin string) bool {
	n := a.links[link]
	return scope.Err() == nil && a.offer && a.enabled[link] && n != nil && n.ctx == scope &&
		a.settingsReadyLocked() && a.trustsLocked(pin) && !a.remoteRestartReadyLocked()
}

func (a *agent) serveCoder(scope context.Context, conn net.Conn, link, pin string) {
	a.mu.Lock()
	job := a.reserveProvidedCoderLocked(scope, pin, link)
	a.mu.Unlock()
	if job == nil {
		return
	}
	defer job.releaseProvided()
	serveCoderJob(job.batch.ctx, conn, a.run, job.allowed, job.generate)
}

func serveCoderJob(scope context.Context, c net.Conn, run string, allowed func() bool,
	execute func(context.Context, []openCodeTurn, int) (coderAnswer, error)) {
	challenge := coderReady(run, randomID())
	if !allowed() || send(c, challenge) != nil {
		return
	}
	var job coderSubmission
	if readCoderFrame(c, &job, coderInputFrame, timeout) != nil || job.ID != challenge.Id ||
		job.Limit < 1 || job.Limit > coderMaxReply || !validCoderTurns(job.Turns) || !allowed() {
		return
	}
	ctx, cancel := context.WithTimeout(scope, coderTimeout)
	defer cancel()
	// No second submission is legal. A closed socket, read timeout or
	// extra byte cancels this job even when the GPU is still running.
	c.SetReadDeadline(time.Now().Add(coderTimeout))
	go func() {
		var extra [1]byte
		c.Read(extra[:])
		cancel()
	}()
	answer, err := execute(ctx, job.Turns, job.Limit)
	if ctx.Err() != nil || !allowed() {
		return
	}
	if errors.Is(err, errCoderInput) {
		// A zero-value frame has exactly one meaning. No provider diagnostics
		// or application text cross the connection on input rejection.
		writeCoderFrame(c, coderAnswer{}, coderReplyFrame)
	} else if err == nil && validCoderReply(answer, job.Limit) {
		writeCoderFrame(c, answer, coderReplyFrame)
	}
}

// The second result becomes true BEFORE writing any prompt bytes. A broken
// connection from then on cannot safely be retried on another machine.
func (a *agent) remoteCoder(parent context.Context, target clusterRoute, turns []openCodeTurn, limit int) (coderAnswer, bool, error) {
	if !target.coder || !validID(target.pin, 64) || !validID(target.peer, 32) || !validCoderTurns(turns) || limit < 1 || limit > coderMaxReply {
		return coderAnswer{}, false, errProtocol
	}
	ctx, cancel := context.WithTimeout(parent, coderTimeout)
	defer cancel()
	a.mu.Lock()
	if a.cluster == nil || a.cluster.ActiveID == "" || a.openCode == nil {
		a.mu.Unlock()
		return coderAnswer{}, false, errUnavailable
	}
	bridge, group := a.openCode, a.cluster.ActiveID
	routes := a.routesLocked(command{Peer: target.peer})
	a.mu.Unlock()
	for _, r := range routes {
		allowed := func(submitting bool) bool {
			a.mu.Lock()
			defer a.mu.Unlock()
			n := a.links[r.link]
			if ctx.Err() != nil || r.run != target.peer || r.scope == nil || r.scope.Err() != nil ||
				!a.enabled[r.link] || n == nil || n.ctx != r.scope || a.openCode != bridge || !a.openCodeReadyLocked() || !a.coder.permitted("") ||
				a.cluster == nil || a.cluster.ActiveID != group || !a.inClusterLocked(target.pin) || !a.trustsLocked(target.pin) {
				return false
			}
			// A lengthy generation may outlive its discovery advertisement.
			// Never rely on stale discovery to submit a new prompt.
			live := a.cluster.online[target.pin]
			return !submitting || live.coder && live.pin == target.pin && live.peer == target.peer &&
				a.validRouteLocked(live) && slices.Contains(a.routesLocked(command{Peer: target.peer}), r)
		}
		if !allowed(true) {
			continue
		}
		c, pin, err := a.connect(ctx, r, target.pin)
		if err != nil {
			continue
		}
		defer c.NetConn().Close()
		defer context.AfterFunc(ctx, func() { c.NetConn().Close() })()
		defer context.AfterFunc(r.scope, func() { c.NetConn().Close() })()
		if pin != target.pin {
			return coderAnswer{}, false, errIdentity
		}
		return requestCoderJob(c, target.peer, turns, limit, allowed)
	}
	return coderAnswer{}, false, errUnavailable
}

func requestCoderJob(c net.Conn, run string, turns []openCodeTurn, limit int, allowed func(bool) bool) (coderAnswer, bool, error) {
	if !allowed(true) || send(c, coderHello(run)) != nil {
		return coderAnswer{}, false, errUnavailable
	}
	response, err := receive(c)
	if err != nil || !validID(response.Id, 32) || response != coderReady(run, response.Id) || !allowed(true) {
		return coderAnswer{}, false, errUnavailable
	}
	if err := writeCoderFrame(c, coderSubmission{response.Id, turns, limit}, coderInputFrame); err != nil {
		return coderAnswer{}, true, err
	}
	var answer coderAnswer
	if err := readCoderFrame(c, &answer, coderReplyFrame, coderTimeout); err != nil {
		return coderAnswer{}, true, err
	}
	if !allowed(false) {
		return coderAnswer{}, true, errUnavailable
	}
	if answer == (coderAnswer{}) {
		return coderAnswer{}, true, errCoderInput
	}
	if !validCoderReply(answer, limit) {
		return coderAnswer{}, true, errProtocol
	}
	return answer, true, nil
}
