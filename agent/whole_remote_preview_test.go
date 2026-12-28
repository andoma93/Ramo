package main

// Test-only Qwen operation. It uses ephemeral identities and TLS over net.Pipe.
// No listener, discovery entry, remembered rule or desktop command can reach it.

import (
	"context"
	"crypto/sha256"
	"crypto/tls"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net"
	"sync/atomic"
	"time"
)

var errWholeRemote = errors.New("whole request declined or interrupted")

// The provider approves metadata only. Both computers have the same fixed
// checkpoint. No path, model file, executable or memory size comes off the wire.
type wholeRemoteTerms struct {
	Grant, Requester, Provider, Revision string
	MiB, Output                          int
	Lengths                              [4]int
}

func (t wholeRemoteTerms) valid() bool {
	if !validID(t.Grant, 32) || !validID(t.Requester, 64) || !validID(t.Provider, 64) ||
		t.Requester == t.Provider || t.Revision != shapes[1].asset().Revision ||
		t.MiB != wholeBudgetMiB || t.Output < 1 || t.Output > 32 || t.Lengths[0] == 0 {
		return false
	}
	for i, n := range t.Lengths {
		if n < 0 || n > 64 || (i > 0 && n > 0 && t.Lengths[i-1] == 0) {
			return false
		}
	}
	return true
}

// Neither ordinary computer trust nor a bank grant constitutes permission to
// share text. A permit expires unused, is claimed once, and can be revoked
// during the handshake, verification, inference or reply.
type wholeRemotePermit struct {
	terms    wholeRemoteTerms
	provider bool
	prompt   [sha256.Size]byte
	ctx      context.Context
	revoke   context.CancelFunc
	claimed  atomic.Bool
}

func (t wholeRemoteTerms) approveProvider(ctx context.Context, availableMiB int, allowOneRequest bool) *wholeRemotePermit {
	if !allowOneRequest || !t.valid() || availableMiB < t.MiB || ctx.Err() != nil {
		return nil
	}
	life, revoke := context.WithTimeout(ctx, 3*time.Minute)
	return &wholeRemotePermit{terms: t, provider: true, ctx: life, revoke: revoke}
}

func (t wholeRemoteTerms) encode(g wholeGroup) ([]byte, error) {
	if !t.valid() || g.Output != t.Output || validateWholeGroups([]wholeGroup{g}) != nil {
		return nil, errWholeRemote
	}
	var lengths [4]int
	frame := make([]byte, 0, 4*64*4)
	for i, row := range g.Prompts {
		lengths[i] = len(row)
		for _, token := range row {
			frame = binary.BigEndian.AppendUint32(frame, token)
		}
	}
	if lengths != t.Lengths {
		return nil, errWholeRemote
	}
	return frame, nil
}

func (t wholeRemoteTerms) approveSharing(ctx context.Context, g wholeGroup, sharePromptsOnce bool) *wholeRemotePermit {
	if !sharePromptsOnce || ctx.Err() != nil {
		return nil
	}
	frame, err := t.encode(g)
	if err != nil {
		return nil
	}
	life, revoke := context.WithTimeout(ctx, 3*time.Minute)
	return &wholeRemotePermit{terms: t, prompt: sha256.Sum256(frame), ctx: life, revoke: revoke}
}

func (p *wholeRemotePermit) use(raw net.Conn, me *identity, server bool, work func(*tls.Conn) error) error {
	defer raw.Close()
	if p == nil || p.provider != server || !p.claimed.CompareAndSwap(false, true) {
		return errWholeRemote
	}
	defer p.revoke()
	own, peer := p.terms.Requester, p.terms.Provider
	if server {
		own, peer = peer, own
	}
	if p.ctx.Err() != nil || me.fingerprint != own || !p.terms.valid() {
		return errWholeRemote
	}
	stop := context.AfterFunc(p.ctx, func() { raw.Close() })
	defer stop()
	wrap := tls.Client
	if server {
		wrap = tls.Server
	}
	cfg := me.config(server, peer)
	verify := cfg.VerifyConnection
	cfg.VerifyConnection = func(state tls.ConnectionState) error {
		err := verify(state)
		if err != nil {
			// A TLS alert can block on a synchronous pipe if the other
			// handshake is also writing. Close immediately on rejection.
			raw.Close()
		}
		return err
	}
	c := wrap(raw, cfg)
	if c.SetDeadline(time.Now().Add(3*time.Second)) != nil || c.HandshakeContext(p.ctx) != nil {
		return errWholeRemote
	}
	// Confirm an identical fixed-size grant header before sending any tokens.
	// Only the ID and agreed metadata participate. The prompt hash stays local.
	fields, _ := json.Marshal(p.terms)
	tag := sha256.Sum256(append([]byte("whole-qwen-preview-v1"), fields...))
	var received [sha256.Size]byte
	// Read the provider's acceptance first. A TLS client can finish its own
	// handshake before the provider has accepted its certificate.
	if !server {
		if _, err := io.ReadFull(c, received[:]); err != nil || received != tag {
			return errWholeRemote
		}
	}
	if _, err := c.Write(tag[:]); err != nil {
		return errWholeRemote
	}
	if server {
		if _, err := io.ReadFull(c, received[:]); err != nil || received != tag {
			return errWholeRemote
		}
	}
	if p.ctx.Err() != nil || c.SetDeadline(time.Time{}) != nil {
		return errWholeRemote
	}
	return work(c)
}

type wholeRemoteRunner func(context.Context, []wholeGroup) ([]wholeResult, error)

func (p *wholeRemotePermit) serve(c *tls.Conn, run wholeRemoteRunner) error {
	g := wholeGroup{Output: p.terms.Output}
	for _, n := range p.terms.Lengths {
		if n == 0 {
			break
		}
		row := make([]uint32, n)
		if binary.Read(c, binary.BigEndian, row) != nil {
			return errWholeRemote
		}
		g.Prompts = append(g.Prompts, row)
	}
	groups := []wholeGroup{g}
	if validateWholeGroups(groups) != nil || p.ctx.Err() != nil {
		return errWholeRemote
	}
	// There is no second frame. A disconnect or extra input interrupts the
	// worker while it is running. Join the reader before releasing the grant.
	ctx, interrupt := context.WithCancel(p.ctx)
	done := make(chan struct{})
	go func() {
		var extra [1]byte
		_, _ = c.Read(extra[:])
		interrupt()
		close(done)
	}()
	defer func() {
		c.NetConn().Close()
		<-done
		interrupt()
	}()
	result, err := run(ctx, groups)
	if err != nil || ctx.Err() != nil || len(result) != 1 {
		return errWholeRemote
	}
	r := result[0]
	if r.PeakBytes == 0 || r.PeakBytes > uint64(p.terms.MiB)<<20 || r.KVBytes > r.PeakBytes ||
		len(r.Tokens) != len(g.Prompts) {
		return errWholeRemote
	}
	reply := make([]byte, 0, len(g.Prompts)*g.Output*4)
	for _, row := range r.Tokens {
		if len(row) != g.Output {
			return errWholeRemote
		}
		for _, token := range row {
			if token >= wholeVocab {
				return errWholeRemote
			}
			reply = binary.BigEndian.AppendUint32(reply, token)
		}
	}
	if ctx.Err() != nil {
		return errWholeRemote
	}
	_, err = c.Write(reply)
	return err
}

// Both identities and both local decisions are explicit. The only transport
// this harness creates is an in-memory pipe. Return after provider cleanup.
func wholeRemoteOnce(sender, provider *identity, share, grant *wholeRemotePermit, g wholeGroup, run wholeRemoteRunner) ([][]uint32, error) {
	a, b := net.Pipe()
	done := make(chan error, 1)
	go func() {
		done <- grant.use(b, provider, true, func(c *tls.Conn) error { return grant.serve(c, run) })
	}()
	var rows [][]uint32
	err := share.use(a, sender, false, func(c *tls.Conn) error {
		frame, err := share.terms.encode(g)
		if err != nil || sha256.Sum256(frame) != share.prompt || share.ctx.Err() != nil {
			return errWholeRemote
		}
		if _, err = c.Write(frame); err != nil {
			return err
		}
		for range g.Prompts {
			row := make([]uint32, g.Output)
			if binary.Read(c, binary.BigEndian, row) != nil {
				return errWholeRemote
			}
			for _, token := range row {
				if token >= wholeVocab {
					return errWholeRemote
				}
			}
			rows = append(rows, row)
		}
		return share.ctx.Err()
	})
	if serverErr := <-done; err != nil || serverErr != nil {
		return nil, errWholeRemote
	}
	return rows, nil
}
