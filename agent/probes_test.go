package main

import (
	"context"
	"crypto/tls"
	"fmt"
	"io"
	"net"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestProbeStatistics(t *testing.T) {
	if samples != [...]int{1, 1, 1, 1, 256 << 10} {
		t.Fatal("legacy wire sequence changed")
	}
	var total int
	for _, n := range samples4 {
		total += n
	}
	if len(samples4) != 25 || total != 788128 {
		t.Fatal("unexpected probe size")
	}
	var rtts []time.Duration
	for n := 21; n >= 1; n-- {
		rtts = append(rtts, time.Duration(n)*time.Millisecond)
	}
	first := summarizeProbe(route{link: "one"}, rtts, []time.Duration{time.Second, time.Millisecond, 5 * time.Millisecond})
	if first.delay != 11*time.Millisecond || first.jitter != 9*time.Millisecond || first.speed != 100 || first.count != 21 {
		t.Fatal("incorrect RTT median, p95 spread or bulk median", first)
	}
	second := first
	second.route.link = "two"
	for _, kind := range []string{"moe", "blocks", ""} {
		if !first.betterThan(second, kind) || second.betterThan(first, kind) {
			t.Fatal("nondeterministic tie break")
		}
	}
}

// Simulate only the provider's probe negotiation, using real pinned TLS on
// loopback. Several virtual interface names can share this one listener.
func probeFixture(t *testing.T, n int, handle func(net.Conn, string)) (*agent, *session) {
	t.Helper()
	server := loadRecord(generate())
	a := newAgent(loadRecord(generate()), "")
	l, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	target := l.Addr().(*net.TCPAddr).AddrPort()
	s := a.newSession(server.fingerprint, "link00", 1, 60)
	s.State, s.wire = "active", randomID()
	for i := n - 1; i >= 0; i-- {
		s.routes = append(s.routes, route{
			link: fmt.Sprintf("link%02d", i), scope: s.ctx, source: target.Addr(), target: target,
		})
	}
	a.out = []*session{s}
	var workers sync.WaitGroup
	workers.Go(func() {
		for {
			raw, err := l.Accept()
			if err != nil {
				return
			}
			workers.Go(func() {
				defer raw.Close()
				raw.SetDeadline(time.Now().Add(probeWindow))
				c := tls.Server(raw, server.config(true, a.me.fingerprint))
				p, err := receive(c)
				if err == nil && p.Id == s.wire {
					handle(c, p.Op)
				}
			})
		}
	})
	t.Cleanup(func() {
		a.action(command{Op: "reset"})
		l.Close()
		workers.Wait()
	})
	return a, s
}

func TestProbeLegacyFallback(t *testing.T) {
	seen := make(chan string, 8)
	a, s := probeFixture(t, 1, func(c net.Conn, op string) {
		seen <- op
		switch op {
		case "probe4":
			return // A legacy provider closes on an unknown opcode.
		case "probe":
			serveProbe(c)
		case "data":
			send(c, packet{Op: "data"})
		}
	})
	s.State = "verify"
	if c, _, _ := a.openData(s); c != nil || len(seen) != 0 {
		t.Fatal("probing before approval")
	}
	s.State = "active"
	c, _, _ := a.openData(s)
	if c == nil {
		t.Fatal("legacy provider failed")
	}
	c.Close()
	if c, _, _ := a.openData(s); c != nil {
		t.Fatal("second attachment succeeded")
	}
	var got []string
	for len(seen) > 0 {
		got = append(got, <-seen)
	}
	if !slices.Equal(got, []string{"probe4", "probe", "data"}) || len(s.Metrics) != 1 ||
		!s.Metrics[0].Selected || s.Metrics[0].Samples != 3 {
		t.Fatal("unexpected legacy exchange", got, s.Metrics)
	}
}

func TestProbeInvalidEchoStops(t *testing.T) {
	var attempts atomic.Int32
	a, s := probeFixture(t, 1, func(c net.Conn, op string) {
		attempts.Add(1)
		if op != "probe4" {
			return
		}
		c.Write([]byte{probeReady})
		buf := make([]byte, chunk)
		for i, n := range samples4 {
			if _, err := io.ReadFull(c, buf[:n]); err != nil {
				return
			}
			if i == len(samples4)-1 {
				buf[n-1] ^= 1
			}
			c.Write(buf[:n])
		}
	})
	if c, _, _ := a.openData(s); c != nil || len(s.Metrics) != 0 || attempts.Load() != 1 {
		t.Fatal("bad echo accepted or retried")
	}
}

func TestProbeConcurrentBoundAndRetiredLink(t *testing.T) {
	var seen atomic.Int32
	ready := make(chan struct{})
	a, s := probeFixture(t, maxProbeRoutes+2, func(c net.Conn, op string) {
		switch op {
		case "probe4":
			if seen.Add(1) == probeConcurrency {
				close(ready)
			}
			// A serial implementation could never pass this barrier.
			select {
			case <-ready:
				serveProbe4(c)
			case <-time.After(2 * time.Second):
			}
		case "data":
			send(c, packet{Op: "data"})
		}
	})
	off, cancel := context.WithCancel(s.ctx)
	cancel()
	s.routes[len(s.routes)-1].scope = off
	s.routes = append(s.routes, s.routes[1])
	c, _, selected := a.openData(s)
	if c == nil {
		t.Fatal("no data channel")
	}
	c.Close()
	metrics := a.snapshot().Outgoing.Metrics
	if len(metrics) != maxProbeRoutes || seen.Load() != maxProbeRoutes {
		t.Fatal("incorrect route count", len(metrics), seen.Load())
	}
	chosen := 0
	for i, m := range metrics {
		if m.Link != fmt.Sprintf("link%02d", i+1) || m.Samples != 21 || m.P95MS < m.RTTMS ||
			m.RTTMS <= 0 || m.Speed <= 0 || m.Selected != (m.Link == selected.link) {
			t.Fatal("invalid metric", m)
		}
		if m.Selected {
			chosen++
		}
	}
	if chosen != 1 {
		t.Fatal("no unique selected route")
	}
}

func TestProbeAfterApprovalAndBeforePayload(t *testing.T) {
	a, b := testAgent(t), testAgent(t)
	id := connectWork(t, a, b, provide(t, b), "blocks", 1, 1, false)
	b.mu.Lock()
	before := b.in.attempts
	b.mu.Unlock()
	if before != 0 || len(a.snapshot().Outgoing.Metrics) != 0 {
		t.Fatal("unrequested probe")
	}
	invoke(t, a, query{command: command{Op: "allocate", Id: id}, Size: 1})
	view := a.snapshot().Outgoing
	b.mu.Lock()
	after := b.in.attempts
	b.mu.Unlock()
	if after != 1 || len(view.Metrics) != 1 || !view.Metrics[0].Selected || view.Metrics[0].Samples != 21 {
		t.Fatal("missing approved link measurements", view.Metrics, after)
	}
}
