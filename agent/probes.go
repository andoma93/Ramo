package main

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net"
	"slices"
	"time"
)

var samples = [...]int{1, 1, 1, 1, chunk}

func serveProbe(c net.Conn) {
	c.SetDeadline(time.Now().Add(4 * time.Second))
	b := make([]byte, chunk)
	for _, n := range samples {
		if _, e := io.ReadFull(c, b[:n]); e != nil {
			return
		}
		if _, e := c.Write(b[:n]); e != nil {
			return
		}
	}
}

type score struct {
	route         route
	delay, jitter time.Duration
	speed         float64
}

func (a *agent) measure(s *session, r route) *score {
	c, _, e := a.connect(s.ctx, r, s.Fingerprint)
	if e != nil {
		return nil
	}
	defer c.Close()
	stop := context.AfterFunc(r.scope, func() { c.NetConn().Close() })
	defer stop()
	if send(c, packet{Op: "probe", Id: s.wire, Run: r.run}) != nil {
		return nil
	}
	c.SetDeadline(time.Now().Add(4 * time.Second))
	data := bytes.Repeat([]byte{0x5a}, chunk)
	returned := make([]byte, chunk)
	low, high := time.Hour, time.Duration(0)
	var m score
	m.route = r
	for i, n := range samples {
		start := time.Now()
		if _, e := c.Write(data[:n]); e != nil {
			return nil
		}
		if _, e := io.ReadFull(c, returned[:n]); e != nil || !bytes.Equal(data[:n], returned[:n]) {
			return nil
		}
		elapsed := time.Since(start)
		if i == 0 {
			continue
		}
		if n == chunk {
			m.speed = float64(2*n) / MiB / elapsed.Seconds()
			continue
		}
		low = min(elapsed, low)
		high = max(elapsed, high)
		m.delay += elapsed
	}
	m.delay /= 3
	m.jitter = high - low
	return &m
}

// Small inference calls wait on each round trip. Penalize variable delay
// by adding the measured spread. Large memory transfers favor bandwidth.
func (m score) betterThan(other score, workload string) bool {
	left, right := m.delay+m.jitter, other.delay+other.jitter
	if workload == "moe" && left != right {
		return left < right
	}
	if m.speed != other.speed {
		return m.speed > other.speed
	}
	return left < right
}

func (a *agent) openData(s *session) (net.Conn, string, route) {
	var scores []score
	for _, r := range s.routes {
		if s.ctx.Err() != nil {
			return nil, "", route{}
		}
		if m := a.measure(s, r); m != nil {
			scores = append(scores, *m)
		}
	}
	// A faster link can disappear while a slower one is being measured.
	scores = slices.DeleteFunc(scores, func(m score) bool { return m.route.scope.Err() != nil })
	if len(scores) == 0 {
		return nil, "", route{}
	}
	best := scores[0]
	for _, m := range scores[1:] {
		if m.betterThan(best, s.Workload) {
			best = m
		}
	}
	r := best.route
	c, _, e := a.connect(s.ctx, r, s.Fingerprint)
	if e != nil {
		return nil, "", route{}
	}
	stop := context.AfterFunc(r.scope, func() { c.NetConn().Close() })
	defer stop()
	if send(c, packet{Op: "data", Id: s.wire, Run: r.run}) != nil {
		c.Close()
		return nil, "", route{}
	}
	p, e := receive(c)
	if e != nil || p.Op != "data" || r.scope.Err() != nil {
		c.Close()
		return nil, "", route{}
	}
	reason := "Only measured link"
	if len(scores) > 1 {
		reason = fmt.Sprintf("Highest throughput of %d links", len(scores))
		if s.Workload == "moe" {
			reason = fmt.Sprintf("Lowest RTT plus spread of %d links", len(scores))
		}
	}
	reason += fmt.Sprintf(" · %.1f MiB/s probe · %.2f ms RTT · %.2f ms spread", best.speed, float64(best.delay)/1e6, float64(best.jitter)/1e6)
	return c, reason, r
}
