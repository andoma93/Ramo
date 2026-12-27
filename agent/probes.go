package main

import (
	"bytes"
	"fmt"
	"io"
	"net"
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
func (a *agent) openData(s *session) (net.Conn, string, string) {
	var best *score
	tested := 0
	for _, r := range s.routes {
		if s.ctx.Err() != nil {
			return nil, "", ""
		}
		m := a.measure(s, r)
		if m == nil {
			continue
		}
		tested++
		if best == nil || m.speed > best.speed {
			best = m
		}
	}
	if best == nil {
		return nil, "", ""
	}
	r := best.route
	c, _, e := a.connect(s.ctx, r, s.Fingerprint)
	if e != nil {
		return nil, "", ""
	}
	if send(c, packet{Op: "data", Id: s.wire, Run: r.run}) != nil {
		c.Close()
		return nil, "", ""
	}
	p, e := receive(c)
	if e != nil || p.Op != "data" {
		c.Close()
		return nil, "", ""
	}
	reason := "Only measured link"
	if tested > 1 {
		reason = fmt.Sprintf("Fastest of %d links", tested)
	}
	reason += fmt.Sprintf(" · %.1f MiB/s probe · %.2f ms RTT · %.2f ms spread", best.speed, float64(best.delay)/1e6, float64(best.jitter)/1e6)
	return c, reason, r.link
}
