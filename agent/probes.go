package main

import (
	"bytes"
	"context"
	"crypto/tls"
	"errors"
	"fmt"
	"io"
	"net"
	"slices"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	probeReady       = 0x04
	probeWindow      = 4 * time.Second
	probeBudget      = 6 * time.Second
	probeConcurrency = 4
	maxProbeRoutes   = 16
)

// The original v3 sequence is immutable on the wire. The optional probe4
// exchange starts with a readiness byte, then one warm-up, 21 timed round
// trips and three bulk echoes. No sizes come from the peer.
var samples = [...]int{1, 1, 1, 1, chunk}
var samples4 = [...]int{
	1024,
	32, 32, 32, 32, 32, 32, 32,
	32, 32, 32, 32, 32, 32, 32,
	32, 32, 32, 32, 32, 32, 32,
	chunk, chunk, chunk,
}

func serveProbe(c net.Conn)  { echoSamples(c, samples[:], false) }
func serveProbe4(c net.Conn) { echoSamples(c, samples4[:], true) }

func echoSamples(c net.Conn, sizes []int, ready bool) {
	if c.SetDeadline(time.Now().Add(probeWindow)) != nil {
		return
	}
	if ready {
		if _, err := c.Write([]byte{probeReady}); err != nil {
			return
		}
	}
	buf := make([]byte, chunk)
	for _, n := range sizes {
		if _, err := io.ReadFull(c, buf[:n]); err != nil {
			return
		}
		if _, err := c.Write(buf[:n]); err != nil {
			return
		}
	}
}

type linkMetric struct {
	Link     string  `json:"link"`
	RTTMS    float64 `json:"rttMs"`
	P95MS    float64 `json:"p95Ms"`
	Speed    float64 `json:"mibPerSec"`
	Samples  int     `json:"samples"`
	Selected bool    `json:"selected"`
}

type score struct {
	route         route
	delay, jitter time.Duration
	speed         float64
	count         int
}

// Both sample sets have odd lengths. Use nearest-rank p95 and report the
// median two-way application payload rate, excluding TLS setup and validation.
func summarizeProbe(r route, rtts, bulk []time.Duration) score {
	slices.Sort(rtts)
	slices.Sort(bulk)
	median := rtts[len(rtts)/2]
	p95 := rtts[(95*len(rtts)-1)/100]
	elapsed := bulk[len(bulk)/2]
	return score{route: r, delay: median, jitter: p95 - median, count: len(rtts),
		speed: float64(2*chunk) / MiB / elapsed.Seconds()}
}

func sampleLink(c net.Conn, r route, sizes []int) *score {
	sent := make([]byte, chunk)
	for i := range sent {
		sent[i] = byte(i % 251)
	}
	got := make([]byte, chunk)
	var rtts, bulk []time.Duration
	for i, n := range sizes {
		// Make each echo distinct, including the three large transfers.
		sent[0] = byte(i)
		start := time.Now()
		if written, err := c.Write(sent[:n]); err != nil || written != n {
			return nil
		}
		_, err := io.ReadFull(c, got[:n])
		elapsed := time.Since(start)
		if err != nil || !bytes.Equal(sent[:n], got[:n]) {
			return nil
		}
		if i == 0 {
			continue
		}
		elapsed = max(elapsed, time.Nanosecond)
		if n == chunk {
			bulk = append(bulk, elapsed)
		} else {
			rtts = append(rtts, elapsed)
		}
	}
	m := summarizeProbe(r, rtts, bulk)
	return &m
}

// Decide before writing the opcode. TCP + TLS takes roughly two round trips.
// If the 21 small echoes alone could consume a quarter of the remaining
// window, leave room for the bulk transfer by using the shorter v3 sequence.
// Setup time only selects the test. It is never reported as a measured RTT.
func fullProbeFits(setup, remaining time.Duration) bool {
	const echoes = 21
	return remaining > 0 && setup < remaining/(2*echoes)
}

// A v3 peer unaware of probe4 closes its connection before sending any
// response or counting a probe. Only this early close permits a fresh probe.
// Never retry after readiness, a bad echo, a timeout or data attachment.
func (a *agent) probe(ctx context.Context, s *session, r route, modern bool) (*score, bool) {
	started := time.Now()
	c, _, err := a.connect(ctx, r, s.Fingerprint)
	if err != nil {
		return nil, false
	}
	defer c.NetConn().Close()
	closeSocket := func() { c.NetConn().Close() }
	defer context.AfterFunc(ctx, closeSocket)()
	defer context.AfterFunc(r.scope, closeSocket)()
	deadline, _ := ctx.Deadline()
	modern = modern && fullProbeFits(time.Since(started), time.Until(deadline))
	op, sizes := "probe", samples[:]
	if modern {
		op, sizes = "probe4", samples4[:]
	}
	if send(c, packet{Op: op, Id: s.wire, Run: r.run}) != nil {
		return nil, false
	}
	if c.SetDeadline(deadline) != nil {
		return nil, false
	}
	if modern {
		var marker [1]byte
		if _, err := io.ReadFull(c, marker[:]); err != nil {
			return nil, errors.Is(err, io.EOF) || errors.Is(err, syscall.ECONNRESET)
		}
		if marker[0] != probeReady {
			return nil, false
		}
	}
	return sampleLink(c, r, sizes), false
}

func (a *agent) measure(ctx context.Context, s *session, r route) *score {
	ctx, cancel := context.WithTimeout(ctx, probeWindow)
	defer cancel()
	m, legacy := a.probe(ctx, s, r, true)
	if legacy && ctx.Err() == nil && r.scope.Err() == nil {
		m, _ = a.probe(ctx, s, r, false)
	}
	return m
}

// Compute compares median + p95, penalizing bursty paths. Storage compares
// bulk speed first. Link names break exact ties independently of completion.
func (m score) betterThan(other score, workload string) bool {
	left, right := 2*m.delay+m.jitter, 2*other.delay+other.jitter
	if (workload == "moe" || mlxWorkload(workload)) && left != right {
		return left < right
	}
	if m.speed != other.speed {
		return m.speed > other.speed
	}
	if left != right {
		return left < right
	}
	return m.route.link < other.route.link
}

func (a *agent) measureRoutes(s *session) []score {
	a.mu.Lock()
	if !a.live(s) || s == a.in || (s.State != "active" && s.State != "testing") || s.data != nil || s.attached {
		a.mu.Unlock()
		return nil
	}
	// A lease has exactly one attempt to choose and attach its data channel.
	s.attached = true
	// A trusted memory/CPU lease with just one route needs a validated echo,
	// but has no competing interface to rank. Keep the full sequence available
	// for explicit stage measurements, which need 21 RTT samples for placement.
	short := s.clusterBorrow || s.promptLinks != nil ||
		s.Trusted && (s.Workload == "blocks" || s.Workload == "moe")
	routes := slices.Clone(s.routes)
	ctx, cancel := context.WithDeadline(s.ctx, minTime(s.deadline, time.Now().Add(probeBudget)))
	a.mu.Unlock()
	defer cancel()

	slices.SortFunc(routes, func(x, y route) int { return strings.Compare(x.link, y.link) })
	routes = slices.DeleteFunc(routes, func(r route) bool { return r.scope == nil || r.scope.Err() != nil })
	routes = slices.CompactFunc(routes, func(x, y route) bool { return x.link == y.link })
	routes = routes[:min(len(routes), maxProbeRoutes)]
	if short && len(routes) == 1 {
		check, stop := context.WithTimeout(ctx, probeWindow)
		defer stop()
		m, _ := a.probe(check, s, routes[0], false)
		if m == nil || m.route.scope.Err() != nil {
			return nil
		}
		return []score{*m}
	}
	results := make([]*score, len(routes))
	jobs := make(chan int, len(routes))
	for i := range routes {
		jobs <- i
	}
	close(jobs)
	var workers sync.WaitGroup
	for range min(len(routes), probeConcurrency) {
		workers.Go(func() {
			for i := range jobs {
				if ctx.Err() != nil {
					return
				}
				results[i] = a.measure(ctx, s, routes[i])
			}
		})
	}
	workers.Wait()
	var scores []score
	for _, m := range results {
		if m != nil && m.route.scope.Err() == nil {
			scores = append(scores, *m)
		}
	}
	return scores
}

func selectDataRoute(scores []score, generation bool, workload string) (score, promptLinks) {
	if generation {
		return generationRoutes(scores)
	}
	best := scores[0]
	for _, m := range scores[1:] {
		if m.betterThan(best, workload) {
			best = m
		}
	}
	return best, promptLinks{}
}

// Only a failed TCP dial can move us to another already verified path.
// No lease ID, attachment request or user payload has been sent here.
// A TLS error, cancellation or ambiguous attach fails the whole operation.
func (a *agent) dialMeasured(ctx context.Context, s *session, scores []score, generation bool) (*tls.Conn, score, promptLinks, []score) {
	dial, cancel := context.WithTimeout(ctx, probeWindow)
	defer cancel()
	for dial.Err() == nil {
		scores = slices.DeleteFunc(scores, func(m score) bool { return m.route.scope.Err() != nil })
		if len(scores) == 0 {
			break
		}
		best, candidate := selectDataRoute(scores, generation, s.Workload)
		c, _, err := a.connect(dial, best.route, s.Fingerprint)
		if err == nil {
			return c, best, candidate, scores
		}
		var op *net.OpError
		if !errors.As(err, &op) || op.Op != "dial" {
			break
		}
		scores = slices.DeleteFunc(scores, func(m score) bool { return m.route.link == best.route.link })
	}
	return nil, score{}, promptLinks{}, nil
}

func (a *agent) openData(s *session) (net.Conn, string, route) {
	scores := a.measureRoutes(s)
	if len(scores) == 0 {
		return nil, "", route{}
	}
	a.mu.Lock()
	generation := s.promptLinks != nil
	ctx, cancel := leaseContext(s.ctx, s.deadline)
	a.mu.Unlock()
	defer cancel()
	c, best, candidate, scores := a.dialMeasured(ctx, s, scores, generation)
	if c == nil {
		return nil, "", route{}
	}
	r := best.route
	closeSocket := func() { c.NetConn().Close() }
	defer context.AfterFunc(ctx, closeSocket)()
	defer context.AfterFunc(r.scope, closeSocket)()
	request := packet{Op: "data", Id: s.wire, Run: r.run}
	if candidate.other.link != "" {
		request.Revision = promptLinkOp
	}
	if send(c, request) != nil {
		closeSocket()
		return nil, "", route{}
	}
	p, err := receive(c)
	if err != nil || p.Op != "data" {
		closeSocket()
		return nil, "", route{}
	}

	// Snapshots share this slice. Construct it once and never mutate it.
	a.mu.Lock()
	if !a.live(s) || r.scope.Err() != nil {
		a.mu.Unlock()
		closeSocket()
		return nil, "", route{}
	}
	metrics := make([]linkMetric, 0, len(scores))
	for _, m := range scores {
		if m.route.scope.Err() == nil {
			metrics = append(metrics, linkMetric{Link: m.route.link, RTTMS: float64(m.delay) / 1e6,
				P95MS: float64(m.delay+m.jitter) / 1e6, Speed: m.speed, Samples: m.count,
				Selected: m.route.link == r.link})
		}
	}
	s.Metrics = metrics
	if generation {
		s.promptLinks = nil
		if request.Revision == promptLinkOp && p == (packet{Op: "data", Revision: promptLinkOp}) {
			s.promptLinks = &candidate
		}
	}
	a.mu.Unlock()

	reason := "Only measured link"
	if len(metrics) > 1 {
		reason = fmt.Sprintf("Highest throughput of %d links", len(metrics))
		if generation {
			reason = fmt.Sprintf("Lowest estimated cost for a 4 KiB row across %d links", len(metrics))
		} else if s.Workload == "moe" || mlxWorkload(s.Workload) {
			reason = fmt.Sprintf("Lowest median + p95 RTT of %d links", len(metrics))
		}
	}
	reason += fmt.Sprintf(" · %.1f MiB/s · %.2f ms median RTT · %.2f ms p95 · %d samples",
		best.speed, float64(best.delay)/1e6, float64(best.delay+best.jitter)/1e6, best.count)
	return c, reason, r
}
