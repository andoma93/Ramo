package main

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net"
	"os"
	"os/exec"
	"strconv"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
)

const chunk = 256 << 10
const (
	allocate = 1
	write    = 2
	read     = 3
	release  = 4
	status   = 5
)

type worker struct {
	cmd    *exec.Cmd
	input  io.WriteCloser
	output io.ReadCloser
	exited chan struct{}
}

// Called without the agent lock. The initial status transaction has to
// succeed before the provider acknowledges a grant.
func (a *agent) launch(s *session) *worker {
	duration := "session"
	if !s.Unlimited {
		seconds := int(math.Ceil(time.Until(s.deadline).Seconds()))
		if seconds <= 0 {
			return nil
		}
		duration = strconv.Itoa(seconds)
	}
	if s.ctx.Err() != nil || s.Unlimited && (!s.Trusted || !s.deadline.IsZero()) {
		return nil
	}
	cmd := exec.CommandContext(s.ctx, a.worker, strconv.Itoa(s.Mib*MiB), duration)
	out, writer, e := os.Pipe()
	if e != nil {
		return nil
	}
	cmd.Stdout = writer
	in, e := cmd.StdinPipe()
	if e != nil {
		out.Close()
		writer.Close()
		return nil
	}
	err := cmd.Start()
	writer.Close()
	if err != nil {
		in.Close()
		out.Close()
		return nil
	}
	w := &worker{cmd, in, out, make(chan struct{})}
	timer := time.AfterFunc(4*time.Second, func() { cmd.Process.Kill() })
	h := frame(status, 0, 0, 0)
	var reply response
	_, e = in.Write(h[:])
	if e == nil {
		_, e = io.ReadFull(out, reply[:])
	}
	if !timer.Stop() || e != nil || reply != (response{}) {
		cmd.Process.Kill()
		cmd.Wait()
		out.Close()
		return nil
	}
	a.mu.Lock()
	if !a.live(s) {
		a.mu.Unlock()
		cmd.Process.Kill()
		cmd.Wait()
		out.Close()
		return nil
	}
	s.worker = w
	a.mu.Unlock()
	go func() {
		cmd.Wait()
		out.Close()
		close(w.exited)
		a.mu.Lock()
		defer a.mu.Unlock()
		if s.worker == w {
			a.endLocked(s, "Worker stopped. Request a new session.")
		}
	}()
	return w
}

// Some allocators keep a freed large allocation resident. Once the store
// is empty, replace that worker before reporting a successful release.
// The session keeps the original deadline and block ID high-water mark.
func (a *agent) replaceEmpty(s *session, old *worker) *worker {
	a.mu.Lock()
	if !a.live(s) || s.worker != old {
		a.mu.Unlock()
		return nil
	}
	s.worker = nil
	s.WorkerRSSBytes = 0
	a.mu.Unlock()
	old.input.Close()
	select {
	case <-old.exited:
	case <-time.After(2 * time.Second):
		old.cmd.Process.Kill()
		return nil
	case <-s.ctx.Done():
		return nil
	}
	return a.launch(s)
}

type header [25]byte
type response [9]byte

func frame(op byte, id uint64, offset, size int) header {
	var h header
	h[0] = op
	binary.BigEndian.PutUint64(h[1:], id)
	binary.BigEndian.PutUint64(h[9:], uint64(offset))
	binary.BigEndian.PutUint64(h[17:], uint64(size))
	return h
}
func (h header) size() uint64 { return binary.BigEndian.Uint64(h[17:]) }
func (h header) valid() bool {
	if h[0] == read || h[0] == write {
		return h.size() > 0 && h.size() <= chunk
	}
	return h[0] == allocate || h[0] == release || h[0] == status
}
func (r response) used() int { return int(binary.BigEndian.Uint64(r[1:])) }

// There is only one data connection per lease and only one in-flight frame.
// Neither a remote length nor an allocation request controls a staging buffer.
func (a *agent) forward(c net.Conn, s *session) {
	w := s.worker
	in := bufio.NewReader(c)
	var highest, floor uint64
	peak := 0
	var nextCheck time.Time
	var transferred uint64
	buf := make([]byte, chunk)
	for {
		var h header
		var r response
		c.SetReadDeadline(s.deadline)
		if _, err := in.Peek(1); err != nil {
			return
		}
		c.SetReadDeadline(minTime(s.deadline, time.Now().Add(timeout)))
		if _, e := io.ReadFull(in, h[:]); e != nil || !h.valid() {
			return
		}
		if h[0] == write {
			if _, e := io.ReadFull(in, buf[:h.size()]); e != nil {
				return
			}
		}
		if s.ctx.Err() != nil || timeLeft(s.deadline) <= 0 {
			return
		}
		// An offer can outlive a major change in host load. Check again
		// before each new reservation and during large sequential uploads.
		if h[0] == allocate || (h[0] == write && (transferred >= 32*MiB || time.Now().After(nextCheck))) {
			a.mu.Lock()
			total := a.hardware.TotalMiB
			a.mu.Unlock()
			b := budgetFor(total, hardware.AvailableMiB(), hardware.Pressure())
			if b.MaximumMiB == 0 || (h[0] == allocate && h.size() > uint64(b.MaximumMiB)*MiB) {
				a.end(s, "Host memory changed. The provider stopped this transfer to protect its reserve.")
				return
			}
			transferred = 0
			nextCheck = time.Now().Add(time.Second)
		}
		if h[0] == write {
			transferred += h.size()
		}
		id := binary.BigEndian.Uint64(h[1:9])
		if h[0] == allocate && id <= floor {
			r[0] = 1
			binary.BigEndian.PutUint64(r[1:], uint64(s.Used))
			c.SetWriteDeadline(time.Now().Add(timeout))
			if _, err := c.Write(r[:]); err != nil {
				return
			}
			continue
		}
		if !w.exchange(h, &r, buf) {
			return
		}
		if r[0] == 0 && h[0] == allocate {
			highest = max(highest, id)
			peak = max(peak, r.used())
		}
		if r[0] == 0 && h[0] == release && r.used() == 0 && peak >= 64*MiB {
			w = a.replaceEmpty(s, w)
			if w == nil {
				return
			}
			floor = highest
			peak = 0
		}
		a.mu.Lock()
		ok := a.live(s)
		if ok && s.Used != r.used() {
			s.Used = r.used()
			a.changed()
		}
		a.mu.Unlock()
		if !ok {
			return
		}
		c.SetWriteDeadline(time.Now().Add(timeout))
		if _, e := c.Write(r[:]); e != nil {
			return
		}
		if r[0] == 0 && h[0] == read {
			if _, e := c.Write(buf[:h.size()]); e != nil {
				return
			}
		}
	}
}

// Idle grants can stay open, but a stalled worker must still terminate.
func (w *worker) exchange(h header, r *response, buf []byte) bool {
	timer := time.AfterFunc(timeout, func() { w.cmd.Process.Kill() })
	defer timer.Stop()
	if _, err := w.input.Write(h[:]); err != nil {
		return false
	}
	if h[0] == write {
		if _, err := w.input.Write(buf[:h.size()]); err != nil {
			return false
		}
	}
	if _, err := io.ReadFull(w.output, r[:]); err != nil {
		return false
	}
	if r[0] == 0 && h[0] == read {
		if _, err := io.ReadFull(w.output, buf[:h.size()]); err != nil {
			return false
		}
	}
	return timer.Stop()
}

// These are the internal client operations used by the desktop test.
type lease struct {
	conn  net.Conn
	quota int
}

func (l *lease) call(h header, b []byte) (response, error) {
	var r response
	if !h.valid() || (h[0] == read || h[0] == write) && uint64(len(b)) != h.size() {
		return r, errProtocol
	}
	l.conn.SetDeadline(time.Now().Add(timeout))
	if _, e := l.conn.Write(h[:]); e != nil {
		return r, e
	}
	if h[0] == write {
		if _, e := l.conn.Write(b); e != nil {
			return r, e
		}
	}
	if _, e := io.ReadFull(l.conn, r[:]); e != nil {
		return r, e
	}
	if r.used() < 0 || r.used() > l.quota || r[0] != 0 {
		return r, errProtocol
	}
	if h[0] == read {
		if _, e := io.ReadFull(l.conn, b); e != nil {
			return r, e
		}
	}
	return r, nil
}

func (a *agent) exercise(s *session, block uint64) {
	if s.Workload != "" || a.ensureData(s) != nil {
		a.end(s, "No verified memory route. Request again.")
		return
	}
	n := s.Mib * MiB
	l := lease{s.data, n}
	start := time.Now()
	progress := func(used, pct int) bool {
		a.mu.Lock()
		defer a.mu.Unlock()
		if !a.live(s) {
			return false
		}
		if s.Progress != pct || s.Used != used {
			s.Progress = pct
			s.Used = used
			a.changed()
		}
		return true
	}
	r, e := l.call(frame(allocate, block, 0, n), nil)
	if e != nil || r.used() != n {
		a.end(s, "Allocation failed. Access ended.")
		return
	}
	src, dst := make([]byte, chunk), make([]byte, chunk)
	// Regenerate the exact source for comparison. The requester only needs
	// two reusable chunks even for multi-GiB transfers.
	seed := rand.Uint64()
	for pass, op := range []byte{write, read} {
		random := rand.NewPCG(seed, block)
		for off := 0; off < n; off += chunk {
			if !progress(n, (pass*n+off)*100/(2*n)) {
				return
			}
			for i := 0; i < chunk; i += 8 {
				binary.LittleEndian.PutUint64(src[i:], random.Uint64())
			}
			buf := src
			if op == read {
				buf = dst
			}
			if _, e := l.call(frame(op, block, off, chunk), buf); e != nil {
				a.end(s, "Transfer interrupted. Access ended.")
				return
			}
			if op == read && !bytes.Equal(src, dst) {
				a.end(s, "Returned bytes did not match. Access ended.")
				return
			}
		}
	}
	r, e = l.call(frame(release, block, 0, 0), nil)
	if e != nil || r.used() != 0 {
		a.end(s, "Release could not be confirmed.")
		return
	}
	elapsed := time.Since(start)
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.live(s) {
		s.Used = 0
		s.Progress = 100
		s.State = "active"
		s.Result = fmt.Sprintf("%d MiB verified byte for byte in %.2f s · %.1f MiB/s combined · 0 bytes allocated", s.Mib, elapsed.Seconds(), 2*float64(s.Mib)/elapsed.Seconds())
		a.changed()
	}
}
