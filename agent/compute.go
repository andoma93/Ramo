package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net"
	"os"
	"os/exec"
	"runtime"
	"runtime/debug"
	"sync"
	"time"

	"github.com/andoma93/Ramo/agent/inference"
)

var errUnavailable = errors.New("session unavailable or expired")
var errWorkload = errors.New("workload not approved for this operation")

// Shared transport and GPU requirements. Each workload still needs its own
// explicit, matching approval and wire revision.
func mlxWorkload(work string) bool { return work == "qwen" || work == "stage" || work == "catalog" }

// A grant has exactly one purpose. A model lease can never become storage,
// and a memory grant has no way to start a model.
func validWork(work string, adaptive bool, mib int) bool {
	switch work {
	case "", "blocks":
		return !adaptive
	case "moe":
		return mib >= inference.MinMiB
	case "qwen", "catalog":
		return !adaptive && mib >= expertMinMiB
	case "stage":
		return !adaptive && mib >= stageMinMiB
	}
	return false
}
func (c command) permits(work string, adaptive bool, mib int) bool {
	compute := work == "moe" || mlxWorkload(work)
	return work == c.Workload && adaptive == c.Adaptive && validWork(work, adaptive, mib) &&
		c.Cpu == compute && c.Model == compute && c.Gpu == mlxWorkload(work)
}
func revision(work string) string {
	if work == "catalog" {
		return "pinned-experts-v1"
	}
	if work == "qwen" {
		return "qwen3-mlx-q4-v1"
	}
	if work == "stage" {
		return "qwen3-stage-q4-v1"
	}
	if work == "moe" {
		return inference.Model + "/" + inference.Revision
	}
	return ""
}
func (p packet) validWorkload() bool {
	mlx := mlxWorkload(p.Workload)
	return validWork(p.Workload, p.Adaptive, p.Mib) && p.Revision == revision(p.Workload) &&
		p.Model == mlx && p.Cpu == mlx && p.Gpu == mlx
}
func (s *session) terms(op string) packet {
	mlx := mlxWorkload(s.Workload)
	p := packet{Op: op, Mib: s.Mib, Seconds: s.Seconds, Workload: s.Workload, Adaptive: s.Adaptive,
		Revision: revision(s.Workload), Model: mlx, Cpu: mlx, Gpu: mlx}
	if s.wireTrust {
		if op == "request" {
			p.TrustV1, p.Unlimited = true, s.RequestedUnlimited
			if s.wireCaller {
				p.Caller = s.Caller
			}
		} else {
			p.Trusted, p.Unlimited = s.Trusted, s.Unlimited
		}
	}
	return p
}

func strictJSON(data []byte, v any) error {
	// Go maps null to the zero value of a scalar, including token ID zero.
	// Outputs may include absent expert slots, but requests never need null.
	switch v.(type) {
	case *query, *inference.Input:
		if bytes.Contains(data, []byte("null")) {
			scan := json.NewDecoder(bytes.NewReader(data))
			for {
				token, err := scan.Token()
				if err == io.EOF {
					break
				}
				if err != nil || token == nil {
					return errProtocol
				}
			}
		}
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if dec.Decode(v) != nil || dec.Decode(new(any)) != io.EOF {
		return errProtocol
	}
	return nil
}

// Model frames cannot be interpreted as any storage opcode. Only typed
// numerical inputs are accepted, both on TLS and on the private worker pipe.
const maxModelFrame = 8192

func readModel(r io.Reader, v any) error {
	var h [3]byte
	if _, e := io.ReadFull(r, h[:]); e != nil {
		return e
	}
	n := binary.BigEndian.Uint16(h[1:])
	if h[0] != 0xa3 || n == 0 || n > maxModelFrame {
		return errProtocol
	}
	b := make([]byte, n)
	if _, e := io.ReadFull(r, b); e != nil {
		return e
	}
	return strictJSON(b, v)
}
func writeModel(w io.Writer, v any) error {
	b, e := json.Marshal(v)
	if e != nil || len(b) > maxModelFrame {
		return errProtocol
	}
	h := binary.BigEndian.AppendUint16([]byte{0xa3}, uint16(len(b)))
	_, e = w.Write(append(h, b...))
	return e
}
func childMain(args []string) int {
	if len(args) != 1 || (args[0] != "fixed" && args[0] != "adaptive") {
		return 2
	}
	runtime.GOMAXPROCS(1)
	debug.SetMemoryLimit(inference.MinMiB * MiB)
	m := inference.Machine{AllowMove: args[0] == "adaptive"}
	if _, err := os.Stdout.Write([]byte{1}); err != nil {
		return 1
	}
	for {
		var in inference.Input
		if e := readModel(os.Stdin, &in); e != nil {
			if e == io.EOF {
				return 0
			}
			return 1
		}
		out, e := m.Eval(in)
		if e != nil || writeModel(os.Stdout, out) != nil {
			return 1
		}
	}
}

type engine struct {
	process *os.Process
	mu      sync.Mutex
	in      io.WriteCloser
	out     io.ReadCloser
	cancel  context.CancelFunc
	done    chan struct{}
}

func spawnEngine(parent context.Context, deadline time.Time, adaptive bool) (*engine, error) {
	binaryPath, err := os.Executable()
	if err != nil {
		return nil, err
	}
	mode := "fixed"
	if adaptive {
		mode = "adaptive"
	}
	ctx, stop := leaseContext(parent, deadline)
	cmd := exec.CommandContext(ctx, binaryPath, "--inference-worker", mode)
	return superviseEngine(cmd, stop, 5*time.Second)
}

func superviseEngine(cmd *exec.Cmd, stop context.CancelFunc, startup time.Duration) (*engine, error) {
	e, err := startPiped(cmd, stop)
	if err != nil {
		return nil, err
	}
	timer := time.AfterFunc(startup, stop)
	var ready [1]byte
	_, err = io.ReadFull(e.out, ready[:])
	if !timer.Stop() || err != nil || ready[0] != 1 {
		stop()
		return nil, errUnavailable
	}
	return e, nil
}
func (e *engine) call(in inference.Input) (inference.Output, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	timer := time.AfterFunc(timeout, e.cancel)
	defer timer.Stop()
	var out inference.Output
	if err := writeModel(e.in, in); err != nil {
		return out, err
	}
	err := readModel(e.out, &out)
	return out, err
}

func (a *agent) startCompute(s *session) bool {
	var engine *engine
	var err error
	if mlxWorkload(s.Workload) {
		engine, err = a.spawnExpert(s.ctx, s.deadline)
	} else {
		engine, err = spawnEngine(s.ctx, s.deadline, s.Adaptive)
	}
	if err != nil {
		return false
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if !a.live(s) {
		engine.cancel()
		return false
	}
	s.compute = engine
	go func() {
		<-engine.done
		a.mu.Lock()
		defer a.mu.Unlock()
		if s.compute == engine {
			a.endLocked(s, "Inference worker stopped or expired.")
		}
	}()
	return true
}
func (a *agent) serveCompute(c net.Conn, s *session) {
	stream := bufio.NewReader(c)
	for {
		c.SetReadDeadline(s.deadline)
		if _, err := stream.Peek(1); err != nil {
			return
		}
		c.SetReadDeadline(minTime(s.deadline, time.Now().Add(timeout)))
		var in inference.Input
		if readModel(stream, &in) != nil {
			return
		}
		a.mu.Lock()
		ok := a.live(s) && s.Workload == "moe" && s.Mib >= inference.MinMiB
		a.mu.Unlock()
		if !ok {
			return
		}
		out, err := s.compute.call(in)
		if err != nil || s.ctx.Err() != nil || timeLeft(s.deadline) <= 0 {
			return
		}
		c.SetWriteDeadline(time.Now().Add(timeout))
		if writeModel(c, out) != nil {
			return
		}
	}
}

func (a *agent) ensureData(s *session) error {
	a.mu.Lock()
	if !a.live(s) || s == a.in {
		a.mu.Unlock()
		return errUnavailable
	}
	if s.data != nil {
		a.mu.Unlock()
		return nil
	}
	a.mu.Unlock()
	c, reason, selected := a.openData(s)
	if c == nil {
		return errUnavailable
	}
	context.AfterFunc(s.ctx, func() { c.Close() })
	a.mu.Lock()
	defer a.mu.Unlock()
	if !a.live(s) || selected.scope.Err() != nil {
		c.Close()
		return errUnavailable
	}
	s.Reason = reason
	s.Route = selected.link
	s.data = c
	a.changed()
	return nil
}

func (a *agent) remoteCall(s *session) inference.Call {
	var lock sync.Mutex
	return func(in inference.Input) (inference.Output, error) {
		lock.Lock()
		defer lock.Unlock()
		var out inference.Output
		if s.Workload != "moe" || s.ctx.Err() != nil || timeLeft(s.deadline) <= 0 {
			return out, errUnavailable
		}
		s.data.SetDeadline(minTime(s.deadline, time.Now().Add(timeout)))
		if err := writeModel(s.data, in); err != nil {
			return out, err
		}
		err := readModel(s.data, &out)
		return out, err
	}
}
func minTime(a, b time.Time) time.Time {
	if !a.IsZero() && (b.IsZero() || a.Before(b)) {
		return a
	}
	return b
}

func (a *agent) benchmark(s *session, n int) (inference.Report, error) {
	var empty inference.Report
	if s.Workload != "moe" || n < 1 || n > 20 {
		return empty, errWorkload
	}
	if err := a.ensureData(s); err != nil {
		return empty, err
	}
	local, err := spawnEngine(s.ctx, s.deadline, s.Adaptive)
	if err != nil {
		return empty, err
	}
	defer local.cancel()
	return inference.Benchmark(local.call, a.remoteCall(s), s.Adaptive, n)
}
func (a *agent) demoCompute(s *session, n int) {
	report, e := a.benchmark(s, n)
	a.mu.Lock()
	defer a.mu.Unlock()
	if !a.live(s) {
		return
	}
	if e != nil {
		a.endLocked(s, "Benchmark stopped. Check the connection, model compatibility and time left.")
		return
	}
	s.State = "active"
	s.Progress = 100
	s.Result = report.Summary()
	a.changed()
}

func startPiped(cmd *exec.Cmd, stop context.CancelFunc) (*engine, error) {
	r, w, err := os.Pipe()
	if err != nil {
		stop()
		return nil, err
	}
	cmd.Stdout = w
	input, err := cmd.StdinPipe()
	if err != nil {
		stop()
		r.Close()
		w.Close()
		return nil, err
	}
	err = cmd.Start()
	w.Close()
	if err != nil {
		stop()
		r.Close()
		input.Close()
		return nil, err
	}
	e := &engine{process: cmd.Process, in: input, out: r, cancel: stop, done: make(chan struct{})}
	go func() { cmd.Wait(); r.Close(); stop(); close(e.done) }()
	return e, nil
}
