package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
	"github.com/andoma93/Ramo/agent/inference"
)

// Each caller has a private command stream and an independent lease table.
// No operation can attach to a desktop session or approve an incoming request.
type query struct {
	command
	Providers []string `json:"providers,omitempty"`
	Jobs      [][]int  `json:"jobs,omitempty"`
	Local     bool     `json:"local,omitempty"`
	Seq       uint64   `json:"seq"`
	Block     uint64   `json:"block"`
	Offset    int      `json:"offset"`
	Size      int      `json:"size"`
	Data      []byte   `json:"data,omitempty"`
	Tokens    []int    `json:"tokens,omitempty"`
}
type reply struct {
	UpdateStatus string            `json:"updateStatus,omitempty"`
	Capacity     *capacitySnapshot `json:"capacity,omitempty"`
	ModelPath    string            `json:"modelPath,omitempty"`
	ModelStatus  byte              `json:"modelStatus,omitempty"`
	Schedule     *scheduleReport   `json:"schedule,omitempty"`
	Provider     *int              `json:"provider,omitempty"`
	Seq          uint64            `json:"seq"`
	Error        string            `json:"error"`
	Screen       screen            `json:"screen"`
	Block        uint64            `json:"block,omitempty"`
	Data         []byte            `json:"data,omitempty"`
	Tokens       []int             `json:"tokens,omitempty"`
	Report       *inference.Report `json:"report,omitempty"`
}

func (a *agent) runSDK(input io.Reader, output io.Writer) {
	a.runSDKContext(context.Background(), input, output)
}
func (a *agent) runSDKContext(parent context.Context, input io.Reader, output io.Writer) {
	ctx, stop := context.WithCancel(parent)
	defer stop()
	defer a.action(command{Op: "reset"})
	commands := make(chan query, 1)
	go func() {
		defer stop()
		scan := bufio.NewScanner(input)
		scan.Buffer(make([]byte, 4096), 384<<10)
		var seq uint64
		for scan.Scan() {
			var q query
			if strictJSON(scan.Bytes(), &q) != nil || q.Seq <= seq {
				return
			}
			seq = q.Seq
			select {
			case commands <- q:
			case <-ctx.Done():
				return
			}
		}
	}()
	go func() {
		tick := time.NewTicker(time.Second)
		defer tick.Stop()
		for {
			select {
			case <-ctx.Done():
				a.action(command{Op: "reset"})
				return
			case <-tick.C:
				a.tick()
			}
		}
	}()
	encoder := json.NewEncoder(output)
	for {
		select {
		case <-ctx.Done():
			return
		case q := <-commands:
			if ctx.Err() != nil {
				return
			}
			r := reply{Seq: q.Seq}
			if e := a.handle(ctx, q, &r); e != nil {
				r = reply{Seq: q.Seq, Error: e.Error()}
			}
			r.Screen = a.snapshot()
			if encoder.Encode(r) != nil {
				return
			}
		}
	}
}
func validTokens(tokens []int) bool {
	if len(tokens) < 1 || len(tokens) > 64 {
		return false
	}
	for _, n := range tokens {
		if n < 0 || n > 63 {
			return false
		}
	}
	return true
}
func (a *agent) handle(ctx context.Context, q query, r *reply) error {
	c := q.command
	if c.OpenCodeEnabled != nil || c.ImportFolder != "" || c.ModelEnabled != nil || c.SDKEnabled != nil || c.DiagnosticsEnabled != nil || c.RemoteUpdatesEnabled != nil || c.Remember || c.Trust || c.SaveSettings {
		return errWorkload
	}
	switch c.Op {
	case "setOpenCode", "generateCluster", "stopGeneration", "clearGeneration", "enableAndPrepare", "importClusterModel", "prepareClusterModel", "cancelClusterModel", "removeClusterModel", "setClusterModel",
		"setSDK", "setDiagnostics", "trust", "restore",
		"setRemoteUpdates", "beginRemoteUpdate", "prepareRemoteRestart", "finishRemoteUpdate":
		return errWorkload
	}
	switch c.Op {
	case "requestUpdate":
		return a.requestUpdate(ctx, q, r)
	case "capacitySnapshot":
		return a.readCapacity(ctx, c, r)
	case "snapshot":
		// Pool admissions require a fresh sample even between heartbeat ticks.
		available := hardware.AvailableMiB()
		a.mu.Lock()
		a.hardware.AvailableMiB = available
		a.applyPressureLocked(available)
		a.mu.Unlock()
		return nil
	case "reset":
		a.action(c)
		return nil
	case "configure":
		if c.Offer || c.Limit < 1 || c.Limit > maxGrantMiB {
			return errWorkload
		}
		a.action(c)
		return nil
	case "manual", "request":
		if c.Workload == "" || !c.permits(c.Workload, c.Adaptive, c.Mib) || !validTerms(c.Mib, c.Seconds) {
			return errWorkload
		}
		a.mu.Lock()
		defer a.mu.Unlock()
		if len(a.out) >= 8 || a.connecting != nil {
			return errors.New("provider limit or review in progress")
		}
		routes := a.routesLocked(c)
		if len(routes) == 0 {
			return errors.New("no route on an enabled local link")
		}
		a.startReviewLocked(routes, c)
		return nil
	case "schedule", "place":
		return a.plan(ctx, q, r)
	case "local":
		if !validTokens(q.Tokens) || !c.permits("moe", false, c.Mib) || !validTerms(c.Mib, c.Seconds) {
			return errWorkload
		}
		proc, e := spawnEngine(ctx, time.Now().Add(time.Duration(c.Seconds)*time.Second), false)
		if e != nil {
			return errors.New("local worker unavailable")
		}
		defer proc.cancel()
		r.Tokens, e = inference.Predict(proc.call, q.Tokens)
		if e != nil {
			return errors.New("local inference failed")
		}
		return nil
	}
	a.mu.Lock()
	s := a.outgoingLocked(c.Id)
	if !a.live(s) {
		a.mu.Unlock()
		return errUnavailable
	}
	switch c.Op {
	case "confirm", "accept", "close":
		good := c.Op == "close" || ((c.Op == "confirm" && s.State == "verify" || c.Op == "accept" && s.State == "offer") && c.permits(s.Workload, s.Adaptive, s.Mib))
		a.mu.Unlock()
		if !good {
			return errWorkload
		}
		a.action(c)
		return nil
	}
	if s.State != "active" {
		a.mu.Unlock()
		return errUnavailable
	}
	if c.Op == "prepareLocalModel" {
		if a.caller != "sdk" || a.sdkLinks == nil || s.Workload != "catalog" || !s.Trusted || !s.Unlimited || s.Used != 0 || !a.catalog.allowed(c.CatalogID) || c.CatalogID == "" {
			a.mu.Unlock()
			return errWorkload
		}
		a.mu.Unlock()
		r.ModelStatus, _ = a.catalog.prepare(s.ctx, c.CatalogID)
		if r.ModelStatus == 2 {
			verifyCtx, cancel := context.WithTimeout(s.ctx, expertStep)
			defer cancel()
			path, err := a.catalog.verified(verifyCtx, c.CatalogID)
			if err != nil {
				return err
			}
			r.ModelPath = path
		}
		return nil
	}
	if c.Op == "probeStage" {
		// Reuse the normal authenticated, one-time data attachment. The
		// request supplies no endpoint, sample bytes, tensors or weights.
		if s.Workload != "stage" || s.Used != 0 || s.bank.size != 0 || len(q.Data) != 0 ||
			q.Block != 0 || q.Offset != 0 || q.Size != 0 || len(q.Tokens) != 0 || len(q.Jobs) != 0 ||
			len(q.Providers) != 0 || c.Address != "" || c.Port != 0 || c.Link != "" || c.Peer != "" {
			a.mu.Unlock()
			return errWorkload
		}
		a.mu.Unlock()
		if err := a.ensureData(s); err != nil {
			a.end(s, "Could not measure the approved stage connection.")
			return errUnavailable
		}
		a.mu.Lock()
		defer a.mu.Unlock()
		if !a.live(s) || s.State != "active" || s.Used != 0 || len(s.Metrics) == 0 {
			return errUnavailable
		}
		// The usual SDK reply already includes the selected link, its
		// measurements and all other eligible links in the lease snapshot.
		return nil
	}
	a.mu.Unlock()
	// Only one command at a time reaches the caller's data channels. Lease
	// cancellation and control heartbeats remain independent of these writes.
	if c.Op == "expert" {
		if !mlxWorkload(s.Workload) || (c.Workload != "" && c.Workload != s.Workload) {
			return errWorkload
		}
		var err error
		r.Data, err = a.expertCall(s, q.Data)
		if err != nil {
			a.end(s, "Expert operation interrupted. Request a new session.")
			return errUnavailable
		}
	} else if c.Op == "predict" || c.Op == "benchmark" {
		if s.Workload != "moe" {
			return errWorkload
		}
		var e error
		if c.Op == "predict" {
			if !validTokens(q.Tokens) {
				return errors.New("invalid input tokens")
			}
			if e = a.ensureData(s); e == nil {
				r.Tokens, e = inference.Predict(a.remoteCall(s), q.Tokens)
			}
		} else {
			if c.Repetitions < 1 || c.Repetitions > 20 {
				return errors.New("choose 1 to 20 repetitions")
			}
			report, err := a.benchmark(s, c.Repetitions)
			r.Report = &report
			e = err
		}
		if e != nil {
			a.end(s, "Inference interrupted.")
			return errors.New("inference failed or mismatched reference")
		}
	} else {
		if s.Workload != "blocks" {
			return errWorkload
		}
		if err := a.memoryOp(s, q, r); err != nil {
			return err
		}
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if !a.live(s) {
		return errUnavailable
	}
	return nil
}

func (a *agent) memoryOp(s *session, q query, r *reply) error {
	if s.Workload != "blocks" {
		return errWorkload
	}
	quota := s.Mib * MiB
	var h header
	var data []byte
	switch q.Op {
	case "allocate":
		if q.Size <= 0 || q.Size > quota {
			return errors.New("allocation exceeds quota")
		}
		s.nextBlock++
		r.Block = s.nextBlock
		h = frame(allocate, r.Block, 0, q.Size)
	case "write", "read":
		if q.Block == 0 || q.Block > s.nextBlock || q.Size < 1 || q.Size > chunk || q.Offset < 0 || q.Offset > quota-q.Size {
			return errors.New("invalid range")
		}
		if q.Op == "write" {
			if len(q.Data) != q.Size {
				return errors.New("invalid chunk")
			}
			h = frame(write, q.Block, q.Offset, q.Size)
			data = q.Data
		} else {
			h = frame(read, q.Block, q.Offset, q.Size)
			data = make([]byte, q.Size)
		}
	case "release":
		if q.Block == 0 || q.Block > s.nextBlock {
			return errors.New("invalid block")
		}
		h = frame(release, q.Block, 0, 0)
	default:
		return errWorkload
	}
	if err := a.ensureData(s); err != nil {
		a.end(s, "Data connection failed.")
		return errUnavailable
	}
	l := lease{conn: s.data, quota: quota}
	result, e := l.call(h, data)
	if e != nil {
		if errors.Is(e, errProtocol) {
			switch result[0] {
			case 1:
				return errors.New("invalid block, offset or operation")
			case 2:
				return errors.New("provider capacity exceeded")
			case 3:
				return errors.New("block not yet published")
			}
		}
		a.end(s, "Data connection lost.")
		return errUnavailable
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if !a.live(s) {
		return errUnavailable
	}
	s.Used = result.used()
	if q.Op == "read" {
		r.Data = data
	}
	return nil
}
