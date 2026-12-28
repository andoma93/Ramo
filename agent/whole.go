package main

import (
	"context"
	"encoding/binary"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
	"github.com/andoma93/Ramo/agent/modelstore"
)

const (
	wholeVocab      = 151936
	wholeCacheMiB   = 2048
	wholeBudgetMiB  = 4096
	wholeKVPerToken = 48 * 4 * 128 * 2 * 2
)

type wholeGroup struct {
	Prompts [][]uint32 `json:"prompts"`
	Output  int        `json:"output"`
}

type wholeResult struct {
	Tokens       [][]uint32 `json:"-"`
	KVBytes      uint64     `json:"kv_bytes"`
	PeakBytes    uint64     `json:"peak_bytes"`
	FirstTokenNs uint64     `json:"first_token_ns"`
	ElapsedNs    uint64     `json:"elapsed_ns"`
}

func validateWholeGroups(groups []wholeGroup) error {
	if len(groups) < 1 || len(groups) > 3 {
		return errProtocol
	}
	for _, g := range groups {
		if len(g.Prompts) < 1 || len(g.Prompts) > 4 || g.Output < 1 || g.Output > 32 {
			return errProtocol
		}
		for _, ids := range g.Prompts {
			if len(ids) < 1 || len(ids) > 64 {
				return errProtocol
			}
			for _, id := range ids {
				if id >= wholeVocab {
					return errProtocol
				}
			}
		}
	}
	return nil
}

// Only the private child pipe uses this format. Each request starts fresh KV
// state. No model selection, sampling program or path appears in the frame.
func wholeFrame(g wholeGroup) []byte {
	data := []byte{0, 0, 0, 0, byte(len(g.Prompts)), byte(g.Output)}
	for _, ids := range g.Prompts {
		data = append(data, byte(len(ids)))
		for _, id := range ids {
			data = binary.LittleEndian.AppendUint32(data, id)
		}
	}
	binary.LittleEndian.PutUint32(data, uint32(len(data)-4))
	return data
}

func wholeReply(r io.Reader, g wholeGroup, start time.Time) (wholeResult, error) {
	var header [4]byte
	size := 25 + 4*len(g.Prompts)*g.Output
	if _, err := io.ReadFull(r, header[:]); err != nil || binary.LittleEndian.Uint32(header[:]) != uint32(size) {
		return wholeResult{}, errProtocol
	}
	body := make([]byte, size)
	if _, err := io.ReadFull(r, body); err != nil || body[0] != 1 {
		return wholeResult{}, errProtocol
	}
	var kv uint64
	for _, ids := range g.Prompts {
		kv += uint64(len(ids)+g.Output-1) * wholeKVPerToken
	}
	result := wholeResult{
		KVBytes:      binary.LittleEndian.Uint64(body[1:]),
		PeakBytes:    binary.LittleEndian.Uint64(body[9:]),
		FirstTokenNs: binary.LittleEndian.Uint64(body[17:]),
		ElapsedNs:    uint64(time.Since(start)),
	}
	if result.KVBytes != kv || result.PeakBytes < kv || result.PeakBytes > wholeBudgetMiB*MiB ||
		result.FirstTokenNs == 0 || result.FirstTokenNs > result.ElapsedNs {
		return wholeResult{}, errProtocol
	}
	body = body[25:]
	for range g.Prompts {
		output := make([]uint32, g.Output)
		for i := range output {
			output[i] = binary.LittleEndian.Uint32(body)
			if output[i] >= wholeVocab {
				return wholeResult{}, errProtocol
			}
			body = body[4:]
		}
		result.Tokens = append(result.Tokens, output)
	}
	return result, nil
}

type wholeStats struct {
	ReserveMiB        int    `json:"reserve_mib"`
	HeadroomMiB       int    `json:"headroom_mib"`
	MinHeadroomMiB    int    `json:"min_headroom_mib"`
	ObservedPeakBytes uint64 `json:"observed_peak_bytes"`
	VerifyNs          int64  `json:"verify_ns"`
	SetupNs           int64  `json:"setup_ns"`
	CloseNs           int64  `json:"close_ns"`
}

var errWholeCapacity = errors.New("insufficient memory for the native Qwen worker")

func (s *wholeStats) check(available int, normal bool, footprint uint64, startup bool) error {
	room := available - s.ReserveMiB
	if !normal || room < 0 || footprint > wholeBudgetMiB*MiB || startup && room < wholeBudgetMiB {
		return errWholeCapacity
	}
	if startup {
		s.HeadroomMiB, s.MinHeadroomMiB = room, room
	}
	s.MinHeadroomMiB = min(s.MinHeadroomMiB, room)
	s.ObservedPeakBytes = max(s.ObservedPeakBytes, footprint)
	return nil
}

// During exec there may not yet be a task to inspect. Once the helper has
// announced readiness, missing footprint measurements terminate the run.
func (s *wholeStats) sample(child *os.Process, ready <-chan struct{}) error {
	live := false
	select {
	case <-ready:
		live = true
	default:
	}
	size := wholeFootprint(child)
	if live && size == 0 {
		return errWholeCapacity
	}
	return s.check(hardware.AvailableMiB(), wholeNormalPressure(), size, false)
}

// Only the local store and the packaged helper are inputs to this launcher.
// The caller owns consent and cancellation. Never pass a peer-supplied path.
func runWholeQwen(ctx context.Context, root, worker string, groups []wholeGroup) ([]wholeResult, error) {
	results, _, err := runWholeSession(ctx, root, worker, groups, make(chan struct{}))
	return results, err
}

func runWholeSession(parent context.Context, root, worker string, groups []wholeGroup, ready chan struct{}) ([]wholeResult, wholeStats, error) {
	var stats wholeStats
	if err := validateWholeGroups(groups); err != nil {
		return nil, stats, err
	}
	if err := parent.Err(); err != nil {
		return nil, stats, err
	}
	if !filepath.IsAbs(root) || filepath.Clean(root) != root || !validExpertHelper(worker) {
		return nil, stats, errWorkload
	}
	limit, stop := context.WithTimeout(parent, 5*time.Minute)
	defer stop()
	ctx, cancel := context.WithCancelCause(limit)
	defer cancel(nil)
	stats.ReserveMiB = max(2048, hardware.Detect().TotalMiB/8)
	if err := stats.check(hardware.AvailableMiB(), wholeNormalPressure(), 0, true); err != nil {
		return nil, stats, err
	}
	start := time.Now()
	store := modelstore.New(root)
	if _, err := store.Prepare(ctx, qwenModel, false, nil); err != nil {
		return nil, stats, err
	}
	cmd := exec.CommandContext(ctx, worker, "--whole-qwen")
	cmd.Dir, cmd.Env = "/", []string{}
	// Use a fixed order for inherited, read-only descriptors 3 through 6.
	for _, name := range []string{
		"model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors",
		"model-00003-of-00004.safetensors", "model-00004-of-00004.safetensors",
	} {
		f, err := store.OpenVerified(ctx, qwenModel, name)
		if err != nil {
			return nil, stats, err
		}
		defer f.Close()
		cmd.ExtraFiles = append(cmd.ExtraFiles, f)
	}
	stats.VerifyNs = time.Since(start).Nanoseconds()
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, stats, err
	}
	defer in.Close()
	out, err := cmd.StdoutPipe()
	if err != nil {
		return nil, stats, err
	}
	defer out.Close()
	if err := stats.check(hardware.AvailableMiB(), wholeNormalPressure(), 0, true); err != nil {
		return nil, stats, err
	}
	start = time.Now()
	if err := cmd.Start(); err != nil {
		return nil, stats, err
	}
	done, stopped := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(stopped)
		tick := time.NewTicker(100 * time.Millisecond)
		defer tick.Stop()
		for {
			select {
			case <-done:
				return
			case <-ctx.Done():
				return
			case <-tick.C:
				if err := stats.sample(cmd.Process, ready); err != nil {
					cancel(err)
					return
				}
			}
		}
	}()
	results, setup, runErr := wholeExchange(in, out, groups, start, ready)
	close(done)
	<-stopped
	stats.SetupNs = setup
	if runErr == nil {
		runErr = stats.sample(cmd.Process, ready)
	}
	if runErr != nil {
		cancel(runErr)
	}
	start = time.Now()
	closeErr := in.Close()
	waitErr := cmd.Wait()
	stats.CloseNs = time.Since(start).Nanoseconds()
	if err := context.Cause(ctx); err != nil {
		return nil, stats, err
	}
	if closeErr != nil || waitErr != nil {
		return nil, stats, errUnavailable
	}
	return results, stats, nil
}

func wholeExchange(in io.Writer, out io.Reader, groups []wholeGroup, started time.Time, loaded chan struct{}) ([]wholeResult, int64, error) {
	var ready [1]byte
	if _, err := io.ReadFull(out, ready[:]); err != nil || ready[0] != 1 {
		return nil, 0, errUnavailable
	}
	setup := time.Since(started).Nanoseconds()
	close(loaded)
	results := make([]wholeResult, 0, len(groups))
	for _, g := range groups {
		frame := wholeFrame(g)
		start := time.Now()
		if n, err := in.Write(frame); err != nil || n != len(frame) {
			return nil, setup, errUnavailable
		}
		reply, err := wholeReply(out, g, start)
		if err != nil {
			return nil, setup, err
		}
		results = append(results, reply)
	}
	return results, setup, nil
}
