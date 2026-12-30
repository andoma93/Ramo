package main

import (
	"context"
	"encoding/binary"
	"encoding/hex"
	"io"
	"os"
	"os/exec"
	"strings"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
)

// A separate revision-pinned operation keeps higher-precision weights out of the
// 4-bit expert loader. Each sequence owns its KV state.
const (
	largeOp        byte = 14
	largeBudgetMiB      = 2048
	maxPrompt           = 448
	maxAnswer           = 64
	largeContext        = maxPrompt + maxAnswer
	largeHeader         = cacheHeader + 4
)

type largeModel struct {
	id           string
	code, layers byte
	vocabulary   uint32
}

var largeModels = map[byte]largeModel{
	3: {"qwen3-30b-a3b-instruct-2507-8bit", 3, 48, 151936},
	4: {"deepseek-v2-lite-chat-bf16", 4, 27, 102400},
}

func (m largeModel) header(phase, split byte, position uint16) []byte {
	revision, _ := hex.DecodeString(modelShape{id: m.id}.asset().Revision)
	b := append([]byte{largeOp, m.code}, revision...)
	return binary.BigEndian.AppendUint16(append(b, phase, split), position)
}

// Phase 0 only checks/prepares an opted-in local copy. Phase 1 consumes the
// entire reservation. Phase 2 accepts one finite BF16 row in sequence order.
// Phases 3–5 run one independent text task, with token IDs on the wire.
// Phases 6–8 reserve and run an isolated pair on a capable Metal provider.
// Phases 9–11 operate two refillable Vulkan slots in one grant.
// There are no fields for paths, executable code or weights.
func (bank expertBank) planLarge(body []byte) (expertBank, int, error) {
	if len(body) < largeHeader || body[0] != largeOp {
		return bank, 0, errProtocol
	}
	m, ok := largeModels[body[1]]
	if !ok || hex.EncodeToString(body[2:cacheHeader]) != (modelShape{id: m.id}).asset().Revision {
		return bank, 0, errProtocol
	}
	phase, split, pos := body[22], body[23], binary.BigEndian.Uint16(body[24:])
	if bank.continuous.mode != 0 && phase < batchInit {
		return bank, 0, errProtocol
	}
	switch phase {
	case batchInit, batchStep, batchFinish:
		return bank.planContinuous(m, body)
	case 0, 1:
		if bank != (expertBank{}) || len(body) != largeHeader {
			return bank, 0, errProtocol
		}
		if phase == 0 && split == 0 && pos == 0 {
			return bank, 2, nil
		}
		if phase == 1 && split > 0 && split < m.layers && pos < maxPrompt {
			return expertBank{largeCode: m.code, largeSplit: split, largeLimit: pos + maxAnswer, size: largeBudgetMiB * MiB}, 1, nil
		}
	case agentInit, agentSubmit, agentCollect:
		return bank.planAgent(m, body)
	case agentPairInit, agentPairSubmit, agentPairCollect:
		return bank.planAgentPair(m, body)
	case 2:
		if split == 0 || len(body) != largeHeader+stageRowBytes || bank.largeCode != m.code || bank.largeSplit != split ||
			pos != bank.largePosition || pos >= bank.largeLimit || pos >= largeContext || bank.size != largeBudgetMiB*MiB {
			return bank, 0, errProtocol
		}
		for i := largeHeader; i < len(body); i += 2 {
			if binary.LittleEndian.Uint16(body[i:])&0x7f80 == 0x7f80 {
				return bank, 0, errProtocol
			}
		}
		bank.largePosition++
		return bank, 5, nil
	}
	return bank, 0, errProtocol
}

type largeStore interface {
	OpenVerified(context.Context, string, string) (*os.File, error)
}

// The local helper uses its own little-endian length framing and a fixed
// success marker. Never use a returned length for an unbounded allocation.
func (e *engine) largeStep(input []byte, expected int) ([]byte, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	timer := time.AfterFunc(60*time.Second, e.cancel)
	defer timer.Stop()
	buf := binary.LittleEndian.AppendUint32(nil, uint32(len(input)))
	b := append(buf, input...)
	if n, err := e.in.Write(b); err != nil || n != len(b) {
		return nil, errUnavailable
	}
	if _, err := io.ReadFull(e.out, buf); err != nil || binary.LittleEndian.Uint32(buf) != uint32(expected) {
		return nil, errProtocol
	}
	output := make([]byte, expected)
	if _, err := io.ReadFull(e.out, output); err != nil || output[0] != 1 {
		return nil, errProtocol
	}
	return output, nil
}

func (a *agent) openLarge(ctx context.Context, m largeModel, first, end byte, skip uint16, provider *session) (*modelUse, error) {
	return a.openLargeMode(ctx, m, first, end, skip, provider, 0)
}

func (a *agent) openLargeMode(ctx context.Context, m largeModel, first, end byte, skip uint16, provider *session, mode byte) (*modelUse, error) {
	if mode == localQ4 {
		if provider != nil || a.vulkan != "" || m != largeModels[vulkanModelCode] || first != 0 || end != m.layers {
			return nil, errWorkload
		}
	} else if mode != 0 && (a.vulkan == "" || provider == nil || !provider.vulkan || first != 0 || skip != 0 || mode != batchBF16 && mode != batchQ4 && mode != batchQ4Long) {
		return nil, errWorkload
	}
	if !a.catalog.allowed(m.id) || first >= end || end > m.layers || first > 0 && end != m.layers || skip >= maxPrompt || first == 0 && end != m.layers && skip != 0 {
		return nil, errWorkload
	}
	vulkan := a.vulkan != ""
	if vulkan {
		a.mu.Lock()
		ready := a.vulkanReadyLocked()
		a.mu.Unlock()
		if !ready || m != largeModels[vulkanModelCode] || (first != vulkanSplit && first != 0) || end != m.layers {
			return nil, errWorkload
		}
	} else if !validExpertHelper(a.expert) {
		return nil, errWorkload
	}
	store, ok := a.catalog.store.(largeStore)
	if !ok {
		return nil, errWorkload
	}
	if _, err := a.catalog.verifyInstalled(ctx, m.id, first == 0 && end == m.layers); err != nil {
		return nil, err
	}
	// Startup belongs to this request. A successful use may later detach
	// from it, but only after its complete answer has been delivered.
	process, stop := context.WithCancel(context.Background())
	detach := context.AfterFunc(ctx, stop)
	started := false
	defer func() {
		if !started {
			detach()
			stop()
		}
	}()
	var cmd *exec.Cmd
	pressureOK := wholeNormalPressure
	footprintOf := wholeFootprint
	if vulkan {
		command := "--large-stage"
		if first == 0 {
			command = "--agent-model"
			if mode == batchBF16 {
				command = "--agent-batch"
			} else if mode == batchQ4 || mode == batchQ4Long {
				command = "--agent-batch-q4"
			}
		}
		cmd = vulkanCommand(process, a.vulkan, command)
		// Linux's available-memory estimate also observes cgroup limits.
		// Resident host memory and device-local VRAM are separate budgets.
		pressureOK = func() bool { return !hardware.Pressure() }
		footprintOf = func(child *os.Process) uint64 { return uint64(max(0, workerRSS(child))) }
	} else {
		command := "--large-stage"
		if mode == localQ4 {
			command = "--large-stage-q4"
		}
		cmd = exec.CommandContext(process, a.expert, command)
		cmd.Dir, cmd.Env = "/", []string{}
	}
	for _, asset := range (modelShape{id: m.id}).asset().Files {
		if !strings.HasSuffix(asset.Name, ".safetensors") {
			continue
		}
		f, err := store.OpenVerified(ctx, m.id, asset.Name)
		if err != nil {
			stop()
			return nil, err
		}
		defer f.Close()
		cmd.ExtraFiles = append(cmd.ExtraFiles, f)
	}
	if mode == batchQ4 || mode == batchQ4Long || mode == localQ4 {
		a.mu.Lock()
		store := a.q4
		a.mu.Unlock()
		if len(cmd.ExtraFiles) != 4 || store == nil {
			return nil, errWorkload
		}
		f, err := store.OpenRoutedQ4(ctx)
		if err != nil {
			a.mu.Lock()
			if a.q4 == store && ctx.Err() == nil {
				a.q4 = nil
				a.changed()
			}
			a.mu.Unlock()
			return nil, err
		}
		defer f.Close()
		cmd.ExtraFiles = append(cmd.ExtraFiles, f)
	}
	reserve := wholeReserveMiB(a.hardware.TotalMiB)
	if ctx.Err() != nil || !pressureOK() || mode != localQ4 && hardware.AvailableMiB() < largeBudgetMiB+reserve || !a.catalog.allowed(m.id) {
		stop()
		return nil, errWholeCapacity
	}
	key := modelKey{mode: mode, model: m, first: first, end: end, helper: cmd.Path}
	if provider != nil {
		key.pin = provider.Fingerprint
	}
	var files []os.FileInfo
	for _, file := range cmd.ExtraFiles {
		info, err := file.Stat()
		if err != nil {
			return nil, err
		}
		files = append(files, info)
	}
	if idle := a.takeIdle(key, files); idle != nil {
		if free := hardware.AvailableMiB(); mode == localQ4 && free < reserve+largeBudgetMiB && !fitsLocalQ4(free, reserve, idle.modelProcess) {
			idle.close()
			return nil, errWholeCapacity
		}
		if use := idle.resume(ctx, skip); use != nil {
			return use, nil
		}
		if ctx.Err() != nil || !a.catalog.allowed(m.id) || !pressureOK() || hardware.AvailableMiB() < largeBudgetMiB+reserve {
			return nil, errWholeCapacity
		}
	}
	if mode == localQ4 && hardware.AvailableMiB() < reserve+largeBudgetMiB {
		return nil, errWholeCapacity
	}
	var release func()
	if vulkan {
		var err error
		release, err = a.claimVulkan(ctx)
		if err != nil {
			return nil, err
		}
		if ctx.Err() != nil || !a.catalog.allowed(m.id) || !pressureOK() || hardware.AvailableMiB() < largeBudgetMiB+reserve {
			release()
			return nil, errWholeCapacity
		}
	}
	e, err := startPiped(cmd, stop)
	if err != nil {
		if release != nil {
			release()
		}
		return nil, err
	}
	if release != nil {
		go func() { <-e.done; release() }()
	}
	go func() {
		ticker := time.NewTicker(100 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-process.Done():
				return
			case <-ticker.C:
				footprint := footprintOf(e.process)
				if footprint == 0 || footprint > largeBudgetMiB*MiB || !pressureOK() || hardware.AvailableMiB() < reserve || !a.catalog.allowed(m.id) {
					stop()
					return
				}
			}
		}
	}()
	capacity := uint16(largeContext)
	if mode == batchQ4Long || mode == localQ4 {
		capacity = longContext
	}
	init := binary.LittleEndian.AppendUint16([]byte{m.code, first, end}, capacity)
	if skip > 0 {
		init = binary.LittleEndian.AppendUint16(init, skip)
	}
	_, err = e.largeStep(init, 1)
	if err != nil {
		stop()
		<-e.done
		return nil, err
	}
	started = true
	return &modelUse{modelProcess: &modelProcess{engine: e, key: key, files: files}, ctx: ctx, detach: detach, released: make(chan struct{})}, nil
}

func (a *agent) watchLarge(s *session, e *engine) {
	<-e.done
	a.end(s, "Model session stopped. Check available memory on both computers.")
}

func (a *agent) largeReply(s *session, body []byte, expected int) ([]byte, error) {
	m := largeModels[body[1]]
	switch body[22] {
	case 0:
		status, _ := a.catalog.prepare(s.ctx, m.id)
		if status == 2 && s.vulkan {
			status = vulkanReadyStatus
		}
		return []byte{1, status}, nil
	case agentSubmit, agentCollect, agentPairSubmit, agentPairCollect:
		return a.agentReply(s, m, body)
	case batchStep:
		return s.compute.largeStep(body[largeHeader:], expected)
	case batchFinish:
		return []byte{1}, nil
	case 1, agentInit, agentPairInit, batchInit:
		// Reap the empty bank before loading any stage. This also invalidates the
		// old worker's exit callback. Revoking the grant still cancels both.
		budget := largeBudgetMiB
		if body[22] == agentPairInit {
			budget = agentPairBudgetMiB
		}
		a.mu.Lock()
		if s.Mib != budget || !a.authorizedLocked(s) || (s.compute == nil && !s.pendingVulkan()) || !a.canReserveLocked(budget, "catalog") {
			a.mu.Unlock()
			return nil, errUnavailable
		}
		old := s.compute
		s.compute = nil
		s.WorkerRSSBytes = 0
		a.mu.Unlock()
		if old != nil {
			old.cancel()
			select {
			case <-old.done:
			case <-time.After(5 * time.Second):
				return nil, errUnavailable
			}
		}
		if body[22] == agentPairInit {
			return a.openAgentPair(s, m, pairLengths(body))
		}
		first, mode := body[23], byte(0)
		if body[22] == batchInit {
			mode, first = first, 0
		}
		use, err := a.openLargeMode(s.ctx, m, first, m.layers, binary.BigEndian.Uint16(body[24:]), s, mode)
		if err != nil {
			return nil, err
		}
		a.mu.Lock()
		defer a.mu.Unlock()
		if !a.authorizedLocked(s) || !a.catalog.allowed(m.id) {
			use.cancel()
			return nil, errUnavailable
		}
		s.compute = use.engine
		if body[22] == agentInit || body[22] == batchInit {
			s.modelUses[0] = use
		}
		go a.watchUse(s, use)
		return []byte{1}, nil
	case 2:
		return s.compute.largeStep(body[largeHeader:], expected)
	}
	return nil, errProtocol
}
