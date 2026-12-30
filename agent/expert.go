package main

import (
	"bufio"
	"context"
	"encoding/binary"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"time"
)

const (
	expertMinMiB      = 384
	stageMinMiB       = 448
	stageLayerBytes   = 350511616
	stageRowBytes     = 4096 // 2048 BF16 values
	stageContext      = 4096
	expertMarker      = 0xa7
	expertStart       = 30 * time.Second
	expertStep        = 25 * time.Second
	expertTimed       = 7 // Opt-in bank evaluation with a provider-side duration.
	expertTimingBytes = 8
)

// The fixed bank size is charged in full as soon as initialization succeeds.
// Runtime, transfer buffers, and accelerator overhead are additional.
type expertBank struct {
	continuous                batchBudget
	largeCode, largeSplit     byte
	largePosition, largeLimit uint16
	pairLengths               [2]uint16
	wholeOrder, wholePhase    byte
	coords                    string // Immutable layer/expert byte pairs in physical slot order.
	catalog                   byte
	slots                     int
	size, remaining           int
	width, top                int
	// A stage owns complete layers and an ordered KV cache. The existing
	// expert-only bank has neither.
	layers, nextOffset int
}

// Keep the runtime and KV margin in the required grant. Used records only
// the uploaded weight reservation, including before upload completion.
func (bank expertBank) minimumMiB() int {
	return [...]int{expertMinMiB, stageMinMiB, 768, 1120, 1440}[bank.layers]
}

// Both agents validate the same transition before sending any bytes to
// the next hop. The worker validates the numeric tensors and routing IDs.
// Return the proposed next state and the exact expected reply length.
func (bank expertBank) plan(work string, body []byte) (expertBank, int, error) {
	stage := work == "stage"
	if !mlxWorkload(work) || len(body) == 0 || len(body) > chunk+1 ||
		(bank.size != 0 && (bank.layers != 0) != stage) {
		return bank, 0, errProtocol
	}
	if work == "catalog" {
		if body[0] == largeOp || bank.largeCode != 0 {
			return bank.planLarge(body)
		}
		if body[0] == wholeOp || bank.wholePhase != 0 {
			return bank.planWhole(body)
		}
		switch body[0] {
		case cachePrepare, cacheLoad, cacheRows, cacheTimedRows, cachePatch:
			return bank.planCached(body)
		case 3, expertTimed:
			if bank.catalog != 1 || bank.slots != 128 {
				return bank, 0, errProtocol
			}
		case 4:
			if bank.catalog == 0 {
				return bank, 0, errProtocol
			}
		default:
			return bank, 0, errProtocol
		}
	} else if bank.catalog != 0 || bank.largeCode != 0 {
		return bank, 0, errProtocol
	}
	switch body[0] {
	case 1: // Initialize one catalog layout.
		if stage || len(body) != 2 || bank.size != 0 {
			return bank, 0, errProtocol
		}
		switch body[1] {
		case 1:
			bank = expertBank{size: 221184, width: 128, top: 2}
		case 2:
			bank = expertBank{size: 339738624, width: 2048, top: 8}
		default:
			return bank, 0, errProtocol
		}
		bank.remaining = bank.size
	case 5: // One to four consecutive full Qwen3 layers.
		if !stage || len(body) != 2 || bank.size != 0 || body[1] < 1 || body[1] > 4 {
			return bank, 0, errProtocol
		}
		layers := int(body[1])
		size := layers * stageLayerBytes
		bank = expertBank{layers: layers, size: size, remaining: size}
	case 2: // Append exactly the next chunk.
		n := min(chunk, bank.remaining)
		if n == 0 || len(body) != 1+n {
			return bank, 0, errProtocol
		}
		bank.remaining -= n
	case 3, expertTimed: // BF16 activations, byte expert IDs and BF16 router weights.
		if stage || bank.size == 0 || bank.remaining != 0 || len(body) < 2 {
			return bank, 0, errProtocol
		}
		rows := int(body[1])
		if rows < 1 || rows > 32 || len(body) != 2+rows*(bank.width*2+3*bank.top) {
			return bank, 0, errProtocol
		}
		size := 1 + rows*bank.width*2
		if body[0] == expertTimed {
			size += expertTimingBytes
		}
		return bank, size, nil
	case 6: // Offset zero starts a new sequence, otherwise append exactly.
		if !stage || bank.layers == 0 || bank.remaining != 0 || len(body) < 4 {
			return bank, 0, errProtocol
		}
		rows, offset := int(body[1]), int(binary.BigEndian.Uint16(body[2:4]))
		if rows < 1 || rows > 32 || (offset != 0 && offset != bank.nextOffset) ||
			offset+rows > stageContext || len(body) != 4+rows*stageRowBytes {
			return bank, 0, errProtocol
		}
		bank.nextOffset = offset + rows
		return bank, 1 + rows*stageRowBytes, nil
	case 4: // Release the complete bank before loading another.
		if len(body) != 1 || bank.size == 0 || bank.remaining != 0 {
			return bank, 0, errProtocol
		}
		bank = expertBank{}
	default:
		return bank, 0, errProtocol
	}
	return bank, 1, nil
}

func writeExpert(w io.Writer, body []byte) error {
	if len(body) == 0 || len(body) > chunk+1 {
		return errProtocol
	}
	frame := make([]byte, 5+len(body))
	frame[0] = expertMarker
	binary.BigEndian.PutUint32(frame[1:], uint32(len(body)))
	copy(frame[5:], body)
	n, err := w.Write(frame)
	if err == nil && n != len(frame) {
		return io.ErrShortWrite
	}
	return err
}

// A zero expected length denotes a request. Responses always start with
// a success marker and must match the request's exact output shape.
func readExpert(r io.Reader, expected int) ([]byte, error) {
	var h [5]byte
	if _, err := io.ReadFull(r, h[:]); err != nil {
		return nil, err
	}
	n := binary.BigEndian.Uint32(h[1:])
	if h[0] != expertMarker || n == 0 || n > chunk+1 || (expected != 0 && int(n) != expected) {
		return nil, errProtocol
	}
	body := make([]byte, n)
	if _, err := io.ReadFull(r, body); err != nil {
		return nil, err
	}
	if expected != 0 && body[0] != 1 {
		return nil, errProtocol
	}
	return body, nil
}

// The only production caller supplies os.Executable() for the desktop
// agent. Never search PATH, a working directory or a user-selected folder.
func bundledExpert(agentPath string) string {
	dir := filepath.Dir(agentPath)
	contents := filepath.Dir(dir)
	if !expertSupported || !filepath.IsAbs(agentPath) || filepath.Clean(agentPath) != agentPath ||
		filepath.Base(agentPath) != "ramo-agent" || filepath.Base(dir) != "MacOS" ||
		filepath.Base(contents) != "Contents" || filepath.Ext(filepath.Dir(contents)) != ".app" {
		return ""
	}
	if info, err := os.Lstat(agentPath); err != nil || !info.Mode().IsRegular() {
		return ""
	}
	return filepath.Join(contents, "Helpers", "RamoExpert.app", "Contents", "MacOS", "ramo-expert")
}

func (a *agent) spawnExpert(parent context.Context, deadline time.Time) (*engine, error) {
	// Recheck after the peer accepts. A missing or replaced helper never
	// falls back to another executable.
	if !validExpertHelper(a.expert) {
		return nil, errWorkload
	}
	ctx, stop := leaseContext(parent, deadline)
	cmd := exec.CommandContext(ctx, a.expert)
	cmd.Dir = "/"
	cmd.Env = []string{}
	return superviseEngine(cmd, stop, expertStart)
}

func (a *agent) startExperts(s *session) {
	ok := a.startCompute(s)
	a.mu.Lock()
	defer a.mu.Unlock()
	if !ok || !a.live(s) || s != a.in {
		a.endLocked(s, "MLX worker unavailable. No Qwen3 session granted.")
		return
	}
	a.providerReadyLocked(s)
	a.changed()
}

func (e *engine) expert(body []byte, expected int) ([]byte, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	// Also interrupt a child stalled in a pipe write or waiting for Metal.
	timer := time.AfterFunc(expertStep, e.cancel)
	if err := writeExpert(e.in, body); err != nil {
		timer.Stop()
		return nil, err
	}
	reply, err := readExpert(e.out, expected)
	if !timer.Stop() {
		return nil, errUnavailable
	}
	return reply, err
}

// Timed envelopes are stripped before the frame reaches the native helper.
func timedHelperOp(op byte) byte {
	switch op {
	case expertTimed:
		return 3
	case cacheTimedRows:
		return cacheRows
	default:
		return 0
	}
}

// Only the provider sees the two endpoints of this monotonic interval.
// Include pipe I/O and helper execution, excluding network I/O. The helper
// always receives the original opcode and never supplies timing metadata.
func (e *engine) expertReply(body []byte, expected int) ([]byte, error) {
	op := timedHelperOp(body[0])
	if op == 0 {
		return e.expert(body, expected)
	}
	body[0] = op // This validated frame belongs to the provider.
	start := time.Now()
	reply, err := e.expert(body, expected-expertTimingBytes)
	elapsed := time.Since(start)
	if err != nil {
		return nil, err
	}
	if elapsed <= 0 || elapsed > expertStep {
		return nil, errUnavailable
	}
	result := make([]byte, expected)
	result[0] = reply[0]
	binary.BigEndian.PutUint64(result[1:], uint64(elapsed))
	copy(result[1+expertTimingBytes:], reply[1:])
	return result, nil
}

func (a *agent) planExpert(s *session, body []byte) (expertBank, int, error) {
	return a.planQueuedExpert(s, body, false)
}

// The two-link requester can validate one row ahead on its other lane.
func (a *agent) planQueuedExpert(s *session, body []byte, ahead bool) (expertBank, int, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	offset := 0
	if ahead {
		if s == nil || s.promptLinks == nil {
			return expertBank{}, 0, errProtocol
		}
		offset = 1
	}
	return a.planExpertLocked(s, body, offset)
}

// Only the requester can plan past outstanding prompt acknowledgements.
// Advancing this local copy never publishes an unconfirmed KV position.
func (a *agent) planExpertLocked(s *session, body []byte, offset int) (expertBank, int, error) {
	if !a.live(s) || s.State != "active" || !mlxWorkload(s.Workload) || !validWork(s.Workload, s.Adaptive, s.Mib) {
		return expertBank{}, 0, errWorkload
	}
	if s.Workload == "catalog" && (!s.Trusted || !s.Unlimited || s == a.in && (!s.catalogApproved || !a.authorizedLocked(s))) {
		return expertBank{}, 0, errWorkload
	}
	if s.vulkan && (s != a.in || !s.validVulkanOperation(body)) {
		return expertBank{}, 0, errWorkload
	}
	if len(body) > 0 && body[0] == wholeOp && (s.Mib != wholeBudgetMiB ||
		!a.catalog.allowed(qwenModel) || (s != a.in && (a.caller != "sdk" || a.sdkLinks == nil))) {
		return expertBank{}, 0, errWorkload
	}
	current := s.bank
	if offset != 0 {
		if offset < 0 || offset >= maxPromptWindow || s == a.in || !isPromptStep(body) || current.largeCode == 0 ||
			int(current.largePosition)+offset >= int(current.largeLimit)-maxAnswer {
			return expertBank{}, 0, errProtocol
		}
		current.largePosition += uint16(offset)
	}
	next, n, err := current.plan(s.Workload, body)
	if err != nil {
		return expertBank{}, 0, err
	}
	if body[0] == largeOp {
		m := largeModels[body[1]]
		budget := largeBudgetMiB
		if body[22] >= batchInit && s == a.in && (!s.vulkan || !s.Automatic || a.caller != "desktop") {
			return expertBank{}, 0, errWorkload
		}
		if next.pairLengths[0] != 0 {
			budget = agentPairBudgetMiB
			if s == a.in && (s.vulkan || !s.Automatic || a.caller != "desktop") {
				return expertBank{}, 0, errWorkload
			}
		}
		if s.Mib != budget || s.Caller != "sdk" || !a.catalog.allowed(m.id) ||
			s != a.in && (a.sdkLinks == nil || !s.Reconnect) {
			return expertBank{}, 0, errWorkload
		}
	}
	if next.minimumMiB() > s.Mib || next.size > s.Mib*MiB {
		return expertBank{}, 0, errWorkload
	}
	if s == a.in && (body[0] == 1 || body[0] == 5 || body[0] == 2) {
		// Check before initialization, at least every 32 MiB or second of
		// uploads, and on the last chunk. Only subtract already-acknowledged
		// whole MiB, so the remaining weights and full KV margin still fit.
		written := s.bank.size - s.bank.remaining
		if written%(32*MiB) == 0 || next.remaining == 0 || !time.Now().Before(s.uploadCheck) {
			if !a.authorizedLocked(s) || !a.canReserveLocked(next.minimumMiB()-written/MiB, s.Workload) {
				a.endLocked(s, "Access or available memory changed. Qwen3 upload stopped.")
				return expertBank{}, 0, errUnavailable
			}
			s.uploadCheck = time.Now().Add(time.Second)
		}
	}
	return next, n, nil
}

// Operations are serial per lease. Publish the new accounting only after
// a successful response and a second check of the original permission.
func (a *agent) commitExpert(s *session, bank expertBank) bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	if !a.live(s) || (bank.pairLengths[0] != 0 || bank.continuous.mode != 0) && s == a.in &&
		(!a.authorizedLocked(s) || !a.catalog.allowed(largeModels[bank.largeCode].id)) {
		return false
	}
	s.bank = bank
	if s.Used != bank.size {
		s.Used = bank.size
		a.changed()
	}
	return true
}

func (a *agent) serveExperts(c net.Conn, s *session) {
	a.serveExpertStream(c, s, 0)
}

// secondaryRows is zero on the existing, general data channel. The extra
// connection may carry only its exact count of odd numbered prompt rows.
func (a *agent) serveExpertStream(c net.Conn, s *session, secondaryRows int) bool {
	in := bufio.NewReader(c)
	for i := 0; secondaryRows == 0 || i < secondaryRows; i++ {
		// The caller may be idle between generations. Once a frame arrives,
		// limit how long the worker can be held by a partial request.
		c.SetReadDeadline(s.deadline)
		if _, err := in.Peek(1); err != nil {
			return false
		}
		c.SetReadDeadline(minTime(s.deadline, time.Now().Add(timeout)))
		body, err := readExpert(in, 0)
		if err != nil {
			return false
		}
		done, ok := a.promptTurn(s, body, secondaryRows > 0)
		if !ok {
			return false
		}
		bank, expected, err := a.planExpert(s, body)
		if err != nil {
			return false
		}
		var reply []byte
		if body[0] != largeOp {
			a.mu.Lock()
			a.purgeIdleLocked()
			a.mu.Unlock()
		}
		if body[0] == wholeOp {
			a.serveWhole(c, in, s, body)
			return false
		}
		if body[0] == largeOp {
			reply, err = a.largeReply(s, body, expected)
		} else if s.Workload == "catalog" {
			reply, err = a.catalogReply(s, body, expected)
		} else {
			reply, err = s.compute.expertReply(body, expected)
		}
		if err != nil || !a.commitExpert(s, bank) {
			return false
		}
		var pending []*idleModel
		if body[0] == largeOp && (body[22] == batchFinish || (body[22] == agentCollect || body[22] == agentPairCollect) && reply[1] != 0) {
			pending = a.parkProvider(s)
		}
		c.SetWriteDeadline(minTime(s.deadline, time.Now().Add(timeout)))
		err = writeExpert(c, reply)
		a.completeHandoff(pending, err == nil)
		if err != nil {
			return false
		}
		if done != nil {
			close(done)
		}
	}
	return true
}

func (a *agent) expertCall(s *session, body []byte) ([]byte, error) {
	bank, expected, err := a.planExpert(s, body)
	if err != nil {
		return nil, err
	}
	if body[0] == largeOp && body[22] == 0 {
		a.mu.Lock()
		if !s.attached && s.promptLinks == nil {
			s.promptLinks = &promptLinks{}
		}
		a.mu.Unlock()
	}
	if err := a.ensureData(s); err != nil {
		return nil, err
	}
	limit := expertStep + timeout
	if body[0] == wholeOp || body[0] == largeOp {
		limit = 90 * time.Second
	}
	if body[0] == largeOp && (body[22] == agentInit || body[22] == agentPairInit || body[22] == batchInit) {
		// Offline verification may read an entire checkpoint from SSD.
		limit = 5 * time.Minute
	}
	s.data.SetDeadline(minTime(s.deadline, time.Now().Add(limit)))
	awaitingGroup := body[0] == wholeOp && body[23] >= 1 && body[23] <= 3
	if awaitingGroup {
		a.mu.Lock()
		s.wholePending = body[23]
		a.mu.Unlock()
		defer func() {
			a.mu.Lock()
			s.wholePending = 0
			a.mu.Unlock()
		}()
	}
	var start time.Time
	timed := timedHelperOp(body[0]) != 0
	if timed {
		start = time.Now()
	}
	if err := writeExpert(s.data, body); err != nil {
		return nil, err
	}
	reply, err := readExpert(s.data, expected)
	if err != nil {
		if awaitingGroup {
			// The separate TLS data socket may close just before the control
			// channel reports a rejected group. Never retry or return data.
			select {
			case <-s.ctx.Done():
			case <-time.After(time.Second):
			}
		}
		return nil, err
	}
	if body[0] == largeOp && body[22] == agentPairCollect &&
		(reply[agentReplySize] != 1 || (reply[1] == 0) != (reply[agentReplySize+1] == 0)) {
		return nil, errProtocol // A pair always completes together.
	}
	if timed {
		// The requester measures the enclosing socket exchange on its own
		// clock. Only the local SDK sees this second duration.
		elapsed := time.Since(start)
		provider := binary.BigEndian.Uint64(reply[1:])
		if elapsed <= 0 || elapsed > expertStep+timeout || provider == 0 ||
			provider > uint64(expertStep) || provider > uint64(elapsed) {
			return nil, errProtocol
		}
		const offset = 1 + expertTimingBytes
		result := make([]byte, len(reply)+expertTimingBytes)
		copy(result, reply[:offset])
		binary.BigEndian.PutUint64(result[offset:], uint64(elapsed))
		copy(result[offset+expertTimingBytes:], reply[offset:])
		reply = result
	}
	if !a.commitExpert(s, bank) {
		return nil, errUnavailable
	}
	return reply, nil
}
