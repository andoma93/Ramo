package main

import (
	"context"
	"encoding/binary"
	"os"
	"slices"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
)

// A helper can outlive a request. Its grant, cancellation callback, prompt,
// answer channel and attention state must never follow it to the next one.
const modelIdleTTL = 60 * time.Second

type modelKey struct {
	mode        byte
	model       largeModel
	first, end  byte
	helper, pin string
}

type modelProcess struct {
	*engine
	key   modelKey
	files []os.FileInfo
}

// A new entry for every return prevents an old timeout from retiring a
// process which has since been claimed, used and parked again.
type idleModel struct {
	*modelProcess
	ready   chan struct{}
	expires time.Time
	timer   *time.Timer
}

// A use is never shared, even when two agents run on one grant.
type modelUse struct {
	*modelProcess
	ctx      context.Context
	detach   func() bool
	released chan struct{}
	reused   bool
}

func (p *modelProcess) bind(ctx context.Context, reused bool) *modelUse {
	return &modelUse{p, ctx, context.AfterFunc(ctx, p.cancel), make(chan struct{}), reused}
}

func (p *modelProcess) close() {
	p.cancel()
	<-p.done
}

// Both helpers use a private length-framed pipe. Reset accepts only an
// offset, never model paths or prompt tokens. Kill on a stalled ack.
func (p *modelProcess) reset(skip uint16) bool {
	timer := time.AfterFunc(2*time.Second, p.cancel)
	request, size := binary.LittleEndian.AppendUint16([]byte{0x52}, skip), 1
	if p.key.mode != 0 && p.key.mode != localQ4 {
		request, size = batchFrame(), stepReply
		binary.LittleEndian.PutUint16(request, 0)
		binary.LittleEndian.PutUint16(request[6:], 0)
	}
	_, err := p.largeStep(request, size)
	return timer.Stop() && err == nil
}

func sameWeights(old, current []os.FileInfo) bool {
	return len(old) > 0 && slices.EqualFunc(old, current, func(x, y os.FileInfo) bool {
		return os.SameFile(x, y) && x.Size() == y.Size() && x.ModTime().Equal(y.ModTime())
	})
}

// Idle entries are owned by the desktop, protected by a.mu. Never wait for
// pipe I/O or for a process exit while holding that lock.
func (a *agent) evictLocked(idle *idleModel) {
	if i := slices.Index(a.idle, idle); i >= 0 {
		a.idle = slices.Delete(a.idle, i, i+1)
		idle.timer.Stop()
		if a.team != nil {
			delete(a.team.metal, idle.modelProcess)
		}
		idle.cancel()
	}
}

func (a *agent) purgeIdleLocked() {
	for len(a.idle) > 0 {
		a.evictLocked(a.idle[len(a.idle)-1])
	}
}

func (a *agent) expireModel(idle *idleModel) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.evictLocked(idle)
}

func (a *agent) registerIdleLocked(p *modelProcess) *idleModel {
	idle := &idleModel{modelProcess: p, ready: make(chan struct{}), expires: time.Now().Add(modelIdleTTL)}
	idle.timer = time.AfterFunc(modelIdleTTL, func() { a.expireModel(idle) })
	a.idle = append(a.idle, idle)
	return idle
}

// Available memory excludes the local Metal workers' physical footprint.
// Only account for the part of each stage's budget already in use by that
// exact stage. Always leave a full helper budget free above the host reserve.
// Never apply this adjustment to advertised capacity or incoming grants.
func (a *agent) fitsWarmStagesLocked(m largeModel, available int, footprint func(*os.Process) uint64) bool {
	total := a.hardware.TotalMiB
	reserve := wholeReserveMiB(total)
	if len(a.idle) != 2 || total < reserve+2*largeBudgetMiB || available < reserve+largeBudgetMiB {
		return false
	}
	split := m.localBoundary()
	needed := reserve + 2*largeBudgetMiB
	// runLocal always parks prefix then suffix in a single handoff.
	for i, idle := range a.idle {
		key := idle.key
		if key.pin != "" || key.model != m || key.helper != a.expert || idle.process == nil ||
			!time.Now().Before(idle.expires) ||
			i == 0 && (key.first != 0 || key.end != split) ||
			i == 1 && (key.first != split || key.end != m.layers) {
			return false
		}
		select {
		case <-idle.ready:
		default:
			return false
		}
		select {
		case <-idle.done:
			return false
		default:
		}
		bytes := footprint(idle.process)
		if bytes == 0 || bytes > largeBudgetMiB*MiB {
			return false
		}
		needed -= int(bytes / MiB)
	}
	return available >= needed
}

// Only a local full-model Q4 process can reclaim its own measured
// allocation. A new process always requires the full budget up front.
func fitsLocalQ4(available, reserve int, p *modelProcess) bool {
	if p == nil || p.process == nil || p.key.mode != localQ4 || p.key.pin != "" || available < reserve || p.key.model != largeModels[vulkanModelCode] || p.key.first != 0 || p.key.end != p.key.model.layers {
		return false
	}
	return fitsQ4Reuse(available, reserve, wholeFootprint(p.process))
}

func fitsQ4Reuse(available, reserve int, used uint64) bool {
	return available >= reserve && used > 0 && used <= largeBudgetMiB*MiB && available+int(used/MiB) >= reserve+largeBudgetMiB
}

func (a *agent) checkIdleLocked(available int) {
	warmPair := false
	minimum := wholeReserveMiB(a.hardware.TotalMiB) + 2*largeBudgetMiB
	if len(a.idle) == 2 && available < minimum {
		m := a.idle[0].key.model
		warmPair = a.fitsWarmStagesLocked(m, available, wholeFootprint) ||
			a.team != nil && a.team.metal[a.idle[0].modelProcess] && a.team.metal[a.idle[1].modelProcess] &&
				available+a.residentModeMiBLocked(m, a.idle[0].key.mode, available, wholeFootprint) >= minimum
	}
	for _, idle := range slices.Clone(a.idle) {
		key := idle.key
		select {
		case <-idle.done:
			a.evictLocked(idle)
			continue
		default:
		}
		if !time.Now().Before(idle.expires) || !a.catalog.readyForReuse(key.model.id) ||
			!warmPair && available < wholeReserveMiB(a.hardware.TotalMiB)+len(a.idle)*largeBudgetMiB &&
				!(len(a.idle) == 1 && fitsLocalQ4(available, wholeReserveMiB(a.hardware.TotalMiB), idle.modelProcess)) ||
			key.pin != "" && (!a.offer || !a.trustsLocked(key.pin)) ||
			key.pin == "" && (!a.browse || !a.settingsReadyLocked()) {
			a.evictLocked(idle)
		}
	}
}

// Only keep compatible full workers or the two complementary local stages.
// Revalidate the model files before passing a new request to a warm worker.
func (a *agent) takeIdle(key modelKey, files []os.FileInfo) *idleModel {
	a.mu.Lock()
	defer a.mu.Unlock()
	var found *idleModel
	for _, idle := range slices.Clone(a.idle) {
		k := idle.key
		matching := k.model == key.model && k.helper == key.helper && k.pin == key.pin && sameWeights(idle.files, files)
		if !matching || !time.Now().Before(idle.expires) || (k != key && !(k.end == key.first || k.first == key.end)) {
			a.evictLocked(idle)
			continue
		}
		if k == key && found == nil {
			found = idle
			idle.timer.Stop()
			i := slices.Index(a.idle, idle)
			a.idle = slices.Delete(a.idle, i, i+1)
		}
	}
	return found
}

// The releasing task may still be clearing its KV cache. Never issue a new
// command until the clear is acknowledged, even on an immediate reconnect.
func (idle *idleModel) resume(ctx context.Context, skip uint16) *modelUse {
	use := idle.bind(ctx, true)
	select {
	case <-ctx.Done():
	case <-idle.done:
	case <-idle.ready:
		if ctx.Err() == nil && idle.reset(skip) {
			return use
		}
	}
	use.detach()
	idle.close()
	return nil
}

func (a *agent) canParkLocked(s *session, u *modelUse) bool {
	available, reserve := hardware.AvailableMiB(), wholeReserveMiB(a.hardware.TotalMiB)
	if u.ctx.Err() != nil || a.caller != "desktop" || !a.catalog.readyForReuse(u.key.model.id) ||
		a.remoteRestartReadyLocked() || a.pressureSamples != 0 || hardware.Pressure() ||
		available < reserve+largeBudgetMiB && !(s == nil && fitsLocalQ4(available, reserve, u.modelProcess)) {
		return false
	}
	if s == nil {
		return a.in == nil && a.browse && a.cluster != nil && !a.cluster.invalid && a.settingsReadyLocked()
	}
	return s.Automatic && s.Trusted && s.Unlimited && s.Fingerprint == u.key.pin &&
		s.catalogApproved && a.authorizedLocked(s) && a.trustsLocked(s.Fingerprint)
}

// A provider prepares the handoff while the grant is still valid. The
// client may close immediately after reading the final bytes. Checkout
// remains blocked until both delivery and the reset are successful.
func (a *agent) parkModels(s *session, uses ...*modelUse) []*idleModel {
	a.mu.Lock()
	defer a.mu.Unlock()
	for _, u := range uses {
		if !a.canParkLocked(s, u) {
			return nil
		}
	}
	for i, u := range uses {
		if !u.detach() {
			for _, prev := range uses[:i] {
				prev.cancel()
			}
			return nil
		}
	}
	// Both workers of a paired grant must hand off before the requester's
	// next close event. Never wait for one reset while the other is attached.
	limit := 2
	if a.vulkan != "" || s != nil && s.Mib < agentPairBudgetMiB {
		limit = 1
	}
	var pending []*idleModel
	for _, u := range uses {
		close(u.released)
		for len(a.idle) >= limit {
			a.evictLocked(a.idle[0])
		}
		pending = append(pending, a.registerIdleLocked(u.modelProcess))
	}
	return pending
}

func (a *agent) completeHandoff(pending []*idleModel, delivered bool) {
	for _, idle := range pending {
		if !delivered || !idle.reset(0) {
			idle.cancel()
			a.expireModel(idle)
			continue // A concurrent checkout can only observe process exit.
		}
		close(idle.ready)
	}
}

func (a *agent) watchUse(s *session, u *modelUse) {
	select {
	case <-u.released:
		return
	case <-u.done:
		select {
		case <-u.released:
			return
		default:
			a.end(s, "Model session stopped. Check available memory on both computers.")
		}
	}
}

func (a *agent) parkProvider(s *session) []*idleModel {
	if s.modelUses[1] != nil {
		return a.parkModels(s, s.modelUses[:]...)
	}
	if u := s.modelUses[0]; u != nil {
		return a.parkModels(s, u)
	}
	return nil
}

func (a *agent) finishLocal(completed bool, uses ...*modelUse) {
	if completed {
		if pending := a.parkModels(nil, uses...); len(pending) > 0 {
			a.completeHandoff(pending, true)
			return
		}
	}
	for _, u := range uses {
		u.detach()
		u.close()
	}
}
