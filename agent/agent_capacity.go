package main

import (
	"os"

	"github.com/andoma93/Ramo/agent/dispatch"
	"github.com/andoma93/Ramo/agent/hardware"
)

// Use a field older agents already accept on the authenticated status reply.
// Discovery and the machine's name cannot grant a second execution slot.
const agentPairCapability = "metal-pair-v1"

// Each helper has a separate, supervised 2 GiB ceiling. Metal and the host
// share the same physical memory. Never add the GPU budget to available RAM.
func fitsMetalPair(total, available, metal, percent, limit int, pressure bool) bool {
	if pressure || metal < agentPairBudgetMiB || percent < 1 || percent > 100 || limit < agentPairBudgetMiB {
		return false
	}
	room := min(maxGrantMiB, max(0, min(total, available)-wholeReserveMiB(total)))
	return room*percent/100 >= agentPairBudgetMiB
}

// Keep the same memory accounting during checkout, execution and reset.
// A process may handle many requests but contributes its footprint once.
func (a *agent) trackAgent(p *modelProcess) {
	a.mu.Lock()
	team := a.team
	if team.metal == nil {
		team.metal = make(map[*modelProcess]bool)
	}
	team.metal[p] = true
	a.mu.Unlock()
	go func() {
		<-p.done
		a.mu.Lock()
		delete(team.metal, p)
		a.mu.Unlock()
	}()
}

// Only an existing local full-model worker can offset its own allocation.
// Keep room for one complete helper above the host reserve at all times.
func (a *agent) residentAgentMiBLocked(m largeModel, available int, read func(*os.Process) uint64) int {
	return a.residentModeMiBLocked(m, 0, available, read)
}

func (a *agent) residentModeMiBLocked(m largeModel, mode byte, available int, read func(*os.Process) uint64) int {
	if m.code == 0 || a.team == nil || available < wholeReserveMiB(a.hardware.TotalMiB)+largeBudgetMiB {
		return 0
	}
	want := modelKey{mode: mode, model: m, end: m.layers, helper: a.expert}
	credit, workers := 0, 0
	for p := range a.team.metal {
		if p.key != want || p.process == nil {
			continue
		}
		select {
		case <-p.done:
			continue
		default:
		}
		used := read(p.process)
		if used == 0 || used > largeBudgetMiB*MiB || workers >= 2 {
			return 0
		}
		credit += int(used / MiB)
		workers++
	}
	return credit
}

func (a *agent) metalPairLocked(incoming bool) bool {
	return a.metalPairForLocked(largeModel{}, incoming)
}

// Recheck on admission, independently from the earlier route advertisement.
// Fixed sharing limits govern incoming work only. Local inference still
// respects host headroom and the selected risk level.
func (a *agent) metalPairForLocked(m largeModel, incoming bool) bool {
	return a.metalPairModeLocked(m, incoming, 0)
}

func (a *agent) metalPairModeLocked(m largeModel, incoming bool, mode byte) bool {
	if a.cluster == nil || a.cluster.invalid || a.vulkan != "" || !validExpertHelper(a.expert) || a.pressureSamples > 0 {
		return false
	}
	percent, limit := riskPercent("medium-high"), maxGrantMiB
	if a.managedRisk() {
		percent = riskPercent(a.cluster.Risk)
	} else if incoming {
		percent, limit = 100, a.limit
	}
	available := hardware.AvailableMiB()
	if !incoming {
		available += a.residentModeMiBLocked(m, mode, available, wholeFootprint)
	}
	return fitsMetalPair(a.hardware.TotalMiB, available, metalWorkingSetMiB(),
		percent, limit, !wholeNormalPressure())
}

func (a *agent) dualMetalLocked() bool { return a.metalPairLocked(true) }

func (r clusterRoute) acceptsPair() bool {
	return r.paired && r.agents && !r.legacy && r.OS == "macOS" && r.GPU && r.MiB >= agentPairBudgetMiB
}

// Reserve before launching the helper. Count pending launches until process
// exit so simultaneous requests cannot both spend the last slot.
func (b *agentBatch) acquireLocal(m largeModel, worker dispatch.Worker) error {
	a := b.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	if !b.allowedLocked(m, "") {
		return errAgent
	}
	if a.team.local >= 2 {
		return dispatch.ErrUnavailable
	}
	if a.team.local > 0 && (worker.Slots < 2 || !a.metalPairModeLocked(m, false, localAgentMode(worker.Model))) {
		return dispatch.ErrSerial
	}
	a.team.local++
	a.changed()
	return nil
}

func (b *agentBatch) releaseLocal() {
	a := b.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	a.team.local--
	a.changed()
}
