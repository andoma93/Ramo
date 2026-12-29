package main

import (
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

// Recheck on admission, independently from the earlier route advertisement.
// Fixed sharing limits govern incoming work only. Local inference still
// respects host headroom and the selected risk level.
func (a *agent) metalPairLocked(incoming bool) bool {
	if a.cluster == nil || a.cluster.invalid || a.vulkan != "" || !validExpertHelper(a.expert) || a.pressureSamples > 0 {
		return false
	}
	percent, limit := riskPercent("medium-high"), maxGrantMiB
	if a.managedRisk() {
		percent = riskPercent(a.cluster.Risk)
	} else if incoming {
		percent, limit = 100, a.limit
	}
	return fitsMetalPair(a.hardware.TotalMiB, hardware.AvailableMiB(), metalWorkingSetMiB(),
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
	if a.team.local > 0 && (worker.Slots < 2 || !a.metalPairLocked(false)) {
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
