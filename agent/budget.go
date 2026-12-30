package main

import (
	"github.com/andoma93/Ramo/agent/hardware"
	"github.com/andoma93/Ramo/agent/scheduler"
)

// This is a protocol safety ceiling on a single grant, not an estimate of
// the machine's usable memory. All runtime checks additionally apply.
const maxGrantMiB = scheduler.MaxGrantMiB

type memoryBudget struct {
	TotalMiB       int    `json:"totalMiB"`
	AvailableMiB   int    `json:"availableMiB"`
	ReserveMiB     int    `json:"reserveMiB"`
	LowMiB         int    `json:"lowMiB"`
	RecommendedMiB int    `json:"recommendedMiB"`
	MaximumMiB     int    `json:"maximumMiB"`
	PauseReason    string `json:"pauseReason,omitempty"`
}

func budgetFor(total, available int, pressure bool) memoryBudget {
	total = max(0, total)
	available = min(total, max(0, available))
	reserve := max(512, total/8)
	room := min(maxGrantMiB, max(0, available-reserve))
	reason := ""
	switch {
	case available == 0:
		reason = "unavailable"
	case room == 0:
		reason = "reserve"
	case pressure:
		reason = "pressure"
		room = 0
	}
	return memoryBudget{TotalMiB: total, AvailableMiB: available, ReserveMiB: reserve, PauseReason: reason,
		LowMiB: room * 4 / 10, RecommendedMiB: room * 7 / 10, MaximumMiB: room}
}

func (a *agent) currentBudgetLocked() memoryBudget {
	return budgetFor(a.hardware.TotalMiB, a.hardware.AvailableMiB, a.pressureSamples > 0)
}

func (a *agent) canReserveLocked(mib int, workload string) bool {
	if mib < 1 || mib > maxGrantMiB || !a.grantPolicyAllowsLocked(mib) {
		return false
	}
	// Never use the cached UI estimate to grant access. Both manual and
	// remembered requests are checked here and again at activation.
	a.hardware.AvailableMiB = hardware.AvailableMiB()
	b := budgetFor(a.hardware.TotalMiB, a.hardware.AvailableMiB, hardware.Pressure() || a.pressureSamples > 0)
	if mlxWorkload(workload) && b.AvailableMiB-mib < 512 {
		return false
	}
	a.applyRiskLocked()
	// A running worker can fill its existing grant, subject to the live
	// reserve. A new or pending grant must fit the current risk setting.
	if s := a.in; a.managedRisk() && s != nil && s.State == "active" {
		return mib <= b.MaximumMiB
	}
	return mib <= a.riskCapacityLocked(b)
}

// Small fluctuations must not kill a working session. Stop accepting
// work immediately, release a busy provider after three consecutive low
// readings, or immediately below half its reserve.
func (a *agent) applyPressureLocked(available int) {
	defer a.applyRiskLocked()
	b := budgetFor(a.hardware.TotalMiB, available, false)
	if available > b.ReserveMiB && !hardware.Pressure() {
		a.pressureSamples = 0
		return
	}
	a.pressureSamples = min(3, a.pressureSamples+1)
	a.purgeIdleLocked()
	if s := a.in; s != nil && (s.State == "active" || s.accepted) &&
		(a.pressureSamples >= 3 || available < b.ReserveMiB/2) {
		a.endLocked(s, "Sharing stopped to protect local memory. Request a new session when memory recovers.")
	}
}
