package main

// Percentages apply to free headroom after the host reserve and the protocol
// ceiling. Even the highest setting cannot spend the host's reserve.
func riskPercent(risk string) int {
	switch risk {
	case "low":
		return 40
	case "medium":
		return 65
	case "medium-high":
		return 85
	case "high":
		return 100
	default:
		return 0
	}
}

func validRisk(risk string) bool { return riskPercent(risk) != 0 }

func (a *agent) managedRisk() bool {
	return a.cluster != nil && a.cluster.Managed && a.caller == "desktop" && a.me != nil && a.me.path != ""
}

// Enforce a fixed controller's limit immediately. A managed desktop's
// displayed limit may be stale. canReserveLocked checks a fresh sample
// before approval and activation, and the active session stays bounded.
func (a *agent) grantPolicyAllowsLocked(mib int) bool {
	if !a.managedRisk() {
		return mib <= a.limit
	}
	if a.cluster.invalid || !validRisk(a.cluster.Risk) {
		return false
	}
	return a.in == nil || a.in.State != "active" || mib <= a.in.Mib
}

func (a *agent) riskCapacityLocked(b memoryBudget) int {
	if !a.managedRisk() {
		return min(b.MaximumMiB, max(0, a.limit))
	}
	if a.cluster.invalid {
		return 0
	}
	return b.MaximumMiB * riskPercent(a.cluster.Risk) / 100
}

// The offer is an estimate. Admission samples the machine again before it
// accepts a request and once more before the worker becomes available.
func (a *agent) riskLimitLocked() int {
	return a.riskCapacityLocked(a.currentBudgetLocked())
}

// The v3 settings and diagnostics formats require a positive limit. At zero
// capacity the grant checks below still reject every request. Keep the
// existing grant's size while it is live so its own allocations do not
// invalidate the lease. Host pressure and revocation always take priority.
func (a *agent) applyRiskLocked() {
	if !a.managedRisk() {
		return
	}
	a.limit = max(1, a.riskLimitLocked())
	if s := a.in; s != nil && s.State == "active" {
		a.limit = max(a.limit, s.Mib)
	}
}

// A persistent desktop enters managed mode on restore or when explicitly
// saving a network selection after startup prevented an automatic restore.
// Standalone providers that configure a fixed budget keep their policy.
func (a *agent) enableManagedLocked() {
	if a.cluster == nil || a.caller != "desktop" || a.me == nil || a.me.path == "" {
		return
	}
	if a.cluster.Risk == "" {
		a.cluster.Risk = "medium-high"
	}
	a.cluster.Managed = true
	a.applyRiskLocked()
}

func (a *agent) restoreManagedLocked() {
	a.enableManagedLocked()
	if a.managedRisk() && (a.cluster.invalid || !validRisk(a.cluster.Risk)) {
		a.notice = "Check your saved cluster settings before connecting."
		return
	}
	a.restoreSettingsLocked()
}

func (a *agent) configureManagedLocked(c command) {
	// The field is an explicit opt-in only. A stale network command must
	// never override the persisted risk level. Only setRisk changes it.
	if c.SaveSettings && validRisk(c.Risk) {
		a.enableManagedLocked()
	}
	if !a.managedRisk() {
		a.configureLocked(c)
		return
	}
	if !a.settingsReadyLocked() || a.cluster.invalid || !validRisk(a.cluster.Risk) {
		a.resetLocked("Check your saved permissions and risk level before connecting.")
		return
	}
	c.Browse = len(c.Links) > 0
	c.Offer = c.Browse
	c.Limit = max(1, a.riskLimitLocked())
	a.configureLocked(c)
	a.applyRiskLocked()
}
