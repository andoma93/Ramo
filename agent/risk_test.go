package main

import (
	"testing"
	"time"
)

func riskDesktop(t *testing.T, d *identity, links ...*network) *agent {
	t.Helper()
	a := settingsDesktop(d, links...)
	a.cluster = loadClusters(d)
	a.hardware.TotalMiB, a.hardware.AvailableMiB = 16384, 8192
	t.Cleanup(func() { a.resetLocked("") })
	return a
}

func TestRiskBudgetIsLive(t *testing.T) {
	a := riskDesktop(t, policyOwner(t))
	a.restoreManagedLocked()
	if !a.cluster.Managed || a.cluster.Risk != "medium-high" {
		t.Fatal("expected a medium-high default")
	}
	for risk, want := range map[string]int{"low": 2457, "medium": 3993, "medium-high": 5222, "high": 6144} {
		a.cluster.Risk = risk
		a.applyRiskLocked()
		if !validRisk(risk) || a.riskLimitLocked() != want || a.limit != want {
			t.Errorf("%s level got %d MiB, want %d", risk, a.limit, want)
		}
	}
	for _, risk := range []string{"", "HIGH", "unknown"} {
		a.cluster.Risk = risk
		if validRisk(risk) || a.riskLimitLocked() != 0 {
			t.Fatal("unknown level increased capacity")
		}
	}
	a.cluster.Risk = "high"
	a.hardware.TotalMiB, a.hardware.AvailableMiB = 131072, 131072
	if a.riskLimitLocked() != maxGrantMiB {
		t.Fatal("ignored protocol ceiling")
	}
	a.hardware.AvailableMiB = 16384
	if a.riskLimitLocked() != 0 {
		t.Fatal("offered the host reserve")
	}
	a.hardware.AvailableMiB = 16896
	a.applyRiskLocked()
	if a.limit != 512 {
		t.Fatal("capacity did not follow new headroom")
	}
	a.pressureSamples = 1
	a.applyRiskLocked()
	if a.riskLimitLocked() != 0 || a.canReserveLocked(1, "") {
		t.Fatal("accepted a request while under pressure")
	}
}

func TestRiskActiveGrantAndPressure(t *testing.T) {
	a := riskDesktop(t, policyOwner(t))
	a.restoreManagedLocked()
	s := a.newSession(randomID()+randomID(), "eth0", 4096, 60)
	a.in, s.State = s, "active"
	a.hardware.AvailableMiB = 4096
	a.applyRiskLocked()
	if a.limit < s.Mib || a.riskLimitLocked() != 1740 || !a.live(s) {
		t.Fatal("the grant was counted twice or the live capacity was overstated")
	}
	if !a.grantPolicyAllowsLocked(s.Mib) || a.grantPolicyAllowsLocked(s.Mib+1) {
		t.Fatal("the current worker must stay within its existing grant")
	}
	for i := 1; i <= 3; i++ {
		a.hardware.AvailableMiB = 2000
		a.applyPressureLocked(2000)
		if a.live(s) != (i < 3) || a.riskLimitLocked() != 0 {
			t.Fatalf("unexpected pressure handling at sample %d", i)
		}
	}
	if a.canReserveLocked(1, "blocks") {
		t.Fatal("the previous grant allowed a new allocation during pressure")
	}
}

func TestRiskAdmissionChecksActualBudget(t *testing.T) {
	a := riskDesktop(t, policyOwner(t))
	a.restoreManagedLocked()
	a.cluster.Risk = "low"
	// 2048 MiB total minus a 512 MiB reserve, at 40%, fits at most
	// 614 MiB. A stale, larger snapshot or offer must never override it.
	a.hardware.TotalMiB = 2048
	a.limit = maxGrantMiB
	a.offer, a.enabled["eth0"] = true, true
	s := a.newSession(randomID()+randomID(), "eth0", 615, 60)
	a.in, s.State = s, "pending"
	a.approveLocked(s, command{Op: "allow", Id: s.Id, Mib: s.Mib, Seconds: s.Seconds}, false)
	if s.State != "pending" || a.limit > 614 {
		t.Fatal("approved an oversized request")
	}
	s.State = "waiting"
	a.limit = maxGrantMiB
	if a.admitLocked(s) {
		t.Fatal("activated a stale offer above the current risk allowance")
	}
}

func TestRiskDesktopRestore(t *testing.T) {
	d := policyOwner(t)
	one, two := savedLink("one"), savedLink("two")
	one.auto, two.auto = true, true
	a := riskDesktop(t, d, one, two)
	a.action(command{Op: "restore"})
	if !a.browse || !a.offer || len(a.enabled) != 2 || a.limit != 5222 {
		t.Fatal("expected automatic offering on eligible links")
	}
	a.action(command{Op: "configure", SaveSettings: true, Links: []string{"one"}, Limit: 1})
	if !a.offer || !a.browse || a.limit != 5222 || !a.enabled["one"] || a.enabled["two"] {
		t.Fatal("manual flags or stale limits overrode managed capacity")
	}
	a.resetLocked("")
	b := riskDesktop(t, d, one, two)
	b.hardware.AvailableMiB = 4096
	b.action(command{Op: "restore"})
	if !b.offer || !b.browse || b.limit != 1740 || !b.enabled["one"] || b.enabled["two"] {
		t.Fatal("restored a stale budget or a removed interface")
	}
	b.action(command{Op: "reset", SaveSettings: true})
	c := riskDesktop(t, d, one, two)
	c.action(command{Op: "restore"})
	if c.offer || c.browse || len(c.enabled) != 0 {
		t.Fatal("explicit stop was lost on restart")
	}
}

func TestRiskMigrationPreservesSelection(t *testing.T) {
	for _, tc := range []struct{ browse, offer bool }{{true, false}, {false, true}, {true, true}, {false, false}} {
		d := policyOwner(t)
		a := settingsDesktop(d, savedLink("one"), savedLink("two"))
		a.enabled["one"], a.browse, a.offer, a.limit = true, tc.browse, tc.offer, 32
		a.saveSettingsLocked()
		b := riskDesktop(t, d, savedLink("one"), savedLink("two"))
		b.restoreManagedLocked()
		connected := tc.browse || tc.offer
		if b.offer != connected || b.browse != connected || b.enabled["one"] != connected || b.enabled["two"] || b.limit != 5222 {
			t.Fatal("unexpected legacy migration", tc)
		}
		missing := riskDesktop(t, d, savedLink("two"))
		missing.restoreManagedLocked()
		if missing.restoring != nil {
			missing.restoring.until = time.Now().Add(-time.Millisecond)
			missing.resumeNetworksLocked()
		}
		if missing.offer || missing.browse || len(missing.enabled) != 0 {
			t.Fatal("a missing network was replaced by a different one")
		}
	}
}

func TestRiskPreservesFixedControllerAndSDK(t *testing.T) {
	for _, kind := range []string{"desktop", "sdk", "temporary"} {
		a := riskDesktop(t, policyOwner(t), savedLink("test"))
		a.caller = kind
		if kind != "desktop" {
			a.restoreManagedLocked()
		}
		a.configureManagedLocked(command{Limit: 2048, Links: []string{"test"}, Offer: kind == "desktop"})
		a.applyRiskLocked()
		if a.cluster.Managed || a.limit != 2048 || a.browse || a.offer != (kind == "desktop") || a.riskLimitLocked() != 2048 {
			t.Fatalf("changed standalone policy for %s", kind)
		}
		if a.canReserveLocked(2049, "") {
			t.Fatal("exceeded fixed controller cap")
		}
	}
}

func TestRiskInvalidSettingsFailClosed(t *testing.T) {
	n := savedLink("one")
	n.auto = true
	a := riskDesktop(t, policyOwner(t), n)
	a.cluster.invalid = true
	a.restoreManagedLocked()
	if !a.cluster.Managed || a.offer || a.browse || a.riskLimitLocked() != 0 {
		t.Fatal("unreadable preferences must not restore an offer")
	}
	a.configureManagedLocked(command{Links: []string{"one"}, Offer: true, Limit: maxGrantMiB})
	if a.offer || a.browse || a.canReserveLocked(1, "") {
		t.Fatal("manual settings bypassed invalid preferences")
	}
}

func TestRiskChangePersistsWithoutReset(t *testing.T) {
	d := policyOwner(t)
	n := savedLink("one")
	n.auto = true
	a := riskDesktop(t, d, n)
	a.action(command{Op: "restore"})
	// Supply a display address without opening any real interfaces.
	n.listening = "192.0.2.1"
	s := a.newSession(randomID()+randomID(), "one", 4096, 60)
	a.in, s.State = s, "active"
	a.action(command{Op: "setRisk", Risk: "low", Fingerprint: d.fingerprint})
	if !a.live(s) || a.limit < s.Mib || !a.offer || !a.enabled["one"] || a.snapshot().Cluster.CapacityMiB != 0 {
		t.Fatal("changing the risk level disrupted the current grant or advertised a busy node")
	}
	a.endLocked(s, "")
	if v := a.snapshot(); v.Cluster.Risk != "low" || v.Cluster.CapacityMiB != 2457 || v.Limit != 2457 {
		t.Fatal("next offer didn't follow the new risk level")
	}
	a.action(command{Op: "reset"})
	a.action(command{Op: "restore"})
	if a.offer || a.browse {
		t.Fatal("a second restore undid a temporary safety stop")
	}
	b := riskDesktop(t, d, savedLink("one"))
	b.links["one"].auto = true
	b.action(command{Op: "restore"})
	if !b.offer || b.cluster.Risk != "low" || b.limit != 2457 {
		t.Fatal("lost the saved risk level across restart")
	}
}

func TestRiskDesktopOptInAfterSkippedRestore(t *testing.T) {
	for _, tc := range []struct {
		save    bool
		risk    string
		managed bool
	}{
		{false, "high", false},
		{true, "", false},
		{true, "high", true},
	} {
		d := policyOwner(t)
		a := riskDesktop(t, d, savedLink("one"))
		a.action(command{Op: "setRisk", Risk: "low", Fingerprint: d.fingerprint})
		a.action(command{Op: "reset"}) // Safety stop at startup. No restore was sent.
		a.action(command{Op: "configure", SaveSettings: tc.save, Risk: tc.risk, Limit: 2048, Links: []string{"one"}, Offer: true})
		if a.cluster.Risk != "low" || a.cluster.Managed != tc.managed || a.browse != tc.managed || !a.offer {
			t.Fatalf("unexpected desktop policy after opt-in %+v", tc)
		}
		if tc.managed && a.limit != 2457 || !tc.managed && a.limit != 2048 {
			t.Fatalf("wrong capacity for %+v", tc)
		}
	}
}
