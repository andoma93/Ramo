package main

import (
	"bytes"
	"encoding/json"
	"net"
	"net/netip"
	"os"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"
)

func savedLink(name string, prefixes ...string) *network {
	n := &network{iface: net.Interface{Name: name, HardwareAddr: net.HardwareAddr{2, 0, 0, 0, 0, 1}}}
	for _, p := range prefixes {
		n.prefixes = append(n.prefixes, netip.MustParsePrefix(p))
	}
	return n
}

func settingsDesktop(d *identity, links ...*network) *agent {
	a := newAgent(d, "")
	a.caller, a.restorable = "desktop", true
	a.links = make(map[string]*network)
	for _, n := range links {
		a.links[n.iface.Name] = n
	}
	return a
}

func TestNetworkSettingsContext(t *testing.T) {
	d, pin := policyWithGrant(t, workload("allow", "blocks", "", 1, false))
	n := savedLink("adapter", "fd00::1/64", "10.0.0.3/24", "fe80::1/64")
	a := settingsDesktop(d, n)
	// Exercise both active roles without opening sockets on the test host.
	a.enabled["adapter"], a.browse, a.offer, a.limit = true, true, true, 1536
	a.saveSettingsLocked()
	raw, err := readSettings(d.path + ".networks")
	var p networkPreferences
	if err != nil || strictJSON(raw, &p) != nil || !p.valid(d.fingerprint, raw) {
		t.Fatal("incomplete or non-private settings")
	}
	for _, unexpected := range []string{"adapter", "fd00", "10.0.", "fe80", n.iface.HardwareAddr.String(), pin, a.run} {
		if bytes.Contains(raw, []byte(unexpected)) {
			t.Fatalf("network file contains %q", unexpected)
		}
	}
	same := savedLink("adapter", "10.0.0.5/24", "fe80::2/64", "fd00::2/64", "fd00::3/64")
	c := p.selection(map[string]*network{"adapter": same})
	if !c.Browse || !c.Offer || c.Limit != 1536 || !slices.Equal(c.Links, []string{"adapter"}) {
		t.Fatal("changed host addresses lost the saved roles")
	}
	for _, changed := range []*network{
		savedLink("adapter", "fd00::1/64", "10.0.1.3/24"),
		savedLink("new", "fd00::1/64", "10.0.0.3/24"),
		savedLink("adapter", "fe80::1/64"),
	} {
		if c := p.selection(map[string]*network{changed.iface.Name: changed}); c.Offer || c.Browse || len(c.Links) > 0 {
			t.Fatal("changed network would have started discovery")
		}
	}
	same.iface.HardwareAddr[5]++
	if c := p.selection(map[string]*network{"adapter": same}); c.Offer {
		t.Fatal("replaced adapter would have resumed sharing")
	}
}

func TestNetworkSettingsStartup(t *testing.T) {
	d := policyOwner(t)
	first, second := savedLink("one", "fe80::1/64"), savedLink("two", "fd00::1/64")
	a := settingsDesktop(d, first, second)
	a.action(command{Op: "configure", SaveSettings: true, Links: []string{"one", "two"}, Limit: 2048})
	a.action(command{Op: "reset"}) // Safety pause or normal shutdown.
	b := settingsDesktop(d, savedLink("one", "fe80::2/64"))
	b.action(command{Op: "restore"})
	if b.restoring == nil || len(b.enabled) != 0 || b.limit != 2048 {
		t.Fatal("missing second link should get a startup grace period")
	}
	b.restoring.until = time.Now().Add(-time.Millisecond)
	b.resumeNetworksLocked()
	if b.restoring != nil || !b.enabled["one"] || b.enabled["two"] || !strings.Contains(b.notice, "skipped") {
		t.Fatal("expected only the unchanged link and a missing-link notice")
	}
	b.links["two"] = second
	b.resumeNetworksLocked()
	b.action(command{Op: "restore"})
	if b.enabled["two"] {
		t.Fatal("restored a late link after the one startup attempt")
	}
	b.action(command{Op: "reset"})
	c := settingsDesktop(d, first)
	c.action(command{Op: "restore"})
	c.links["two"] = second
	c.resumeNetworksLocked()
	if !c.enabled["one"] || !c.enabled["two"] || c.browse || c.offer || c.limit != 2048 {
		t.Fatal("partial startup overwrote the missing link or enabled a disabled role")
	}
	c.action(command{Op: "reset", SaveSettings: true}) // Stop all.
	stopped := settingsDesktop(d, first, second)
	stopped.action(command{Op: "restore"})
	if stopped.limit != 2048 || len(stopped.enabled) != 0 || stopped.offer || stopped.browse || stopped.restoring != nil {
		t.Fatal("Stop all failed to clear the saved selection or lost the limit")
	}
}

func TestNetworkSettingsCancellation(t *testing.T) {
	d := policyOwner(t)
	n := savedLink("one", "fd00::1/64")
	a := settingsDesktop(d, n)
	a.action(command{Op: "configure", SaveSettings: true, Links: []string{"one"}, Limit: 256})
	a.action(command{Op: "reset"})
	for _, stop := range []func(*agent){
		func(b *agent) { b.action(command{Op: "reset"}) },
		func(b *agent) { b.action(command{Op: "configure", Limit: 128}) },
		func(b *agent) { b.pressureSamples = 1 },
		func(b *agent) { b.accessError = "unsaved decisions" },
		func(b *agent) { b.restoring.until = time.Now().Add(-time.Minute) },
		func(b *agent) { b.in = &session{} },
		func(b *agent) { a.action(command{Op: "reset", SaveSettings: true}) },
	} {
		b := settingsDesktop(d)
		b.action(command{Op: "restore"})
		if b.restoring == nil {
			t.Fatal("missing startup selection")
		}
		stop(b)
		b.links["one"] = n
		b.resumeNetworksLocked()
		if b.restoring != nil || b.enabled["one"] {
			t.Fatal("startup resumed after a stop, decision change or active session")
		}
	}
}

func TestNetworkSettingsFailClosed(t *testing.T) {
	d := policyOwner(t)
	path := d.path + ".networks"
	a := settingsDesktop(d)
	a.limit = 17
	a.saveSettingsLocked()
	raw, err := readSettings(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, change := range []func(*agent){
		func(b *agent) { b.caller = "temporary" },
		func(b *agent) { b.caller = "sdk" },
		func(b *agent) { b.me.path = "" },
	} {
		b := settingsDesktop(d)
		change(b)
		b.limit = 99
		b.restoreSettingsLocked()
		b.saveSettingsLocked()
		got, err := readSettings(path)
		if err != nil || b.limit != 99 || !bytes.Equal(raw, got) {
			t.Fatal("unexpected access to desktop preferences")
		}
	}
	var invalid networkPreferences
	if json.Unmarshal(raw, &invalid) != nil {
		t.Fatal("cannot read test settings")
	}
	invalid.Offer = true
	noLinks, _ := json.Marshal(invalid)
	for _, data := range [][]byte{
		noLinks, bytes.Replace(raw, []byte(d.fingerprint), []byte(loadRecord(generate()).fingerprint), 1),
		bytes.Replace(raw, []byte(`"limit":17`), []byte(`"limit":0`), 1),
		bytes.Replace(raw, []byte(`"offer":false`), []byte(`"offer":true,"offer":false`), 1),
	} {
		if !replacePrivate(path, data) {
			t.Fatal("cannot write invalid settings")
		}
		b := settingsDesktop(d)
		b.limit = 99
		b.restoreSettingsLocked()
		if b.restoring != nil || b.limit != 99 || !strings.Contains(b.notice, "Could not read") {
			t.Fatal("unsafe or malformed preferences accepted")
		}
	}
	if runtime.GOOS != "windows" {
		if !replacePrivate(path, raw) || os.Chmod(path, 0644) != nil {
			t.Fatal("cannot simulate public settings")
		}
		if _, err := readSettings(path); err == nil {
			t.Fatal("accepted public network preferences")
		}
	}
}

func TestNetworkSettingsStopWithStaleDecisions(t *testing.T) {
	d := policyOwner(t)
	path := d.path + ".networks"
	for _, stale := range []func(*agent){
		func(b *agent) { b.known = nil },
		func(b *agent) { b.accessError = "unsaved" },
		func(b *agent) {
			if !replacePrivate(d.path, []byte("{}")) {
				t.Fatal("cannot simulate a concurrent change")
			}
		},
	} {
		a := settingsDesktop(d, savedLink("one", "fd00::1/64"))
		a.enabled["one"], a.offer = true, true
		a.saveSettingsLocked()
		if _, err := readSettings(path); err != nil {
			t.Fatal("missing initial saved offer")
		}
		stale(a)
		a.action(command{Op: "reset", SaveSettings: true})
		if _, err := os.Lstat(path); !os.IsNotExist(err) || !strings.Contains(a.notice, "could not be saved") {
			t.Fatal("stale pairing left an earlier offer in place")
		}
	}
	if err := os.Mkdir(path, 0700); err != nil {
		t.Fatal(err)
	}
	b := settingsDesktop(d)
	b.action(command{Op: "reset", SaveSettings: true})
	if !strings.Contains(b.notice, "Earlier choices may return") {
		t.Fatal("failed save and retirement omitted the restart warning")
	}
	if info, err := os.Stat(path); err != nil || !info.IsDir() {
		t.Fatal("removed an unexpected object at the preferences path")
	}
}

func TestAutomaticLANEligibility(t *testing.T) {
	n := net.Interface{Name: "en0", Index: 42, HardwareAddr: net.HardwareAddr{2, 0, 0, 0, 0, 1},
		Flags: net.FlagUp | net.FlagRunning | net.FlagBroadcast | net.FlagMulticast}
	for _, tc := range []struct {
		addresses []string
		eligible  bool
	}{
		{[]string{"192.168.10.2/24"}, true},
		{[]string{"10.0.0.3/24", "2001:db8::1/64"}, true},
		{[]string{"169.254.1.3/16"}, true},
		{[]string{"fe80::2/64"}, true},
		{[]string{"fd00::2/64"}, true},
		{[]string{"203.0.113.1/24", "fe80::1/64"}, false},
		{[]string{"203.0.113.1/24", "10.0.0.3/24"}, false},
		{[]string{"2001:db8::1/64", "fe80::1/64"}, false},
		{[]string{"100.64.10.1/24"}, false},
		{[]string{"127.0.0.1/8"}, false},
		{[]string{"10.0.0.1/0"}, false},
		{nil, false},
	} {
		if automaticLAN(n, savedLink("x", tc.addresses...).prefixes) != tc.eligible {
			t.Errorf("unexpected automatic selection for %v", tc.addresses)
		}
	}
	for _, flag := range []net.Flags{net.FlagLoopback, net.FlagPointToPoint, net.FlagUp, net.FlagRunning, net.FlagBroadcast, net.FlagMulticast} {
		altered := n
		altered.Flags ^= flag
		if automaticLAN(altered, savedLink("x", "10.1.2.3/24").prefixes) {
			t.Errorf("unexpected automatic selection for flags %v", altered.Flags)
		}
	}
	if runtime.GOOS == "darwin" {
		for _, id := range []string{"en0", "en12", "bridge0"} {
			n.Name = id
			if !lanAdapter(n) {
				t.Errorf("rejected LAN adapter %s", id)
			}
		}
		for _, id := range []string{"en", "enX", "en0.11", "bridge100", "vmenet0", "utun3", "awdl0"} {
			n.Name = id
			if lanAdapter(n) {
				t.Errorf("unexpected automatic adapter %s", id)
			}
		}
	}
}

func TestNetworkSettingsAutomaticFirstLaunch(t *testing.T) {
	d := policyOwner(t)
	// No addresses are needed once inventory has established eligibility.
	// An empty prefix list makes configure skip multicast in this fixture.
	one, two, excluded := savedLink("one"), savedLink("two"), savedLink("virtual")
	one.auto, two.auto = true, true
	a := settingsDesktop(d, one, two, excluded)
	a.action(command{Op: "restore"})
	if len(a.enabled) != 2 || !a.enabled["one"] || !a.enabled["two"] || a.offer || !a.browse {
		t.Fatal("fresh desktop did not start in browse-only mode on the available LANs")
	}
	raw, err := readSettings(d.path + ".networks")
	var p networkPreferences
	if err != nil || strictJSON(raw, &p) != nil || !p.valid(d.fingerprint, raw) || !p.Automatic || p.Offer {
		t.Fatal("initial preferences were not saved as browse-only")
	}
	one.auto = false
	if c := p.selection(a.links); !slices.Equal(c.Links, []string{"two"}) {
		t.Fatal("a formerly eligible LAN remained automatic")
	}
	one.auto = true
	a.action(command{Op: "reset"})
	a.action(command{Op: "restore"})
	if len(a.enabled) != 0 || a.browse {
		t.Fatal("a safety reset restarted automatic browsing")
	}
	late := savedLink("late")
	late.auto = true
	b := settingsDesktop(d, one, two, late)
	b.action(command{Op: "restore"})
	if !b.browse || b.offer || b.enabled["late"] || len(b.enabled) != 2 {
		t.Fatal("a later interface changed the initial selection on relaunch")
	}
	b.action(command{Op: "configure", Limit: 128, Links: []string{"two"}, SaveSettings: true})
	b.action(command{Op: "reset"})
	c := settingsDesktop(d, one, two, late)
	c.action(command{Op: "restore"})
	if c.browse || c.offer || len(c.enabled) != 1 || !c.enabled["two"] {
		t.Fatal("explicit deselection and disabled browsing must override automatic settings")
	}
	c.action(command{Op: "reset", SaveSettings: true})
	stopped := settingsDesktop(d, one, two, late)
	stopped.action(command{Op: "restore"})
	if len(stopped.enabled) != 0 || stopped.offer || stopped.browse {
		t.Fatal("automatic browsing overrode Stop all")
	}
}

func TestNetworkSettingsAutomaticSafety(t *testing.T) {
	d := policyOwner(t)
	n := savedLink("one")
	n.auto = true
	for _, block := range []func(*agent){
		func(a *agent) { a.pressureSamples = 1 },
		func(a *agent) { a.caller = "temporary" },
		func(a *agent) { a.caller = "sdk" },
		func(a *agent) { a.sdkEnabled = true },
		func(a *agent) { a.openCodeEnabled = true },
		func(a *agent) { a.in = &session{} },
		func(a *agent) { a.known = nil },
		func(a *agent) { a.accessError = "unsaved decisions" },
	} {
		a := settingsDesktop(d, n)
		block(a)
		a.restoreSettingsLocked()
		if a.browse || a.offer || len(a.enabled) != 0 {
			t.Fatal("unexpected automatic discovery")
		}
		if _, err := os.Lstat(d.path + ".networks"); !os.IsNotExist(err) {
			t.Fatal("wrote settings outside a normal desktop launch")
		}
	}
	a := settingsDesktop(d, n)
	a.known = nil
	a.saveSettingsLocked()
	b := settingsDesktop(d, n)
	b.action(command{Op: "restore"})
	if b.browse || len(b.enabled) != 0 {
		t.Fatal("retired settings were treated as a fresh desktop")
	}
}

func TestNetworkSettingsLostLANEligibility(t *testing.T) {
	current := savedLink("cable", "fe80::1/64")
	current.auto = true
	a := settingsDesktop(policyOwner(t), current)
	a.enabled["cable"], a.browse = true, true
	a.reconcileLocked(map[string]*network{"cable": savedLink("cable", "fe80::1/64")})
	if a.browse || a.offer || len(a.enabled) != 0 {
		t.Fatal("automatic browsing survived a change to an unsupported network")
	}
}
