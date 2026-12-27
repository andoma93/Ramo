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
