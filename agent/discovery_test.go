package main

import (
	"net"
	"net/netip"
	"slices"
	"strings"
	"testing"
	"time"

	mdns "github.com/libp2p/zeroconf/v2"
)

func TestDiscoveryAnnouncement(t *testing.T) {
	run := randomID()
	txt := discoveryText(run)
	peer, ok := discoveryPeer(txt)
	if !ok || !peer.Compatible || peer.Id != run || peer.ProtocolVersion != "3" ||
		peer.AppVersion != appVersion || peer.OS == "" || "ramo/"+peer.ProtocolVersion != protocol {
		t.Fatalf("unexpected announcement %v", txt)
	}
	expected := []string{"v=3", "run=" + run, "app=" + appVersion, "os=" + peer.OS}
	if peer.OSVersion != "" {
		expected = append(expected, "osv="+peer.OSVersion)
	}
	if !slices.Equal(txt, expected) {
		t.Fatal("unexpected information in DNS-SD")
	}
	for raw, expected := range map[string]string{
		"27.0.2": "27.0", "6.14.4-custom": "6.14", "11": "11", "": "", "6.build": "",
	} {
		if got := coarseRelease(raw); got != expected {
			t.Errorf("coarseRelease(%q) = %q, want %q", raw, got, expected)
		}
	}
}

func TestDiscoveryCompatibility(t *testing.T) {
	run := "run=" + randomID()
	legacy, ok := discoveryPeer([]string{run, "v=3"})
	if !ok || !legacy.Compatible || legacy.AppVersion != "" || legacy.OS != "" || legacy.OSVersion != "" {
		t.Fatal("legacy v3 announcements must remain usable with unknown software")
	}
	for _, v := range []string{"2", "4"} {
		peer, ok := discoveryPeer([]string{run, "v=" + v, "app=" + appVersion, "os=Linux", "osv=6.14"})
		if !ok || peer.Compatible || peer.ProtocolVersion != v || peer.OS != "Linux" || peer.OSVersion != "6.14" {
			t.Fatal("incompatible announcement was lost or eligible")
		}
	}
	for _, fields := range [][]string{
		{run}, {"v=3"}, {"run=bad", "v=3"}, {run, "v=03"}, {run, "v=3\n"},
		{run, "V=2", "v=3"}, {run, "v=3", run}, {run, "v=123456"},
	} {
		if _, ok := discoveryPeer(fields); ok {
			t.Errorf("accepted ambiguous announcement %v", fields)
		}
	}
	peer, ok := discoveryPeer([]string{run, "v=3", "app=7.8.9\n", "os=unknown", "osv=6.1", "trusted=true"})
	if !ok || !peer.Compatible || peer.OS != "" || peer.OSVersion != "" || peer.AppVersion != "" {
		t.Fatal("unsafe or unsupported hints leaked through")
	}
	peer, ok = discoveryPeer([]string{run, "v=3", "app=7.8.9", "APP=8.9.0", "os=macOS", "osv=15.6.1"})
	if !ok || !peer.Compatible || peer.OS != "macOS" || peer.OSVersion != "" || peer.AppVersion != "" {
		t.Fatal("ambiguous app or overly precise OS version accepted")
	}
}

func TestDiscoveryIncompatibleRoutes(t *testing.T) {
	a := newAgent(loadRecord(generate()), "")
	n := &network{iface: net.Interface{Name: "test"}, prefixes: []netip.Prefix{netip.MustParsePrefix("fd00::1/64")}}
	a.links = map[string]*network{"test": n}
	a.browse, a.enabled["test"] = true, true
	run := randomID()
	entry := &mdns.ServiceEntry{Port: 4242, Text: []string{"run=" + run, "v=2"}, AddrIPv6: []net.IP{net.ParseIP("fd00::2")}}
	a.recordLocked(*n, entry)
	peers := a.snapshot().Peers
	if len(peers) != 1 || !peers[0].Available || peers[0].Compatible || peers[0].ProtocolVersion != "2" {
		t.Fatalf("unexpected incompatible peer %v", peers)
	}
	req := command{Op: "request", Peer: run, Workload: "blocks", Mib: 1, Seconds: 10}
	if len(a.routesLocked(req)) != 0 {
		t.Fatal("incompatible candidate was selectable")
	}
	a.action(req)
	if !strings.Contains(a.snapshot().Notice, "Incompatible") {
		t.Fatal("desktop omitted incompatibility notice")
	}
	if a.handle(t.Context(), query{command: req}, &reply{}) == nil || a.snapshot().Connecting {
		t.Fatal("SDK attempted a connection to an incompatible peer")
	}
	manual := command{Op: "manual", Link: "test", Address: "fd00::2", Port: 4242}
	if len(a.routesLocked(manual)) != 1 {
		t.Fatal("an untrusted announcement suppressed manual TLS negotiation")
	}
	entry.Text = []string{"run=" + run, "v=3", "app=0.15.0", "os=Windows", "osv=11"}
	entry.AddrIPv6 = []net.IP{net.ParseIP("fd00::3")}
	a.recordLocked(*n, entry)
	routes := a.routesLocked(req)
	if len(routes) != 1 || routes[0].target.Addr() != netip.MustParseAddr("fd00::3") {
		t.Fatal("a protocol change retained an incompatible route")
	}
	peer := a.snapshot().Peers[0]
	if !peer.Compatible || peer.AppVersion != "0.15.0" || peer.OS != "Windows" || peer.OSVersion != "11" {
		t.Fatal("did not refresh display hints")
	}
	a.candidates[run].routes[routes[0]] = time.Now().Add(-time.Second)
	if a.snapshot().Peers[0].Available || len(a.routesLocked(req)) != 0 {
		t.Fatal("expired compatible route remained available")
	}
}
