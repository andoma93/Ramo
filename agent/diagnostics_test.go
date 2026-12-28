package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"strings"
	"testing"
	"time"
)

func diagnosticsSwitch(a *agent, enabled bool) {
	a.action(command{Op: "setDiagnostics", Fingerprint: a.me.fingerprint, DiagnosticsEnabled: &enabled})
}

func TestDiagnosticsConsent(t *testing.T) {
	d := policyOwner(t)
	a := settingsDesktop(d)
	check := func(want bool) {
		t.Helper()
		value := a.snapshot().DiagnosticsEnabled
		if value == nil || *value != want || a.diagnosticsAllowed() != want {
			t.Fatal("desktop and saved diagnostics consent differ")
		}
	}
	check(false)
	on := true
	a.action(command{Op: "setDiagnostics", Fingerprint: randomID() + randomID(), DiagnosticsEnabled: &on})
	a.action(command{Op: "setDiagnostics", Fingerprint: d.fingerprint})
	check(false)
	// Even a call into the desktop handler must not allow an SDK override.
	for _, c := range []command{
		{Op: "setDiagnostics", Fingerprint: d.fingerprint, DiagnosticsEnabled: &on},
		{Op: "setDiagnostics", Fingerprint: d.fingerprint},
		{Op: "snapshot", DiagnosticsEnabled: &on},
	} {
		if a.handle(t.Context(), query{command: c}, &reply{}) != errWorkload {
			t.Fatal("diagnostics control exposed through the SDK")
		}
	}
	check(false)
	diagnosticsSwitch(a, true)
	check(true)
	if a.offer || a.browse || a.sdkAllowed() || len(a.enabled) != 0 {
		t.Fatal("diagnostics implicitly started networking or SDK access")
	}
	a = settingsDesktop(d)
	a.diagnosticsEnabled = a.diagnosticsAllowed()
	check(true)
	a.accessError = "pending"
	diagnosticsSwitch(a, false)
	check(false)
	diagnosticsSwitch(a, true)
	check(false)
	if !replacePrivate(d.path+".diagnostics", []byte("capacity-v1 "+randomID()+randomID())) {
		t.Fatal("owner fixture")
	}
	check(false)
}

func diagnosticsPair(t *testing.T) (*agent, *agent, command) {
	t.Helper()
	requester, owner := loadRecord(generate()), policyOwner(t)
	known := owner.peers()
	known[requester.fingerprint] = false
	if !owner.save(known) {
		t.Fatal("pairing fixture")
	}
	b := settingsDesktop(owner)
	b.limit = 1
	r := provide(t, b)
	n := savedLink(r.link, "127.0.0.1/8")
	n.ctx = r.scope
	bridge := &sdkBridge{
		links: map[string]string{r.link: n.networkKey(requester.fingerprint)},
		pins:  map[string]bool{owner.fingerprint: false},
	}
	a := bridge.outbound(requester, "", randomID())
	a.links = map[string]*network{r.link: n}
	a.enabled[r.link], a.browse = true, true
	a.candidates[r.run] = &candidate{
		peerView: peerView{Id: r.run, Compatible: true, ProtocolVersion: protocolVersion},
		routes:   map[route]time.Time{r: time.Now().Add(time.Minute)}, last: time.Now(),
	}
	return a, b, command{Op: "capacitySnapshot", Peer: r.run, Link: r.link, Fingerprint: owner.fingerprint}
}

func readDiagnostics(t *testing.T, a *agent, c command, allowed bool) *capacitySnapshot {
	t.Helper()
	var response reply
	err := a.handle(t.Context(), query{command: c}, &response)
	if allowed && (err != nil || response.Capacity == nil) {
		t.Fatalf("no capacity response: %v", err)
	}
	if !allowed && (err != errUnavailable || response.Capacity != nil) {
		t.Fatal("expected an unavailable result without diagnostics")
	}
	return response.Capacity
}

func TestDiagnosticsLoopback(t *testing.T) {
	a, b, c := diagnosticsPair(t)
	readDiagnostics(t, a, c, false)
	diagnosticsSwitch(b, true)
	readDiagnostics(t, a, c, false) // paired but not trusted
	b.action(command{Op: "trust", Fingerprint: a.me.fingerprint})
	got := readDiagnostics(t, a, c, true)
	if got.LimitMiB != 1 || got.ReserveMiB != max(512, b.hardware.TotalMiB/8) {
		t.Fatal("missing low quota or host reserve")
	}
	if s := a.snapshot(); s.DiagnosticsEnabled != nil || s.Outgoing != nil || s.Connecting {
		t.Fatal("diagnostics created a session or exposed provider settings")
	}
	if s := b.snapshot(); s.Incoming != nil || s.WholeBenchmark != nil || len(s.Ended) != 0 {
		t.Fatal("diagnostics requested a grant, permit or worker")
	}
	b.mu.Lock()
	b.pressureSamples, b.limit = 1, 4082
	b.mu.Unlock()
	got = readDiagnostics(t, a, c, true)
	if !got.Pressure || got.MaximumMiB != 0 || got.LimitMiB != 4082 {
		t.Fatal("stale capacity or unreported memory pressure")
	}
	diagnosticsSwitch(b, false)
	readDiagnostics(t, a, c, false)
	diagnosticsSwitch(b, true)
	readDiagnostics(t, a, c, true)
	b.action(command{Op: "revokeAccess", Fingerprint: a.me.fingerprint})
	readDiagnostics(t, a, c, false)
	b.action(command{Op: "trust", Fingerprint: a.me.fingerprint})
	readDiagnostics(t, a, c, true)
	b.action(command{Op: "block", Fingerprint: a.me.fingerprint})
	readDiagnostics(t, a, c, false)
}

func TestDiagnosticsScope(t *testing.T) {
	a, b, c := diagnosticsPair(t)
	b.action(command{Op: "trust", Fingerprint: a.me.fingerprint})
	diagnosticsSwitch(b, true)
	for _, change := range []func(*command){
		func(q *command) { q.Peer = "" },
		func(q *command) { q.Link = "" },
		func(q *command) { q.Link = "other" },
		func(q *command) { q.Address = "127.0.0.1"; q.Port = 1 },
		func(q *command) { q.Fingerprint = "" },
		func(q *command) { q.Fingerprint = randomID() + randomID() },
	} {
		q := c
		change(&q)
		readDiagnostics(t, a, q, false)
	}
	// A second, also paired pin cannot authenticate the selected provider.
	q := c
	q.Fingerprint = randomID() + randomID()
	a.known[q.Fingerprint] = false
	readDiagnostics(t, a, q, false)
	a.caller = "temporary"
	readDiagnostics(t, a, c, false)
	a.caller = "sdk"
	links := a.sdkLinks
	a.sdkLinks = nil
	readDiagnostics(t, a, c, false)
	a.sdkLinks = links
	a.browse = false
	readDiagnostics(t, a, c, false)
	a.browse = true
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := a.handle(ctx, query{command: c}, &reply{}); !errors.Is(err, errUnavailable) {
		t.Fatal("canceled SDK broker")
	}
	b.mu.Lock()
	b.offer = false
	b.mu.Unlock()
	readDiagnostics(t, a, c, false)
	b.mu.Lock()
	b.offer, b.enabled[c.Link] = true, false
	b.mu.Unlock()
	readDiagnostics(t, a, c, false)
	b.mu.Lock()
	b.enabled[c.Link] = true
	b.mu.Unlock()
	readDiagnostics(t, a, c, true)
	if err := os.Remove(b.me.path + ".diagnostics"); err != nil {
		t.Fatal(err)
	}
	readDiagnostics(t, a, c, false)
}

func TestDiagnosticsWire(t *testing.T) {
	raw, err := json.Marshal(packet{Op: "identity"})
	if err != nil || strings.Contains(string(raw), "capacity") {
		t.Fatal("legacy handshake changed")
	}
	sample := `{"availableMiB":6187,"reserveMiB":2048,"maximumMiB":4139,"limitMiB":4082,"pressure":false}`
	var s capacitySnapshot
	if err := json.Unmarshal([]byte(sample), &s); err != nil || s.LimitMiB != 4082 {
		t.Fatal("valid snapshot", err)
	}
	for _, change := range [][2]string{
		{"6187", "-1"}, {"4139", "4200"}, {"4082", "0"}, {"4082", "65537"}, {"2048", "-1"},
		{"false", "true"}, {"false", "null"}, {`,"pressure":false`, ""}, {`"pressure"`, `"unknown"`},
	} {
		if json.Unmarshal([]byte(strings.Replace(sample, change[0], change[1], 1)), &s) == nil {
			t.Fatalf("accepted invalid diagnostic %q", change)
		}
	}
}
