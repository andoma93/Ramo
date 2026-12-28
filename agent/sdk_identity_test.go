package main

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

// A short path leaves room for the platform's Unix socket name.
func sdkOwner(t *testing.T) *identity {
	t.Helper()
	dir, err := os.MkdirTemp("", "ramo-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(dir) })
	d := loadRecord(generate())
	d.path = filepath.Join(dir, d.fingerprint+".json")
	return d
}

func sdkSwitch(a *agent, enable bool) {
	a.action(command{Op: "setSDK", Fingerprint: a.me.fingerprint, SDKEnabled: &enable})
}

func TestComputerSDKOptIn(t *testing.T) {
	d := sdkOwner(t)
	a := settingsDesktop(d)
	defer a.action(command{Op: "reset"})
	on := true
	a.action(command{Op: "setSDK", Fingerprint: randomID() + randomID(), SDKEnabled: &on})
	if s := a.snapshot(); s.SDKEnabled == nil || *s.SDKEnabled || s.SDKActive || a.sdkAllowed() {
		t.Fatal("consent without matching identity")
	}
	sdkSwitch(a, true)
	if s := a.snapshot(); s.SDKEnabled == nil || !*s.SDKEnabled || s.SDKActive || !a.sdkAllowed() {
		t.Fatal("should be enabled but paused without browsing")
	}
	next := settingsDesktop(d)
	if !next.sdkAllowed() {
		t.Fatal("lost SDK preference")
	}
	next.me.fingerprint = loadRecord(generate()).fingerprint
	if next.sdkAllowed() {
		t.Fatal("transferred permission after identity change")
	}
	if err := os.WriteFile(d.path+".sdk", []byte("sdk-computer-v1 "+d.fingerprint+"?"), 0600); err != nil {
		t.Fatal(err)
	}
	if a.sdkAllowed() {
		t.Fatal("accepted malformed opt-in")
	}
	sdkSwitch(a, false)
	if a.sdkAllowed() {
		t.Fatal("preference remained enabled")
	}
	for _, op := range []string{"setSDK", "trust", "restore", "forget", "block", "allow", "revokeAccess"} {
		if err := a.handle(context.Background(), query{command: command{Op: op, Fingerprint: d.fingerprint}}, &reply{}); err == nil {
			t.Fatal("SDK exposed desktop command", op)
		}
	}
	if err := a.handle(context.Background(), query{command: command{Op: "configure", SDKEnabled: &on, Limit: 1}}, &reply{}); err == nil {
		t.Fatal("enabled via SDK configuration")
	}
}

func TestComputerSDKBroker(t *testing.T) {
	d := sdkOwner(t)
	peer := loadRecord(generate()).fingerprint
	d.peers()
	d.access[peer] = trustedRule()
	if !d.save(map[string]bool{peer: false}) {
		t.Fatal("save")
	}
	a := settingsDesktop(d, savedLink("fixture", "10.1.1.2/24"))
	defer a.action(command{Op: "reset"})
	a.browse, a.enabled["fixture"] = true, true
	sdkSwitch(a, true)
	if !a.snapshot().SDKActive {
		t.Fatal(a.snapshot().Notice)
	}
	dir := filepath.Dir(d.path)
	if extra, err := openSDKBridge(dir); err == nil {
		extra.listener.Close()
		extra.lock.Close()
		t.Fatal("second desktop replaced live listener")
	}
	connect := func() net.Conn {
		t.Helper()
		path, err := sdkEndpoint(dir, false)
		if err != nil {
			t.Fatal(err)
		}
		conn, err := net.DialTimeout("unix", path, 3*time.Second)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { conn.Close() })
		conn.SetDeadline(time.Now().Add(8 * time.Second))
		return conn
	}
	check := func(conn net.Conn) {
		t.Helper()
		enc, dec := json.NewEncoder(conn), json.NewDecoder(conn)
		for i, op := range []string{"snapshot", "setSDK", "trust", "snapshot"} {
			if err := enc.Encode(query{Seq: uint64(i + 1), command: command{Op: op, Fingerprint: peer}}); err != nil {
				t.Fatal(err)
			}
			var r reply
			if err := dec.Decode(&r); err != nil {
				t.Fatal(err)
			}
			s := r.Screen
			if (r.Error == "") != (op == "snapshot") || !s.SDKComputer || !s.CallerPersistent || !s.SupportsReconnect || s.Persistent || s.Offer || s.Incoming != nil || s.SDKEnabled != nil || s.Fingerprint != d.fingerprint || s.Known == nil || len(s.Known) != 0 || len(s.Outgoings) != 0 || len(s.Links) != 0 || s.Alias != alias(a.run) {
				t.Fatal("wrong computer, exposed app state or command", op, r.Error)
			}
		}
	}
	closed := func(c net.Conn) {
		t.Helper()
		c.SetReadDeadline(time.Now().Add(3 * time.Second))
		if n, err := c.Read(make([]byte, 1)); n != 0 || err == nil || os.IsTimeout(err) {
			t.Fatal("client still connected", err)
		}
	}
	c1, c2 := connect(), connect()
	check(c1)
	check(c2)
	a.action(command{Op: "reset"})
	closed(c1)
	closed(c2)
	if a.snapshot().SDKActive || !a.sdkAllowed() {
		t.Fatal("reset did not pause")
	}
	a.mu.Lock()
	a.browse, a.enabled["fixture"] = true, true
	a.syncSDKLocked()
	a.mu.Unlock()
	c3 := connect()
	check(c3)
	sdkSwitch(a, false)
	closed(c3)
	if a.sdkAllowed() || !a.trustsLocked(peer) || !a.browse {
		t.Fatal("disabling changed unrelated trust or network choices")
	}
	if err := relaySDK(dir, strings.NewReader(""), io.Discard); err == nil {
		t.Fatal("relay found a disabled desktop")
	}
}

func TestComputerSDKPrivateEndpoint(t *testing.T) {
	d := sdkOwner(t)
	dir := filepath.Dir(d.path)
	path, err := sdkEndpoint(dir, true)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("preserve"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := openSDKBridge(dir); err == nil {
		t.Fatal("overwrote a regular file")
	}
	if data, err := os.ReadFile(path); err != nil || string(data) != "preserve" {
		t.Fatal("unexpected file removed")
	}
	if runtime.GOOS != "windows" {
		if err := os.Chmod(filepath.Dir(path), 0755); err != nil {
			t.Fatal(err)
		}
		if _, err := sdkEndpoint(dir, false); err == nil {
			t.Fatal("non-private directory accepted")
		}
	}
}

func TestComputerSDKScope(t *testing.T) {
	d := sdkOwner(t)
	n := savedLink("selected", "10.0.0.2/24")
	b := sdkBridge{links: map[string]string{"selected": n.networkKey(d.fingerprint)}, pins: map[string]bool{}}
	child := b.outbound(d, "", randomID())
	if !child.sdkLinkAllowed("selected", n) || child.sdkLinkAllowed("other", n) ||
		child.sdkLinkAllowed("selected", savedLink("selected", "10.2.0.1/24")) {
		t.Fatal("wrong adapter scope")
	}
	child.links = map[string]*network{"selected": n, "other": savedLink("other", "10.1.0.2/24")}
	child.action(command{Op: "configure", Limit: 1, Links: []string{"other", "selected"}})
	defer child.action(command{Op: "reset"})
	if s := child.snapshot(); len(s.Links) != 1 || !s.Links[0].Enabled || child.enabled["other"] {
		t.Fatal("selected a disabled adapter")
	}
	provider := newAgent(loadRecord(generate()), "")
	defer provider.action(command{Op: "reset"})
	r := provide(t, provider)
	for _, blocked := range []bool{false, true} {
		if blocked {
			b.pins[provider.me.fingerprint] = true
		}
		if c, _, err := child.connect(context.Background(), r, ""); err == nil {
			c.Close()
			t.Fatal("connected to unpaired or blocked peer")
		}
	}
	b.pins[provider.me.fingerprint] = false
	c, pin, err := child.connect(context.Background(), r, "")
	if err != nil || pin != provider.me.fingerprint {
		t.Fatal("paired computer unavailable", err)
	}
	c.Close()
}
