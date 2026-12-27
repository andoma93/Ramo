package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/zalando/go-keyring"
)

func TestIdentityStorage(t *testing.T) {
	keyring.MockInit()
	d := t.TempDir()
	// Exercise keyring and certificate loading without touching a desktop vault.
	r := generate()
	v, _ := json.Marshal(r)
	if err := keyring.Set(service, "device-v2", string(v)); err != nil {
		t.Fatal(err)
	}
	a := loadRecord(r)
	stored, e := keyring.Get(service, "device-v2")
	if e != nil || json.Unmarshal([]byte(stored), &r) != nil {
		t.Fatal("vault failure")
	}
	b := loadRecord(r)
	if a == nil || b == nil || a.fingerprint != b.fingerprint {
		t.Fatal("identity did not survive reload")
	}
	r.Seed = generate().Seed
	if loadRecord(r) != nil {
		t.Fatal("mismatched key")
	}
	a.path = filepath.Join(d, "peers.json")
	if !a.save(map[string]bool{b.fingerprint: true}) || !a.peers()[b.fingerprint] {
		t.Fatal("local decision not saved")
	}
	if !a.save(map[string]bool{}) || len(a.peers()) != 0 {
		t.Fatal("local decision not removed")
	}
	if os.WriteFile(a.path, []byte("{"), 0600) != nil || a.peers() != nil {
		t.Fatal("invalid decisions not detected")
	}
}

func TestIdentityChange(t *testing.T) {
	a, b := testAgent(t), testAgent(t)
	r := provide(t, b)
	// A valid but different device cannot use a route pinned during review.
	if c, _, e := a.connect(context.Background(), r, loadRecord(generate()).fingerprint); e == nil {
		c.Close()
		t.Fatal("changed certificate accepted")
	}
	if b.snapshot().Incoming != nil {
		t.Fatal("request appeared without verification")
	}
}

func TestReviewExpiry(t *testing.T) {
	a, b := testAgent(t), testAgent(t)
	in := review(t, a, b, provide(t, b), 1)
	b.mu.Lock()
	b.in.deadline = time.Now().Add(-1 * time.Second)
	b.mu.Unlock()
	b.action(command{Op: "allow", Id: in.Id, Mib: 1, Seconds: 60})
	if s := b.snapshot().Incoming; s == nil || s.State != "pending" || s.Remaining != 0 {
		t.Fatal("stale approval worked")
	}
}

func TestDeclineAndForget(t *testing.T) {
	a, b := testAgent(t), testAgent(t)
	route := provide(t, b)
	in := review(t, a, b, route, 2)
	b.action(command{Op: "close", Id: in.Id})
	waitFor(t, a, func(v screen) bool { return v.Outgoing == nil })
	if len(a.snapshot().Known)+len(b.snapshot().Known) != 0 {
		t.Fatal("decline remembered a device")
	}
	b.mu.Lock()
	b.lastPrompt = time.Time{}
	b.mu.Unlock()
	grant(t, a, b, route, 2)
	b.action(command{Op: "forget", Fingerprint: in.Fingerprint})
	waitFor(t, a, func(v screen) bool { return v.Outgoing == nil })
	if b.snapshot().Incoming != nil || len(b.snapshot().Known) > 0 {
		t.Fatal("forget left access behind")
	}
}

func TestOneIncomingRequest(t *testing.T) {
	a, b, c := testAgent(t), testAgent(t), testAgent(t)
	r := provide(t, b)
	in := review(t, a, b, r, 1)
	c.mu.Lock()
	c.startReviewLocked([]route{r}, command{Mib: 1, Seconds: 30})
	c.mu.Unlock()
	out := waitFor(t, c, func(v screen) bool { return v.Outgoing != nil }).Outgoing
	c.action(command{Op: "confirm", Id: out.Id})
	waitFor(t, c, func(v screen) bool { return v.Outgoing == nil })
	if b.snapshot().Incoming.Id != in.Id {
		t.Fatal("second request replaced a decision")
	}
}
