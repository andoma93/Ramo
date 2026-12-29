package main

import (
	"bytes"
	"context"
	"net"
	"net/netip"
	"testing"
	"time"
)

func testLink(id string) *network {
	return &network{iface: net.Interface{Name: id}, prefixes: []netip.Prefix{netip.MustParsePrefix("127.0.0.1/8")}}
}

// Two real TLS sessions over loopback. Only the local inventory is simulated.
func TestOneLinkRetired(t *testing.T) {
	a, b, c := testAgent(t), testAgent(t), testAgent(t)
	first, second := provide(t, b), provide(t, c)
	a.links = map[string]*network{"one": testLink("one"), "two": testLink("two")}
	a.action(command{Op: "configure", Links: []string{"one", "two"}, Limit: 1024})
	first.link, first.scope = "one", a.links["one"].ctx
	second.link, second.scope = "two", a.links["two"].ctx
	lost := connectWork(t, a, b, first, "blocks", 1, 1, false)
	kept := connectWork(t, a, c, second, "blocks", 1, 1, false)
	payload := []byte("surviving grant")
	for _, id := range []string{lost, kept} {
		invoke(t, a, query{command: command{Op: "allocate", Id: id}, Size: len(payload)})
		invoke(t, a, query{command: command{Op: "write", Id: id}, Size: len(payload), Block: 1, Data: payload})
	}
	a.mu.Lock()
	a.candidates["peer"] = &candidate{last: time.Now(), routes: map[route]time.Time{first: time.Now().Add(time.Minute), second: time.Now().Add(time.Minute)}}
	a.reconcileLocked(map[string]*network{"two": testLink("two")})
	a.mu.Unlock()
	v := a.snapshot()
	if len(v.Outgoings) != 1 || v.Outgoing.Id != kept || v.Ended[lost] == "" || len(v.Peers) != 1 || len(v.Peers[0].Links) != 1 || v.Peers[0].Links[0] != "two" {
		t.Fatal("unrelated grant or route lost")
	}
	waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
	if c, _, err := a.connect(context.Background(), first, b.me.fingerprint); err == nil {
		c.Close()
		t.Fatal("retired link was reused")
	}
	got := invoke(t, a, query{command: command{Op: "read", Id: kept}, Size: len(payload), Block: 1})
	if !bytes.Equal(got.Data, payload) {
		t.Fatal("surviving link lost its data")
	}
	a.action(command{Op: "configure", Links: []string{"two"}, Limit: 128})
	waitFor(t, c, func(v screen) bool { return v.Incoming == nil })
	if second.scope.Err() == nil || len(a.snapshot().Outgoings) != 0 {
		t.Fatal("reconfiguration retained an old route")
	}
}

func TestControlAndDataRetirement(t *testing.T) {
	a := newAgent(loadRecord(generate()), "")
	defer a.action(command{Op: "reset"})
	first, second := testLink("one"), testLink("two")
	a.links = map[string]*network{"one": first, "two": second}
	a.configureLocked(command{Links: []string{"one", "two"}, Limit: 1024})
	a.offer, a.browse = true, true
	for _, n := range []*network{first, second} {
		l, err := net.Listen("tcp4", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		n.listeners = []net.Listener{l}
	}
	oldListener := first.listeners[0]
	a.in = a.newSession("incoming", "one", 1, 60)
	a.in.Route = "two"
	data := a.newSession("data", "two", 1, 60)
	data.Route = "one"
	keep := a.newSession("keep", "two", 1, 60)
	a.out = []*session{data, keep}
	changed := testLink("one")
	changed.prefixes = []netip.Prefix{netip.MustParsePrefix("127.0.0.2/8")}
	a.reconcileLocked(map[string]*network{"one": changed, "two": testLink("two")})
	if a.in != nil || len(a.out) != 1 || a.out[0] != keep || !a.browse || !a.offer || a.enabled["one"] || !a.enabled["two"] {
		t.Fatal("a changed address must retire sessions on either channel only")
	}
	if oldListener.Close() == nil || len(second.listeners) != 1 || second.ctx.Err() != nil {
		t.Fatal("wrong listener retired")
	}
	a.reconcileLocked(map[string]*network{})
	if a.offer || a.browse || len(a.out) != 0 {
		t.Fatal("last link removed but still sharing")
	}
}

func TestWorkloadLinkPreference(t *testing.T) {
	stable := score{delay: 2 * time.Millisecond, jitter: time.Millisecond, speed: 30}
	bursty := score{delay: time.Millisecond, jitter: 5 * time.Millisecond, speed: 100}
	if !stable.betterThan(bursty, "moe") || !bursty.betterThan(stable, "blocks") || !bursty.betterThan(stable, "") {
		t.Fatal("unexpected route preference")
	}
}

func TestGenerationLinkRetirement(t *testing.T) {
	for _, tc := range []struct {
		name, control, data string
		keep                bool
	}{
		{"unrelated", "cable", "cable", true},
		{"control", "wifi", "cable", false},
		{"data", "cable", "wifi", false},
		{"selecting", "", "", false},
		{"local", "", "", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := newAgent(loadRecord(generate()), "")
			defer a.action(command{Op: "reset"})
			a.links = map[string]*network{"wifi": testLink("wifi"), "cable": testLink("cable")}
			a.configureLocked(command{Links: []string{"wifi", "cable"}, Limit: 2048})
			ctx, stop := context.WithCancel(t.Context())
			defer stop()
			a.generation = &clusterGeneration{Running: true, local: tc.name == "local", controlLink: tc.control, dataLink: tc.data}
			a.stopGeneration = stop
			a.reconcileLocked(map[string]*network{"cable": testLink("cable")})
			if (ctx.Err() == nil) != tc.keep {
				t.Fatal("wrong cancellation decision after Wi-Fi disappeared")
			}
			a.reconcileLocked(map[string]*network{})
			if ctx.Err() == nil {
				t.Fatal("generation survived removal of its last link")
			}
		})
	}
}
