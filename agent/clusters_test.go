package main

import (
	"context"
	"os"
	"strings"
	"testing"
	"time"
)

func clusterTrust(t *testing.T, a *agent, pin string) {
	t.Helper()
	a.known[pin] = false
	a.trustLocked(pin)
	if !a.trustsLocked(pin) {
		t.Fatal("cannot create test trust", a.notice)
	}
}
func TestClusterPreferencesAndScope(t *testing.T) {
	a := riskDesktop(t, policyOwner(t))
	x, y := policyOwner(t).fingerprint, policyOwner(t).fingerprint
	clusterTrust(t, a, x)
	clusterTrust(t, a, y)
	a.action(command{Op: "setNodeName", NodeName: "Caffè"})
	a.action(command{Op: "setRisk", Risk: "low"})
	a.action(command{Op: "saveCluster", ClusterName: "Desk", Members: []string{x}})
	id := a.cluster.ActiveID
	if id == "" || a.notice != "" || a.inClusterLocked(y) || !a.inClusterLocked(x) || len(a.sdkPinsLocked()) != 1 {
		t.Fatal("group scope was not applied", a.notice)
	}
	for _, c := range []command{
		{Op: "setRisk", Risk: "unsafe"},
		{Op: "setNodeName", NodeName: "A\u202EB"},
		{Op: "setNodeName", NodeName: strings.Repeat("x", 33)},
		{Op: "saveCluster", ClusterName: "desk", Members: []string{y}},
		{Op: "saveCluster", ClusterName: "Other", Members: []string{y, y}},
		{Op: "saveCluster", ClusterName: "Other", Members: []string{policyOwner(t).fingerprint}},
		{Op: "selectCluster", ClusterID: randomID()},
	} {
		a.action(c)
		if a.notice == "" || a.cluster.ActiveID != id {
			t.Fatal("invalid update succeeded", c.Op)
		}
	}
	b := riskDesktop(t, a.me)
	if b.cluster.invalid || b.cluster.NodeName != "Caffè" || b.cluster.Risk != "low" || b.cluster.ActiveID != id || b.inClusterLocked(y) {
		t.Fatal("lost saved settings")
	}
	b.action(command{Op: "saveCluster", ClusterID: id, ClusterName: "Lab", Members: []string{x, y}})
	if len(b.cluster.Groups) != 1 || !b.inClusterLocked(y) {
		t.Fatal("edit failed")
	}
	a.action(command{Op: "setNodeName", NodeName: "Outdated"})
	if a.notice == "" {
		t.Fatal("stale writer")
	}
	b.action(command{Op: "revokeAccess", Fingerprint: x})
	if b.inClusterLocked(x) || !b.inClusterLocked(y) {
		t.Fatal("revocation retained member", b.notice)
	}
	b.removeMemberLocked(y)
	if b.inClusterLocked(x) || b.inClusterLocked(y) || b.cluster.ActiveID != id {
		t.Fatal("empty scope expanded silently")
	}
	b.action(command{Op: "deleteCluster", ClusterID: id})
	if b.cluster.ActiveID != "" || len(b.cluster.Groups) != 0 {
		t.Fatal("delete failed")
	}
	if err := os.WriteFile(a.me.path+".clusters", []byte("{}"), 0600); err != nil {
		t.Fatal(err)
	}
	c := riskDesktop(t, a.me)
	c.restoreManagedLocked()
	if !c.cluster.invalid || c.inClusterLocked(y) || len(c.sdkPinsLocked()) != 0 || c.riskLimitLocked() != 0 {
		t.Fatal("corrupt settings should fail closed")
	}
}

func TestClusterSelectionAndPlan(t *testing.T) {
	a := riskDesktop(t, policyOwner(t), savedLink("test", "10.0.0.3/24"))
	a.enabled["test"], a.browse = true, true
	var pins []string
	for i := range 3 {
		pin, id := policyOwner(t).fingerprint, randomID()
		clusterTrust(t, a, pin)
		pins = append(pins, pin)
		a.candidates[id] = &candidate{peerView: peerView{Id: id, Compatible: true}, routes: map[route]time.Time{{link: "test", scope: context.Background()}: time.Now().Add(time.Minute)}}
		n := clusterRoute{pin: pin, peer: id, observed: time.Now(), clusterAdvert: clusterAdvert{Name: "Node", OS: "macOS", MiB: 4096 - i*512, GPU: true, Models: 24}}
		if i == 1 {
			n.Ready = 16
		}
		if i == 2 {
			n.observed = time.Now().Add(-time.Minute)
		}
		a.cluster.online[pin] = n
	}
	if a.openCodePeerLocked(largeModels[4].id) != a.cluster.online[pins[1]].peer || a.openCodePeerLocked(largeModels[3].id) != a.cluster.online[pins[0]].peer {
		t.Fatal("wrong model routing")
	}
	nodes := a.clusterTargetsLocked(0)
	plan := planBorrow(nodes, 5000, 2)
	if len(nodes) != 2 || len(plan) != 2 || plan[0].mib != 4096 || plan[1].mib != 904 || planBorrow(nodes, 5000, 1) != nil || planBorrow(nodes, 8000, 2) != nil {
		t.Fatal("incorrect split")
	}
	a.action(command{Op: "saveCluster", ClusterName: "Offline", Members: []string{pins[2]}})
	if len(a.clusterTargetsLocked(0)) != 0 || a.openCodePeerLocked(largeModels[4].id) != "" {
		t.Fatal("offline cluster escaped its allowlist")
	}
}

func TestClusterPrivateStatusAndParallelBorrow(t *testing.T) {
	w := testAgent(t).worker
	a := settingsDesktop(policyOwner(t), savedLink("test", "10.0.0.3/24"))
	a.cluster = loadClusters(a.me)
	a.enabled["test"], a.browse = true, true
	var providers []*agent
	for _, name := range []string{"Desktop", "Studio"} {
		b := settingsDesktop(policyOwner(t))
		b.worker = w
		b.cluster = loadClusters(b.me)
		b.limit = 1
		b.hardware.TotalMiB, b.hardware.AvailableMiB = 8192, 4096
		b.offer = true
		if b.nodeResponseLocked(packet{Op: "nodeStatus", Run: b.run}, a.me.fingerprint) != nil {
			t.Fatal("shared name before trust")
		}
		clusterTrust(t, a, b.me.fingerprint)
		clusterTrust(t, b, a.me.fingerprint)
		b.action(command{Op: "setNodeName", NodeName: name})
		r := provide(t, b)
		a.candidates[b.run] = &candidate{peerView: peerView{Id: b.run, Compatible: true, AppVersion: appVersion}, last: time.Now(), routes: map[route]time.Time{r: time.Now().Add(time.Minute)}}
		t.Cleanup(func() { b.action(command{Op: "reset"}) })
		providers = append(providers, b)
	}
	t.Cleanup(func() { a.action(command{Op: "reset"}) })
	a.mu.Lock()
	a.refreshClusterLocked()
	a.mu.Unlock()
	v := waitFor(t, a, func(v screen) bool {
		return len(v.Cluster.Nodes) == 2 && v.Cluster.Nodes[0].Online && v.Cluster.Nodes[1].Online
	})
	if v.Cluster.Nodes[0].Name != "Desktop" || v.Cluster.Nodes[1].Name != "Studio" || v.Cluster.Nodes[0].CapacityMiB != 1 {
		t.Fatal("missing authenticated names or capacity", v.Cluster.Nodes)
	}
	reopened := settingsDesktop(a.me)
	reopened.cluster = loadClusters(a.me)
	offline := reopened.snapshot().Cluster
	if len(offline.Nodes) != 2 || offline.Nodes[0].Name != "Desktop" || offline.Nodes[0].Online || offline.Nodes[0].CapacityMiB != 0 {
		t.Fatal("offline label was lost or treated as a route")
	}
	a.action(command{Op: "borrowCluster", Mib: 2})
	waitFor(t, a, func(v screen) bool {
		return len(v.Outgoings) == 2 && v.Outgoings[0].State == "active" && v.Outgoings[1].State == "active"
	})
	for _, b := range providers {
		in := b.snapshot().Incoming
		if in == nil || !in.Trusted || !in.Automatic || !in.Unlimited || in.Mib != 1 {
			t.Fatal("wrong automatic lease", in)
		}
	}
	for _, out := range a.snapshot().Outgoings {
		if !out.ClusterBorrow || !out.Trusted || !out.Unlimited {
			t.Fatal("missing cluster lease fields")
		}
		a.action(command{Op: "test", Id: out.Id})
	}
	waitFor(t, a, func(v screen) bool {
		return len(v.Outgoings) == 2 && strings.Contains(v.Outgoings[0].Result, "verified byte for byte") && strings.Contains(v.Outgoings[1].Result, "verified byte for byte")
	})
	for _, out := range a.snapshot().Outgoings {
		if len(out.Metrics) != 1 || out.Metrics[0].Samples != 3 || !out.Metrics[0].Selected {
			t.Fatal("expected a short, verified path", out.Metrics)
		}
	}
	a.action(command{Op: "reset"})
	for _, b := range providers {
		waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
	}
}

func TestClusterPartialBatchRollsBack(t *testing.T) {
	a := riskDesktop(t, policyOwner(t))
	x, y := a.newSession(randomID()+randomID(), "test", 2, 600), a.newSession(randomID()+randomID(), "test", 1, 600)
	x.clusterBorrow, y.clusterBorrow = true, true
	x.State, y.State = "active", "waiting"
	x.batch = randomID()
	y.batch = x.batch
	a.out = []*session{x, y}
	a.action(command{Op: "test", Id: x.Id})
	if x.State != "active" {
		t.Fatal("used a partial grant")
	}
	a.endLocked(y, "peer went offline")
	if len(a.out) != 0 || x.ctx.Err() == nil || y.ctx.Err() == nil {
		t.Fatal("partial batch survived")
	}
}
