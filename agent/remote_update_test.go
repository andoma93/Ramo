package main

import (
	"crypto/tls"
	"encoding/json"
	"net"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func updateSwitch(a *agent, enable bool) {
	a.action(command{Op: "setRemoteUpdates", Fingerprint: a.me.fingerprint, RemoteUpdatesEnabled: &enable})
}

func TestRemoteUpdatePermission(t *testing.T) {
	d := policyOwner(t)
	a := settingsDesktop(d)
	updateSwitch(a, true)
	if a.snapshot().RemoteUpdatesEnabled != nil || a.remoteUpdatesAllowed() {
		t.Fatal("unavailable desktop offered remote relaunch")
	}
	a.remoteUpdateCapable = true
	on := true
	a.action(command{Op: "setRemoteUpdates", Fingerprint: randomID() + randomID(), RemoteUpdatesEnabled: &on})
	a.action(command{Op: "setRemoteUpdates", Fingerprint: d.fingerprint})
	for _, op := range []string{"setRemoteUpdates", "beginRemoteUpdate", "prepareRemoteRestart", "finishRemoteUpdate"} {
		if a.handle(t.Context(), query{command: command{Op: op, Fingerprint: d.fingerprint}}, &reply{}) != errWorkload {
			t.Fatal("SDK exposed desktop command", op)
		}
	}
	if a.handle(t.Context(), query{command: command{Op: "snapshot", RemoteUpdatesEnabled: &on}}, &reply{}) != errWorkload {
		t.Fatal("setting via SDK")
	}
	if enabled := a.snapshot().RemoteUpdatesEnabled; enabled == nil || *enabled || a.remoteUpdatesAllowed() {
		t.Fatal("unexpected consent")
	}
	updateSwitch(a, true)
	if enabled := a.snapshot().RemoteUpdatesEnabled; enabled == nil || !*enabled || a.offer || a.browse || a.sdkAllowed() || a.diagnosticsAllowed() {
		t.Fatal("consent changed network or sharing policy")
	}
	reopened := settingsDesktop(d)
	reopened.remoteUpdateCapable = true
	if !reopened.remoteUpdatesAllowed() {
		t.Fatal("missing permission after restart")
	}
	reopened.me.fingerprint = randomID() + randomID()
	if reopened.remoteUpdatesAllowed() {
		t.Fatal("permission transferred to a different owner")
	}
	a.accessError = "pending"
	updateSwitch(a, false)
	updateSwitch(a, true)
	if a.remoteUpdatesAllowed() || *a.snapshot().RemoteUpdatesEnabled {
		t.Fatal("enabled while pairing decisions unavailable")
	}
}

type updatePair struct {
	sender, provider *agent
	cmd              command
	r                route
}

// Test a desktop broker and isolated loopback mutual TLS even when the host
// lacks Sparkle. No test can actually fetch an update or restart the app.
func newUpdatePair(t *testing.T) updatePair {
	t.Helper()
	local, other := sdkOwner(t), sdkOwner(t)
	for d, p := range map[*identity]*identity{local: other, other: local} {
		records := d.peers()
		records[p.fingerprint] = false
		if !d.save(records) {
			t.Fatal("pairing fixture")
		}
	}
	b := settingsDesktop(other)
	b.remoteUpdateCapable = true
	r := provide(t, b)
	b.links[r.link] = savedLink(r.link, "127.0.0.1/8")
	b.links[r.link].ctx = r.scope
	n := savedLink(r.link, "127.0.0.1/8")
	n.ctx = r.scope
	owner := settingsDesktop(local, n)
	owner.browse, owner.enabled[r.link] = true, true
	sdkSwitch(owner, true)
	t.Cleanup(func() { owner.action(command{Op: "reset"}); b.action(command{Op: "reset"}) })
	if owner.bridge == nil {
		t.Fatal(owner.snapshot().Notice)
	}
	a := owner.bridge.outbound(local, "", owner.run)
	a.links = map[string]*network{r.link: n}
	a.enabled[r.link], a.browse = true, true
	a.candidates[r.run] = &candidate{peerView: peerView{Id: r.run, Compatible: true, ProtocolVersion: protocolVersion}, routes: map[route]time.Time{r: time.Now().Add(time.Minute)}, last: time.Now()}
	return updatePair{a, b, command{Op: "requestUpdate", Peer: r.run, Link: r.link, Fingerprint: other.fingerprint}, r}
}

func (p updatePair) allow() {
	p.provider.action(command{Op: "trust", Fingerprint: p.sender.me.fingerprint})
	updateSwitch(p.provider, true)
}

func (p updatePair) request(t *testing.T, want string) {
	t.Helper()
	var r reply
	err := p.sender.handle(t.Context(), query{command: p.cmd}, &r)
	if r.UpdateStatus != want || (want == "" && err != errUnavailable) || (want != "" && err != nil) {
		t.Fatalf("status %q (%v), want %q", r.UpdateStatus, err, want)
	}
}

func (p updatePair) advance(op, id string) {
	p.provider.action(command{Op: op, Id: id, Fingerprint: p.provider.me.fingerprint})
}

func TestRemoteUpdateLoopback(t *testing.T) {
	p := newUpdatePair(t)
	a, b := p.sender, p.provider
	p.request(t, "")
	updateSwitch(b, true)
	p.request(t, "") // Paired without provider trust.
	p.allow()
	p.request(t, "accepted")
	view := b.snapshot().RemoteUpdate
	if view == nil || view.State != "requested" || !validID(view.ID, 32) || view.Fingerprint != a.me.fingerprint {
		t.Fatal("missing owner-only pending request", view)
	}
	if s := a.snapshot(); s.RemoteUpdate != nil || s.RemoteUpdatesEnabled != nil || s.Connecting || s.Outgoing != nil {
		t.Fatal("request leaked state or created lease")
	}
	p.request(t, "busy")
	p.advance("prepareRemoteRestart", view.ID)
	p.advance("beginRemoteUpdate", randomID())
	b.action(command{Op: "beginRemoteUpdate", Id: view.ID, Fingerprint: a.me.fingerprint})
	if *b.snapshot().RemoteUpdate != *view {
		t.Fatal("request advanced early")
	}
	p.advance("beginRemoteUpdate", view.ID)
	checking := b.snapshot().RemoteUpdate
	if checking.State != "checking" || view.State != "requested" {
		t.Fatal("wrong state or mutable snapshots")
	}
	p.advance("prepareRemoteRestart", view.ID)
	if b.snapshot().RemoteUpdate.State != "ready" {
		t.Fatal("restart not held")
	}
	p.advance("finishRemoteUpdate", randomID())
	p.request(t, "busy")
	// A valid request arriving after the final check cannot acquire a grant.
	c, _, err := a.connect(t.Context(), p.r, p.cmd.Fingerprint)
	if err != nil {
		t.Fatal(err)
	}
	defer c.NetConn().Close()
	req := packet{Op: "request", Run: p.r.run, Id: randomID(), Mib: 1, Seconds: 10, Workload: "blocks", Revision: revision("blocks")}
	if !req.validWorkload() || send(c, req) != nil {
		t.Fatal("request fixture")
	}
	if reply, err := receive(c); err != nil || reply.Op != "busy" || b.snapshot().Incoming != nil {
		t.Fatal("work admitted during restart", reply, err)
	}
	p.advance("finishRemoteUpdate", view.ID)
	p.advance("beginRemoteUpdate", view.ID)
	if b.snapshot().RemoteUpdate != nil {
		t.Fatal("replayed local request")
	}
	p.request(t, "cooldown")
	b.mu.Lock()
	b.nextRemoteUpdate = time.Time{}
	b.mu.Unlock()
	p.request(t, "accepted")
	if b.snapshot().RemoteUpdate.ID == view.ID {
		t.Fatal("reused local request ID")
	}
}

func TestRemoteUpdateScope(t *testing.T) {
	p := newUpdatePair(t)
	p.allow()
	a, b := p.sender, p.provider
	q := query{command: p.cmd}
	for _, change := range []func(*query){
		func(q *query) { q.Address = "127.0.0.1"; q.Port = 1234 }, func(q *query) { q.Id = randomID() }, func(q *query) { q.Workload = "blocks" },
		func(q *query) { q.Links = []string{q.Link} }, func(q *query) { q.Data = []byte("unexpected") }, func(q *query) { q.Goal = "restart" },
	} {
		bad := q
		change(&bad)
		if a.handle(t.Context(), bad, &reply{}) != errWorkload {
			t.Fatal("unrelated field accepted")
		}
	}
	for _, change := range []func(*command){
		func(q *command) { q.Link = "" }, func(q *command) { q.Peer = randomID() }, func(q *command) { q.Fingerprint = randomID() + randomID() },
	} {
		bad := p
		change(&bad.cmd)
		bad.request(t, "")
	}
	a.caller = "temporary"
	p.request(t, "")
	a.caller = "sdk"
	a.candidates[p.r.run].Compatible = false
	p.request(t, "")
	a.candidates[p.r.run].Compatible = true
	b.offer = false
	p.request(t, "")
	b.offer = true
	b.enabled[p.r.link] = false
	p.request(t, "")
	b.enabled[p.r.link] = true
	b.remoteUpdateCapable = false // An unsupported provider cannot acknowledge the request.
	p.request(t, "")
	b.remoteUpdateCapable = true
	if err := os.Remove(a.sdkSource.owner.me.path + ".sdk"); err != nil {
		t.Fatal(err)
	}
	p.request(t, "")
	if b.snapshot().RemoteUpdate != nil {
		t.Fatal("out-of-scope request reached desktop")
	}
}

func TestRemoteUpdateCancellation(t *testing.T) {
	for name, change := range map[string]func(*testing.T, updatePair){
		"owner disabled": func(t *testing.T, p updatePair) { updateSwitch(p.provider, false) },
		"marker lost": func(t *testing.T, p updatePair) {
			if err := os.Remove(p.provider.me.path + ".updates"); err != nil {
				t.Fatal(err)
			}
		},
		"revoked": func(t *testing.T, p updatePair) {
			p.provider.action(command{Op: "revokeAccess", Fingerprint: p.sender.me.fingerprint})
		},
		"link replaced":   func(t *testing.T, p updatePair) { p.provider.links[p.r.link].ctx = t.Context() },
		"network stopped": func(t *testing.T, p updatePair) { p.provider.action(command{Op: "reset"}) },
		"expired":         func(t *testing.T, p updatePair) { p.provider.remoteUpdate.deadline = time.Now() },
		"access error":    func(t *testing.T, p updatePair) { p.provider.accessError = "pending" },
		"busy": func(t *testing.T, p updatePair) {
			s := p.provider.newSession(p.sender.me.fingerprint, p.r.link, wholeBudgetMiB, 60)
			t.Cleanup(s.cancel)
			s.Workload, s.State, s.whole = "catalog", "active", true
			p.provider.in = s
		},
	} {
		t.Run(name, func(t *testing.T) {
			p := newUpdatePair(t)
			p.allow()
			p.request(t, "accepted")
			id := p.provider.snapshot().RemoteUpdate.ID
			p.advance("beginRemoteUpdate", id)
			change(t, p)
			p.advance("prepareRemoteRestart", id)
			if p.provider.snapshot().RemoteUpdate != nil {
				t.Fatal("stale authorization or busy restart")
			}
		})
	}
}

func TestRemoteUpdateActivity(t *testing.T) {
	p := newUpdatePair(t)
	p.allow()
	b := p.provider
	s := b.newSession(p.sender.me.fingerprint, p.r.link, 1, 60)
	defer s.cancel()
	b.in = s
	s.State = "pending"
	p.request(t, "busy")
	s.State = "active"
	p.request(t, "busy")
	if !b.live(s) {
		t.Fatal("grant interrupted")
	}
	b.in = nil
	b.out = []*session{s}
	p.request(t, "busy")
	b.out = nil
	b.connecting = func() { t.Fatal("interrupted connection") }
	p.request(t, "busy")
	b.connecting = nil
	b.catalog = newClusterCache(b.me, b.changed)
	for _, state := range []string{"preparing", "removing"} {
		b.catalog.slots[qwenModel].State = state
		p.request(t, "busy")
	}
	b.catalog.slots[qwenModel].State = "idle"
	p.request(t, "accepted")
}

func TestRemoteUpdateSDKAdmission(t *testing.T) {
	p := newUpdatePair(t)
	p.allow()
	b := p.provider
	b.browse = true
	sdkSwitch(b, true)
	path, err := sdkEndpoint(filepath.Dir(b.me.path), false)
	if err != nil {
		t.Fatal(err)
	}
	connect := func() net.Conn {
		t.Helper()
		c, err := net.DialTimeout("unix", path, 3*time.Second)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { c.Close() })
		c.SetDeadline(time.Now().Add(5 * time.Second))
		return c
	}
	check := func(c net.Conn, seq uint64) {
		t.Helper()
		var r reply
		if json.NewEncoder(c).Encode(query{Seq: seq, command: command{Op: "snapshot"}}) != nil || json.NewDecoder(c).Decode(&r) != nil ||
			r.Seq != seq || r.Error != "" || r.Screen.RemoteUpdate != nil || r.Screen.RemoteUpdatesEnabled != nil {
			t.Fatal("SDK interrupted or saw desktop request")
		}
	}
	first := connect()
	check(first, 1)
	p.request(t, "busy")
	check(first, 2)
	first.Close()
	waitFor(t, b, func(screen) bool { b.mu.Lock(); defer b.mu.Unlock(); return b.sdkUsers == 0 })
	p.request(t, "accepted")
	id := b.snapshot().RemoteUpdate.ID
	p.advance("beginRemoteUpdate", id)
	p.advance("prepareRemoteRestart", id)
	if b.snapshot().RemoteUpdate.State != "ready" {
		t.Fatal("missing restart reservation")
	}
	// Probe with a real request. A passive read on an idle Windows Unix
	// socket can time out without establishing whether the SDK ran.
	c := connect()
	writeErr := json.NewEncoder(c).Encode(query{Seq: 1, command: command{Op: "snapshot"}})
	// The bridge may close before the write. Always require a prompt
	// disconnect without even one byte of response.
	if n, err := c.Read(make([]byte, 1)); n != 0 || err == nil || os.IsTimeout(err) || os.IsTimeout(writeErr) {
		t.Fatalf("SDK probe during restart: wrote with %v, read %d bytes with %v", writeErr, n, err)
	}
	b.mu.Lock()
	users, ready := b.sdkUsers, b.remoteRestartReadyLocked()
	b.mu.Unlock()
	if users != 0 || !ready {
		t.Fatalf("SDK admission changed during restart: users=%d ready=%v", users, ready)
	}
	p.advance("finishRemoteUpdate", id)
	check(connect(), 1)
}

func TestRemoteUpdateChallenge(t *testing.T) {
	p := newUpdatePair(t)
	p.allow()
	open := func(req packet) (net.Conn, packet, error) {
		c, _, err := p.sender.connect(t.Context(), p.r, p.cmd.Fingerprint)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { c.NetConn().Close() })
		if err := send(c, req); err != nil {
			t.Fatal(err)
		}
		challenge, err := receive(c)
		return c, challenge, err
	}
	req := packet{Op: "requestUpdate", Run: p.r.run, Caller: "sdk"}
	for _, bad := range []packet{{Op: req.Op, Run: req.Run}, {Op: req.Op, Caller: "sdk"}, {Op: req.Op, Run: req.Run, Caller: "sdk", Revision: "other"}} {
		if _, _, err := open(bad); err == nil {
			t.Fatal("malformed request received challenge")
		}
	}
	c, old, err := open(req)
	if err != nil {
		t.Fatal(err)
	}
	c.Close()
	c, current, err := open(req)
	if err != nil || current == old || send(c, old) != nil {
		t.Fatal("challenge fixture", err)
	}
	if _, err := receive(c); err == nil {
		t.Fatal("accepted replay across connections")
	}
	c, current, err = open(req)
	if err != nil {
		t.Fatal(err)
	}
	updateSwitch(p.provider, false)
	if send(c, current) != nil {
		t.Fatal("confirmation fixture")
	}
	if _, err := receive(c); err == nil || p.provider.snapshot().RemoteUpdate != nil {
		t.Fatal("accepted after revocation")
	}
}

func TestRemoteUpdateContention(t *testing.T) {
	p := newUpdatePair(t)
	p.allow()
	const callers = 6
	results := make(chan string, callers)
	for range callers {
		go func() {
			var r reply
			if err := p.sender.handle(t.Context(), query{command: p.cmd}, &r); err != nil {
				results <- err.Error()
				return
			}
			results <- r.UpdateStatus
		}()
	}
	counts := map[string]int{}
	for range callers {
		counts[<-results]++
	}
	if counts["accepted"] != 1 || counts["busy"] != callers-1 {
		t.Fatal("concurrent admission", counts)
	}
}

// Older providers close an unknown operation. Neither that close, a legacy
// reply nor an unbound acknowledgement is evidence of an accepted request.
func TestRemoteUpdateUnsupportedReplies(t *testing.T) {
	p := newUpdatePair(t)
	l, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	r := p.r
	r.target = l.Addr().(*net.TCPAddr).AddrPort()
	p.sender.candidates[r.run].routes = map[route]time.Time{r: time.Now().Add(time.Minute)}
	for _, op := range []string{"", "identity", "accepted", "installed", "busy"} {
		done := make(chan bool, 1)
		go func() {
			raw, err := l.Accept()
			if err != nil {
				done <- false
				return
			}
			defer raw.Close()
			c := tls.Server(raw, p.provider.me.config(true, ""))
			req, err := receive(c)
			if err != nil || req != (packet{Op: "requestUpdate", Run: r.run, Caller: "sdk"}) {
				done <- false
				return
			}
			if op == "" {
				done <- true
				return
			}
			if op == "identity" || op == "accepted" {
				done <- send(c, packet{Op: op, Run: r.run}) == nil
				return
			}
			v := packet{Op: "confirmUpdate", Run: r.run, Id: randomID()}
			if send(c, v) != nil {
				done <- false
				return
			}
			reply, err := receive(c)
			if err != nil || reply != v {
				done <- false
				return
			}
			v.Op = op
			if op == "busy" {
				v.Id = randomID()
			}
			done <- send(c, v) == nil
		}()
		p.request(t, "")
		select {
		case ok := <-done:
			if !ok {
				t.Fatal("unsupported provider fixture", op)
			}
		case <-time.After(5 * time.Second):
			t.Fatal("no request to provider", op)
		}
	}
}
