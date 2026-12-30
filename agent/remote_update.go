package main

import (
	"context"
	"errors"
	"net"
	"os"
	"reflect"
	"time"
)

// A peer can request only the local app's normal signed update. The desktop
// has exclusive control over the feed, installation and app relaunch. It
// never receives any executable, address or version from another computer.
type remoteUpdateView struct {
	ID          string `json:"id"`
	Fingerprint string `json:"fingerprint"`
	State       string `json:"state"`
}

type remoteUpdate struct {
	remoteUpdateView
	scope    context.Context
	link     string
	deadline time.Time
}

const (
	updateBeginWindow   = 30 * time.Second
	updateCheckWindow   = 15 * time.Minute
	updateRestartWindow = time.Minute
	updateCooldown      = time.Minute
)

func (a *agent) remoteUpdatesAllowed() bool {
	if !a.remoteUpdateCapable || a.caller != "desktop" || a.me.path == "" {
		return false
	}
	raw, err := readSettings(a.me.path + ".updates")
	return err == nil && string(raw) == "signed-ota-v1 "+a.me.fingerprint
}

func (a *agent) setRemoteUpdatesLocked(c command) {
	if !a.remoteUpdateCapable || a.caller != "desktop" || a.me.path == "" || c.Fingerprint != a.me.fingerprint || c.RemoteUpdatesEnabled == nil {
		return
	}
	path := a.me.path + ".updates"
	if !*c.RemoteUpdatesEnabled {
		a.remoteUpdatesEnabled = false
		a.remoteUpdate = nil
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			a.notice = "Remote updates stopped. The setting could not be saved and may return after restart."
			return
		}
		a.notice = "Remote updates are off. Computer trust is unchanged."
		return
	}
	if !a.settingsReadyLocked() || !replacePrivate(path, []byte("signed-ota-v1 "+a.me.fingerprint)) || !a.remoteUpdatesAllowed() {
		a.notice = "Could not enable remote updates. Check pairing decisions and local storage."
		return
	}
	a.remoteUpdatesEnabled = true
	a.notice = "Trusted computers can request signed updates and relaunch Ramo on selected networks."
}

func (a *agent) canRequestUpdateLocked(ctx context.Context, link, pin string) bool {
	n := a.links[link]
	return a.remoteUpdatesEnabled && a.offer && a.enabled[link] && n != nil && n.ctx == ctx && ctx.Err() == nil &&
		a.remoteUpdatesAllowed() && a.trustsLocked(pin)
}

func (a *agent) checkRemoteUpdateLocked() {
	if a.remoteUpdatesEnabled && !a.remoteUpdatesAllowed() {
		a.remoteUpdatesEnabled = false
	}
	if u := a.remoteUpdate; u != nil && (!time.Now().Before(u.deadline) || !a.canRequestUpdateLocked(u.scope, u.link, u.Fingerprint)) {
		a.remoteUpdate = nil
	}
}

func (a *agent) remoteRestartReadyLocked() bool {
	return a.remoteUpdate != nil && a.remoteUpdate.State == "ready"
}

// Never retire a session, prompt, benchmark permit or SDK client to make
// room. Check again immediately before committing to the restart window.
func (a *agent) updateBusyLocked() bool {
	if a.in != nil || len(a.out) != 0 || a.connecting != nil || a.sdkUsers != 0 || a.stopGeneration != nil || a.team.busy() || a.restoring != nil {
		return true
	}
	for _, m := range a.catalog.view() {
		if m.State == "preparing" || m.State == "removing" {
			return true
		}
	}
	return false
}

func (a *agent) advanceRemoteUpdateLocked(c command) {
	a.checkRemoteUpdateLocked()
	u := a.remoteUpdate
	if u == nil || c.Fingerprint != a.me.fingerprint || c.Id != u.ID {
		return
	}
	switch c.Op {
	case "finishRemoteUpdate":
		a.remoteUpdate = nil
		return
	case "beginRemoteUpdate":
		if u.State != "requested" {
			return
		}
		u.State, u.deadline = "checking", time.Now().Add(updateCheckWindow)
	case "prepareRemoteRestart":
		if u.State != "checking" {
			return
		}
		u.State, u.deadline = "ready", time.Now().Add(updateRestartWindow)
		a.purgeIdleLocked()
	}
	if a.updateBusyLocked() {
		a.remoteUpdate = nil
		a.notice = "Remote update canceled because Ramo is busy."
	}
}

// Require a fresh challenge on the same mutually authenticated connection.
// The desktop's single-use ID is separate and never leaves this process
// except through its inherited output pipe.
func (a *agent) serveUpdate(ctx context.Context, c net.Conn, link, pin string) {
	challenge := packet{Op: "confirmUpdate", Run: a.run, Id: randomID()}
	if send(c, challenge) != nil {
		return
	}
	answer, err := receive(c)
	if err != nil || answer != challenge {
		return
	}
	a.mu.Lock()
	a.checkRemoteUpdateLocked()
	if !a.canRequestUpdateLocked(ctx, link, pin) {
		a.mu.Unlock()
		return
	}
	now := time.Now()
	switch {
	case a.remoteUpdate != nil || a.updateBusyLocked():
		answer.Op = "busy"
	case now.Before(a.nextRemoteUpdate):
		answer.Op = "cooldown"
	default:
		answer.Op = "accepted"
		a.remoteUpdate = &remoteUpdate{
			remoteUpdateView: remoteUpdateView{ID: randomID(), Fingerprint: pin, State: "requested"},
			scope:            ctx, link: link, deadline: now.Add(updateBeginWindow),
		}
		a.nextRemoteUpdate = now.Add(updateCooldown)
		a.changed()
	}
	a.mu.Unlock()
	send(c, answer)
}

// The SDK engine has the paired route snapshot from its desktop. Before
// confirming an update, also check that the desktop still owns this bridge
// and that the on-disk SDK permission and pairing are still current.
func (b *sdkBridge) allowsUpdate(cmd command) bool {
	if b == nil || b.owner == nil {
		return false
	}
	a := b.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	blocked, paired := a.known[cmd.Fingerprint]
	n := a.links[cmd.Link]
	return a.bridge == b && a.sdkEnabled && a.sdkAllowed() && a.settingsReadyLocked() &&
		paired && !blocked && a.browse && a.enabled[cmd.Link] && n != nil && n.ctx != nil && n.ctx.Err() == nil &&
		b.links[cmd.Link] == n.networkKey(a.me.fingerprint)
}

func (a *agent) requestUpdate(ctx context.Context, q query, r *reply) error {
	cmd := command{Op: "requestUpdate", Peer: q.Peer, Link: q.Link, Fingerprint: q.Fingerprint}
	if !reflect.DeepEqual(q, query{command: cmd, Seq: q.Seq}) {
		return errWorkload
	}
	if !a.sdkSource.allowsUpdate(cmd) {
		return errUnavailable
	}
	var status string
	err := a.pairedExchange(ctx, cmd, func(c net.Conn, valid func() bool) error {
		if send(c, packet{Op: "requestUpdate", Run: cmd.Peer, Caller: "sdk"}) != nil {
			return errUnavailable
		}
		challenge, err := receive(c)
		if err != nil || !validID(challenge.Id, 32) || challenge != (packet{Op: "confirmUpdate", Run: cmd.Peer, Id: challenge.Id}) ||
			!valid() || !a.sdkSource.allowsUpdate(cmd) || send(c, challenge) != nil {
			return errUnavailable
		}
		result, err := receive(c)
		if err != nil || (result.Op != "accepted" && result.Op != "busy" && result.Op != "cooldown") {
			return errUnavailable
		}
		challenge.Op = result.Op
		if result != challenge || !a.sdkSource.allowsUpdate(cmd) {
			return errUnavailable
		}
		status = result.Op
		return nil
	})
	if err == nil {
		r.UpdateStatus = status
	}
	return err
}
