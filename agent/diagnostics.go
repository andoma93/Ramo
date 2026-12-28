package main

import (
	"context"
	"errors"
	"net"
	"os"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
)

// This separate opt-in does not alter saved network choices or existing grants.
// The provider rechecks the owner marker on every request.
func (a *agent) diagnosticsAllowed() bool {
	if a.caller != "desktop" || a.me.path == "" {
		return false
	}
	raw, err := readSettings(a.me.path + ".diagnostics")
	return err == nil && string(raw) == "capacity-v1 "+a.me.fingerprint
}

func (a *agent) setDiagnosticsLocked(c command) {
	if a.caller != "desktop" || a.me.path == "" || c.DiagnosticsEnabled == nil || c.Fingerprint != a.me.fingerprint {
		return
	}
	path := a.me.path + ".diagnostics"
	if !*c.DiagnosticsEnabled {
		a.diagnosticsEnabled = false
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			a.notice = "Diagnostics stopped. The setting could not be saved and may return after restart."
			return
		}
		a.notice = "Sharing memory diagnostics is off. Computer trust is unchanged."
		return
	}
	if !a.settingsReadyLocked() || !replacePrivate(path, []byte("capacity-v1 "+a.me.fingerprint)) || !a.diagnosticsAllowed() {
		a.notice = "Could not enable memory diagnostics. Check saved pairing decisions and local storage."
		return
	}
	a.diagnosticsEnabled = true
	a.notice = "Trusted computers can check memory capacity while Offer memory is on."
}

// This is an observation, never a reservation. The normal admission checks
// still sample memory again before making and activating an actual grant.
type capacitySnapshot struct {
	AvailableMiB int  `json:"availableMiB"`
	ReserveMiB   int  `json:"reserveMiB"`
	MaximumMiB   int  `json:"maximumMiB"`
	LimitMiB     int  `json:"limitMiB"`
	Pressure     bool `json:"pressure"`
}

func (s *capacitySnapshot) UnmarshalJSON(raw []byte) error {
	// All fields must be explicit, including a zero maximum and false pressure.
	var v struct {
		AvailableMiB, ReserveMiB, MaximumMiB, LimitMiB *int
		Pressure                                       *bool
	}
	if strictJSON(raw, &v) != nil || v.AvailableMiB == nil || v.ReserveMiB == nil ||
		v.MaximumMiB == nil || v.LimitMiB == nil || v.Pressure == nil {
		return errProtocol
	}
	room := 0
	if !*v.Pressure {
		room = min(maxGrantMiB, max(0, *v.AvailableMiB-*v.ReserveMiB))
	}
	if *v.AvailableMiB < 0 || *v.AvailableMiB > 1<<30 || *v.ReserveMiB < 512 || *v.ReserveMiB > 1<<27 ||
		*v.MaximumMiB != room || *v.LimitMiB < 1 || *v.LimitMiB > maxGrantMiB {
		return errProtocol
	}
	*s = capacitySnapshot{*v.AvailableMiB, *v.ReserveMiB, *v.MaximumMiB, *v.LimitMiB, *v.Pressure}
	return nil
}

// serve has already authenticated both certificates and checked the selected
// offering link. Do not send a profile, create a lease or prompt for trust.
func (a *agent) capacityReplyLocked(p packet, pin string) *packet {
	if p != (packet{Op: "capacitySnapshot", Run: a.run}) || !a.diagnosticsEnabled ||
		!a.diagnosticsAllowed() || !a.trustsLocked(pin) {
		return nil
	}
	pressure := hardware.Pressure() || a.pressureSamples > 0
	b := budgetFor(a.hardware.TotalMiB, hardware.AvailableMiB(), pressure)
	p.Capacity = &capacitySnapshot{b.AvailableMiB, b.ReserveMiB, b.MaximumMiB, a.limit, pressure}
	return &p
}

// Only the desktop SDK broker has a pairing snapshot and authorized links.
// Select one current address on the explicit link. Never accept manual routes.
func (a *agent) pairedRoute(c command) (route, bool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	_, paired := a.known[c.Fingerprint]
	n := a.links[c.Link]
	if a.caller != "sdk" || a.sdkLinks == nil || !paired || a.deniedLocked(c.Fingerprint) ||
		!validID(c.Fingerprint, 64) || !validID(c.Peer, 32) || c.Link == "" ||
		c.Address != "" || c.Port != 0 || len(c.Links) != 0 || !a.sdkLinkAllowed(c.Link, n) {
		return route{}, false
	}
	for _, r := range a.routesLocked(c) {
		if r.run == c.Peer && r.scope != nil && r.scope == n.ctx && r.scope.Err() == nil {
			return r, true
		}
	}
	return route{}, false
}

// Exchange one fixed operation over a fresh, pinned connection. Recheck
// discovery and the exact link both before and after the operation.
func (a *agent) pairedExchange(parent context.Context, cmd command, exchange func(net.Conn, func() bool) error) error {
	r, ok := a.pairedRoute(cmd)
	if !ok {
		return errUnavailable
	}
	ctx, cancel := context.WithTimeout(parent, 5*time.Second)
	defer cancel()
	c, _, err := a.connect(ctx, r, cmd.Fingerprint)
	if err != nil {
		return errUnavailable
	}
	defer c.NetConn().Close()
	stop := context.AfterFunc(ctx, func() { c.NetConn().Close() })
	defer stop()
	unlink := context.AfterFunc(r.scope, func() { c.NetConn().Close() })
	defer unlink()
	valid := func() bool {
		current, ok := a.pairedRoute(cmd)
		return ok && current == r && ctx.Err() == nil && r.scope.Err() == nil
	}
	if !valid() || exchange(c, valid) != nil || !valid() {
		return errUnavailable
	}
	return nil
}

func (a *agent) readCapacity(parent context.Context, cmd command, reply *reply) error {
	var value *capacitySnapshot
	err := a.pairedExchange(parent, cmd, func(c net.Conn, _ func() bool) error {
		request := packet{Op: "capacitySnapshot", Run: cmd.Peer}
		if send(c, request) != nil {
			return errUnavailable
		}
		result, err := receive(c)
		request.Capacity = result.Capacity
		if err != nil || result.Capacity == nil || result != request {
			return errUnavailable
		}
		value = result.Capacity
		return nil
	})
	if err == nil {
		reply.Capacity = value
	}
	return err
}
