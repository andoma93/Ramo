package main

import (
	"strings"
	"testing"
	"time"
)

// Use fresh agents and connections on every launch. The only shared state
// is the local certificate, the provider's pairing file and the requester
// pairing file. The first grant is always through the desktop app.
func TestReconnectAfterBothRelaunch(t *testing.T) {
	for _, caller := range []string{"desktop", "sdk"} {
		t.Run(caller, func(t *testing.T) {
			worker := testAgent(t).worker
			lender, user := policyOwner(t), policyOwner(t)
			mode := "desktop"
			launch := func() (*agent, *agent, route) {
				b, a := newAgent(lender, worker), newAgent(user, worker)
				a.caller = mode
				if mode == "sdk" {
					bridge := sdkBridge{links: map[string]string{}, pins: a.known}
					a = bridge.outbound(user, worker, a.run)
				}
				t.Cleanup(func() {
					a.action(command{Op: "reset"})
					b.action(command{Op: "reset"})
				})
				return a, b, provide(t, b)
			}
			begin := func(a *agent, r route, size int, reconnect bool) string {
				c := workload("request", "blocks", randomID(), size, false)
				c.Unlimited, c.Reconnect = true, mode == "sdk"
				a.mu.Lock()
				a.startReviewLocked([]route{r}, c)
				a.mu.Unlock()
				out := waitFor(t, a, func(v screen) bool { return !v.Connecting }).Outgoing
				if out == nil || out.State != "verify" || out.RequestID != c.Id ||
					out.Reconnect != reconnect || (reconnect && !out.Known) || out.Fingerprint != lender.fingerprint {
					t.Fatal("request did not match the saved certificate and current trust")
				}
				a.action(command{Op: "confirm", Id: out.Id, Workload: "blocks"})
				return out.Id
			}
			active := func(a, b *agent, automatic bool) {
				out := waitFor(t, a, func(v screen) bool { return v.Outgoing == nil || v.Outgoing.State == "active" }).Outgoing
				in := b.snapshot().Incoming
				if out == nil || in == nil || !out.Unlimited || !out.Trusted || !in.Trusted ||
					!in.Unlimited || in.Automatic != automatic || in.Caller != mode {
					t.Fatal("missing trusted lease or unexpected second review")
				}
			}
			a, b, r := launch()
			begin(a, r, 1, false)
			in := waitFor(t, b, func(v screen) bool { return v.Incoming != nil }).Incoming
			if in.State != "pending" || in.Caller != mode || in.Known || in.Automatic {
				t.Fatal("expected explicit first approval")
			}
			c := workload("allow", "blocks", in.Id, 1, false)
			c.Remember, c.Trust = true, true
			b.action(c)
			active(a, b, false)
			mode = caller
			a.action(command{Op: "reset"})
			waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
			b.action(command{Op: "reset"})

			a, b, r = launch()
			b.mu.Lock()
			b.lastPrompt, b.limit = time.Now(), 1
			b.mu.Unlock()
			id := begin(a, r, 2, true)
			v := waitFor(t, a, func(v screen) bool { return v.Outgoing == nil })
			if !strings.Contains(v.Ended[id], "available memory") || b.snapshot().Incoming != nil {
				t.Fatal("quota produced another approval prompt or an unclear failure")
			}
			begin(a, r, 1, true)
			active(a, b, true)
			b.action(command{Op: "revokeAccess", Fingerprint: user.fingerprint})
			waitFor(t, a, func(v screen) bool { return v.Outgoing == nil })
			a, b, r = launch()
			begin(a, r, 1, false)
			in = waitFor(t, b, func(v screen) bool { return v.Incoming != nil }).Incoming
			if in.State != "pending" || in.Automatic || in.Trusted {
				t.Fatal("revocation did not survive restart")
			}
		})
	}
}

func TestTemporaryCallerOnlyOnce(t *testing.T) {
	a := testAgent(t)
	a.caller = "temporary"
	d := policyOwner(t)
	b := newAgent(d, a.worker)
	t.Cleanup(func() { b.action(command{Op: "reset"}) })
	in := review(t, a, b, provide(t, b), 1)
	if in.Caller != "temporary" {
		t.Fatal("missing temporary identity warning")
	}
	c := command{Op: "allow", Id: in.Id, Mib: 1, Seconds: 600, Remember: true, Trust: true}
	b.action(c)
	c.Trust = false
	b.action(c)
	if b.snapshot().Incoming.State != "pending" {
		t.Fatal("accepted persistent permission for a temporary caller")
	}
	c.Remember = false
	b.action(c)
	waitFor(t, a, func(v screen) bool { return v.Outgoing != nil && v.Outgoing.State == "active" })
	if len(b.snapshot().Known) != 0 || len(newAgent(d, "").snapshot().Known) != 0 {
		t.Fatal("temporary caller appeared as a reusable device")
	}
}
