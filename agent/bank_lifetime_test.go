package main

import (
	"testing"
	"time"
)

// Use temporary paired agents, a small synthetic layout and the fixture
// subprocess. No MLX, real pairings or external network access are required.
func TestRepeatedBankLifetime(t *testing.T) {
	if !expertSupported {
		t.Skip("requires the Apple silicon provider path")
	}
	for _, event := range []string{"pressure", "disconnect", "revocation"} {
		t.Run(event, func(t *testing.T) {
			a, b, _, id := trustedExpertSession(t, expertFixturePath(t, "normal"))
			q := query{command: command{Op: "expert", Id: id}, Data: []byte{1, 1}}
			invoke(t, a, q)
			q.Data = make([]byte, 221185)
			q.Data[0] = 2
			invoke(t, a, q)
			b.mu.Lock()
			session, worker := b.in, b.in.compute
			b.mu.Unlock()
			for batch := byte(1); batch <= 3; batch++ {
				q.Data = make([]byte, 2+2*(256+6))
				q.Data[0], q.Data[1], q.Data[2] = expertTimed, 2, batch
				got := invoke(t, a, q).Data
				if len(got) != 529 || got[17] != batch {
					t.Fatal("wrong response to independent batch")
				}
				b.mu.Lock()
				same := b.in == session && b.in.compute == worker && b.in.Used == 221184
				b.mu.Unlock()
				if !same {
					t.Fatal("expected one worker and one bank for all three batches")
				}
			}
			switch event {
			case "pressure":
				b.mu.Lock()
				b.applyPressureLocked(0)
				b.mu.Unlock()
			case "disconnect":
				a.mu.Lock()
				data := a.out[0].data
				a.mu.Unlock()
				data.Close()
			case "revocation":
				b.action(command{Op: "revokeAccess", Fingerprint: a.me.fingerprint})
			}
			select {
			case <-worker.done:
			case <-time.After(5 * time.Second):
				t.Fatal("provider worker kept the bank after grant termination")
			}
			waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
			waitFor(t, a, func(v screen) bool { return v.Outgoing == nil })
			if a.handle(t.Context(), q, &reply{}) == nil {
				t.Fatal("a batch ran after grant termination")
			}
		})
	}
}
