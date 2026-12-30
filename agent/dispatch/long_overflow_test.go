package dispatch

import (
	"testing"
	"testing/synctest"
	"time"
)

// A solo sample expires seven seconds into the local pair. Its two waiting
// siblings then re-enter the live queue with no batch preference. Only one
// may try the peer until the pair has a real overlapping measurement.
func TestLongOverflowAfterPlanExpiry(t *testing.T) {
	for _, tc := range []struct {
		name               string
		measured, onlyPeer bool
		output             int
		join               bool
	}{
		{"solo only", false, false, 512, false},
		{"measured pair", true, false, 512, true},
		{"remote only", false, true, 512, true},
		{"short calibration", false, false, 64, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				q := New(4)
				host := Worker{ID: "host", Model: "m", Slots: 2}
				peer := Worker{ID: "peer", Model: "m", Slots: 2, Group: "team", Continuous: true}
				const ms = time.Millisecond
				q.observe(host, Sample{ms, 200 * ms, 200 * ms})
				time.Sleep(lifetime - 7*time.Second)
				pair := host
				pair.Parallel = true
				for range 2 {
					q.observe(pair, Sample{ms, 260 * ms, 260 * ms})
				}
				q.observe(peer, Sample{ms, 550 * ms, 550 * ms})
				if tc.measured {
					pair = peer
					pair.Parallel = true
					for range 2 {
						q.observe(pair, Sample{ms, 670 * ms, 690 * ms})
					}
				}
				nodes := []Worker{host, peer}
				r := Request{"m", 150, tc.output}
				plan := q.PlanBatch([]Request{r, r, r, r}, nodes)
				if plan.Until.Sub(time.Now()) != 7*time.Second {
					t.Fatal("missing initial time bound", plan)
				}
				a, b, c, d := new(ticket), new(ticket), new(ticket), new(ticket)
				q.jobs = []*ticket{a, b, c, d}
				for _, job := range []*ticket{a, b} {
					w, _, _, err := q.claim(job, r, []Worker{host}, nil)
					if err != nil || w.ID != host.ID {
						t.Fatal("local pair not running", w, err)
					}
				}
				time.Sleep(7 * time.Second)
				if tc.onlyPeer {
					nodes = []Worker{peer}
				}
				w, _, _, err := q.claim(c, r, nodes, nil)
				if err != nil || w.ID != peer.ID {
					t.Fatal("first overflow lost", w, err)
				}
				w, _, wake, err := q.claim(d, r, nodes, nil)
				if err != nil || (w.ID == peer.ID) != tc.join || (wake.changed == nil) != tc.join {
					t.Fatal("unexpected second placement", w, err)
				}
				if !tc.join {
					q.release(a, &Placement{}, nil, false, false)
					// The expired local solo sample can also trigger a
					// one-slot calibration. Drain both original local jobs.
					q.release(b, &Placement{}, nil, false, false)
					w, _, _, err = q.claim(d, r, nodes, nil)
					if err != nil || w.ID != host.ID {
						t.Fatal("waiting work did not refill the host", w, err)
					}
				}
			})
		})
	}
}
