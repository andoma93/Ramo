package main

import (
	"context"
	"errors"
	"os"
	"testing"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
)

// Exercise the entire cancellation path including the TLS disconnect, child
// process and Wait. This does not open a port or touch the desktop identity.
func TestWholeRemoteNativeInterrupt(t *testing.T) {
	if os.Getenv("RAMO_TEST_WHOLE_REMOTE") != "1" || os.Getenv("RAMO_TEST_WHOLE") != "1" {
		t.Skip("Opt in to both local native and in-memory public Qwen tests.")
	}
	root, worker := wholeNativeInputs(t)
	fixtures, err := wholeFixtures()
	if err != nil {
		t.Fatal("Missing public job.")
	}
	group := fixtures[0][0].wholeGroup
	for _, side := range []string{"requester", "provider"} {
		t.Run(side, func(t *testing.T) {
			a, b, terms := wholeRemotePair(group)
			budget := budgetFor(hardware.Detect().TotalMiB, hardware.AvailableMiB(), hardware.Pressure())
			grant := terms.approveProvider(t.Context(), budget.MaximumMiB, true)
			share := terms.approveSharing(t.Context(), group, true)
			if grant == nil || share == nil {
				t.Fatal("Check headroom for the native worker.")
			}
			defer grant.revoke()
			defer share.revoke()
			ready := make(chan struct{})
			reaped := make(chan bool, 1)
			done := make(chan bool, 1)
			go func() {
				rows, err := wholeRemoteOnce(a, b, share, grant, group, func(ctx context.Context, groups []wholeGroup) ([]wholeResult, error) {
					result, stats, err := runWholeSession(ctx, root, worker, groups, ready)
					reaped <- result == nil && errors.Is(err, context.Canceled) && stats.SetupNs > 0 && stats.CloseNs > 0
					return result, err
				})
				done <- err != nil && rows == nil
			}()
			select {
			case <-done:
				t.Fatal("Native job failed before worker readiness.")
			case <-time.After(2 * time.Minute):
				t.Fatal("Timed out during model verification and startup.")
			case <-ready:
			}
			// Give the first public group time to enter the helper.
			time.Sleep(250 * time.Millisecond)
			start := time.Now()
			if side == "requester" {
				share.revoke()
			} else {
				grant.revoke()
			}
			select {
			case rejected := <-done:
				if !rejected || len(reaped) != 1 || !<-reaped || grant.ctx.Err() == nil || share.ctx.Err() == nil {
					t.Fatal("Expected a discarded job, released permits and a reaped worker.")
				}
			case <-time.After(5 * time.Second):
				t.Fatal("Revocation did not stop the native job.")
			}
			t.Logf("Closed after %s revocation in %s.", side, time.Since(start))
		})
	}
}
