package main

import (
	"context"
	"os"
	"reflect"
	"testing"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
)

func wholeRemotePair(g wholeGroup) (*identity, *identity, wholeRemoteTerms) {
	a, b := loadRecord(generate()), loadRecord(generate())
	offer := wholeRemoteTerms{Grant: randomID(), Requester: a.fingerprint, Provider: b.fingerprint,
		Revision: shapes[1].asset().Revision, MiB: wholeBudgetMiB, Output: g.Output}
	for i, ids := range g.Prompts {
		offer.Lengths[i] = len(ids)
	}
	return a, b, offer
}

func wholeRemoteExample() wholeGroup {
	return wholeGroup{Prompts: [][]uint32{{1, 2}, {3}}, Output: 2}
}

func wholeRemoteReply() wholeResult {
	return wholeResult{Tokens: [][]uint32{{4, 5}, {6, wholeVocab - 1}}, PeakBytes: 1 << 30}
}

func TestWholeRemoteApprovedTLS(t *testing.T) {
	g := wholeRemoteExample()
	a, b, terms := wholeRemotePair(g)
	share := terms.approveSharing(t.Context(), g, true)
	grant := terms.approveProvider(t.Context(), wholeBudgetMiB, true)
	calls := 0
	run := func(ctx context.Context, groups []wholeGroup) ([]wholeResult, error) {
		calls++
		if ctx.Err() != nil || !reflect.DeepEqual(groups, []wholeGroup{g}) {
			return nil, errProtocol
		}
		return []wholeResult{wholeRemoteReply()}, nil
	}
	rows, err := wholeRemoteOnce(a, b, share, grant, g, run)
	if err != nil || !reflect.DeepEqual(rows, wholeRemoteReply().Tokens) ||
		share.ctx.Err() == nil || grant.ctx.Err() == nil {
		t.Fatal("Expected one matched result and two released permits.")
	}
	// Neither side can reuse its spent permission with a fresh opposite one.
	if _, err = wholeRemoteOnce(a, b, terms.approveSharing(t.Context(), g, true), grant, g, run); err == nil {
		t.Fatal("Provider grant reused.")
	}
	if _, err = wholeRemoteOnce(a, b, share, terms.approveProvider(t.Context(), wholeBudgetMiB, true), g, run); err == nil || calls != 1 {
		t.Fatal("Sharing permission reused.")
	}
}

func TestWholeRemoteRefusalAndBinding(t *testing.T) {
	for _, name := range []string{"sender refused", "provider refused", "sender revoked", "provider revoked", "capacity",
		"different grant", "different requester", "different provider", "different revision", "different output", "different tokens"} {
		t.Run(name, func(t *testing.T) {
			g := wholeRemoteExample()
			a, b, offer := wholeRemotePair(g)
			provider := offer
			room := wholeBudgetMiB
			switch name {
			case "different grant":
				provider.Grant = randomID()
			case "different requester":
				provider.Requester = loadRecord(generate()).fingerprint
			case "different provider":
				offer.Provider = loadRecord(generate()).fingerprint
			case "different revision":
				provider.Revision = shapes[2].asset().Revision
			case "different output":
				provider.Output++
			case "capacity":
				room--
			}
			share := offer.approveSharing(t.Context(), g, name != "sender refused")
			grant := provider.approveProvider(t.Context(), room, name != "provider refused")
			switch name {
			case "sender revoked":
				share.revoke()
			case "provider revoked":
				grant.revoke()
			case "different tokens":
				g.Prompts[1][0]++
			}
			called := false
			reply, err := wholeRemoteOnce(a, b, share, grant, g, func(context.Context, []wholeGroup) ([]wholeResult, error) {
				called = true
				return []wholeResult{wholeRemoteReply()}, nil
			})
			if err == nil || reply != nil || called {
				t.Fatal("An unapproved request reached the provider.")
			}
		})
	}
}

func TestWholeRemoteRevokeInFlight(t *testing.T) {
	for _, side := range []string{"requester", "provider"} {
		t.Run(side, func(t *testing.T) {
			g := wholeRemoteExample()
			a, b, terms := wholeRemotePair(g)
			share := terms.approveSharing(t.Context(), g, true)
			grant := terms.approveProvider(t.Context(), wholeBudgetMiB, true)
			started, stopped := make(chan struct{}), make(chan struct{})
			done := make(chan bool, 1)
			go func() {
				rows, err := wholeRemoteOnce(a, b, share, grant, g, func(ctx context.Context, _ []wholeGroup) ([]wholeResult, error) {
					close(started)
					<-ctx.Done()
					close(stopped)
					// Even a late successful output cannot escape after cancellation.
					return []wholeResult{wholeRemoteReply()}, nil
				})
				done <- err != nil && rows == nil
			}()
			select {
			case <-started:
			case <-time.After(3 * time.Second):
				t.Fatal("The synthetic worker failed to start.")
			}
			if side == "requester" {
				share.revoke()
			} else {
				grant.revoke()
			}
			select {
			case ok := <-done:
				if !ok || grant.ctx.Err() == nil || share.ctx.Err() == nil {
					t.Fatal("A cancelled request produced output or retained permission.")
				}
			case <-time.After(3 * time.Second):
				t.Fatal("Cancellation did not interrupt the worker.")
			}
			select {
			case <-stopped:
			default:
				t.Fatal("The grant returned before worker release.")
			}
		})
	}
}

func TestWholeRemoteBounds(t *testing.T) {
	g := wholeRemoteExample()
	a, b, terms := wholeRemotePair(g)
	for _, lengths := range [][4]int{{}, {65}, {4, 0, 1}, {4, -1}} {
		invalid := terms
		invalid.Lengths = lengths
		if invalid.approveProvider(t.Context(), wholeBudgetMiB, true) != nil {
			t.Fatal("Invalid shapes must be rejected before TLS.")
		}
	}
	for _, out := range []int{0, 33} {
		invalid := terms
		invalid.Output = out
		if invalid.approveProvider(t.Context(), wholeBudgetMiB, true) != nil {
			t.Fatal("Invalid output bound.")
		}
	}
	for _, bad := range []wholeGroup{
		{Output: 2, Prompts: [][]uint32{{wholeVocab, 1}, {2}}},
		{Output: 2, Prompts: [][]uint32{{1}, {2}, {3}, {4}, {5}}},
	} {
		if terms.approveSharing(t.Context(), bad, true) != nil {
			t.Fatal("Expected bounded valid prompts.")
		}
	}
	for _, damage := range []func(*wholeResult){
		func(r *wholeResult) { r.PeakBytes = wholeBudgetMiB*MiB + 1 },
		func(r *wholeResult) { r.KVBytes = r.PeakBytes + 1 },
		func(r *wholeResult) { r.Tokens = r.Tokens[:1] },
		func(r *wholeResult) { r.Tokens[0] = append(r.Tokens[0], 1) },
		func(r *wholeResult) { r.Tokens[1][1] = wholeVocab },
	} {
		terms.Grant = randomID()
		grant := terms.approveProvider(t.Context(), wholeBudgetMiB, true)
		share := terms.approveSharing(t.Context(), g, true)
		rows, err := wholeRemoteOnce(a, b, share, grant, g, func(context.Context, []wholeGroup) ([]wholeResult, error) {
			r := wholeRemoteReply()
			damage(&r)
			return []wholeResult{r}, nil
		})
		if err == nil || rows != nil || grant.ctx.Err() == nil {
			t.Fatal("A partial or out-of-budget result survived.")
		}
	}
}

func TestWholeRemoteMaximumGroup(t *testing.T) {
	g := wholeGroup{Output: 32}
	for i := range 4 {
		prompt := make([]uint32, 64)
		prompt[63] = uint32(i + 1)
		g.Prompts = append(g.Prompts, prompt)
	}
	a, b, terms := wholeRemotePair(g)
	share := terms.approveSharing(t.Context(), g, true)
	grant := terms.approveProvider(t.Context(), wholeBudgetMiB, true)
	rows, err := wholeRemoteOnce(a, b, share, grant, g, func(ctx context.Context, groups []wholeGroup) ([]wholeResult, error) {
		r := wholeResult{PeakBytes: wholeBudgetMiB * MiB}
		for _, ids := range groups[0].Prompts {
			r.Tokens = append(r.Tokens, ids[32:])
		}
		return []wholeResult{r}, ctx.Err()
	})
	if err != nil || len(rows) != 4 {
		t.Fatal("The maximum approved group must fit.")
	}
	for i, row := range rows {
		if !reflect.DeepEqual(row, g.Prompts[i][32:]) {
			t.Fatal("Token order changed.")
		}
	}
}

func TestWholeRemoteNative(t *testing.T) {
	if os.Getenv("RAMO_TEST_WHOLE_REMOTE") != "1" {
		t.Skip("Opt in with RAMO_TEST_WHOLE_REMOTE=1 to share one public group inside this test.")
	}
	root, worker := os.Getenv("RAMO_TEST_CLUSTER_ROOT"), os.Getenv("RAMO_TEST_EXPERT")
	if !expertSupported || root == "" || !validExpertHelper(worker) {
		t.Fatal("Select the verified offline store and signed native worker on Apple silicon.")
	}
	fixtures, err := wholeFixtures()
	if err != nil {
		t.Fatal("Expected verified public Qwen references.")
	}
	f := fixtures[0][0]
	a, b, terms := wholeRemotePair(f.wholeGroup)
	budget := budgetFor(hardware.Detect().TotalMiB, hardware.AvailableMiB(), hardware.Pressure())
	grant := terms.approveProvider(t.Context(), budget.MaximumMiB, true)
	share := terms.approveSharing(t.Context(), f.wholeGroup, true)
	if grant == nil || share == nil {
		t.Fatal("Not enough headroom to preserve the host reserve.")
	}
	start := time.Now()
	rows, err := wholeRemoteOnce(a, b, share, grant, f.wholeGroup, func(ctx context.Context, groups []wholeGroup) ([]wholeResult, error) {
		return runWholeQwen(ctx, root, worker, groups)
	})
	if err != nil || !wholeMatches(f, wholeResult{Tokens: rows}) || grant.ctx.Err() == nil || share.ctx.Err() == nil {
		t.Fatal("Expected exact complete replies and release on a fresh isolated grant.")
	}
	t.Logf("Matched %d public replies of %d tokens over in-memory TLS with verification and release in %s.", len(rows), f.Output, time.Since(start))
}
