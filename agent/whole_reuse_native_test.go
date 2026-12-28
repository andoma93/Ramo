package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"sync/atomic"
	"testing"
	"time"
)

func wholeReuseInputs(t *testing.T) (string, string, [][]wholeFixture) {
	t.Helper()
	if os.Getenv("RAMO_TEST_REUSE") != "1" {
		t.Skip("Set RAMO_TEST_REUSE=1 to compare the native helpers on local public prompts.")
	}
	root, worker := os.Getenv("RAMO_TEST_CLUSTER_ROOT"), os.Getenv("RAMO_TEST_EXPERT")
	orders, err := wholeFixtures()
	if err != nil || root == "" || !validExpertHelper(worker) ||
		exec.CommandContext(t.Context(), "/usr/bin/codesign", "--verify", "--strict", worker).Run() != nil {
		t.Fatal("Check the fixture, private RAMO_TEST_CLUSTER_ROOT and signed RAMO_TEST_EXPERT.")
	}
	return root, worker, orders
}

type wholeReuseTrial struct {
	Order     int          `json:"order"`
	Mode      string       `json:"mode"`
	ElapsedNs int64        `json:"elapsed_ns"`
	Matched   int          `json:"matched"`
	Sessions  []wholeOrder `json:"sessions"`
}

// Each fresh group includes verification, startup and release of its own
// helper. Reuse pays each cost once for the same three groups. Alternate the
// two strategies and reverse the public order before comparing wall times.
func TestWholeReuseNativeComparison(t *testing.T) {
	root, worker, orders := wholeReuseInputs(t)
	var trials []wholeReuseTrial
	matched := 0
	for _, trial := range []wholeReuseTrial{
		{Order: 0, Mode: "reuse"}, {Order: 0, Mode: "fresh"},
		{Order: 1, Mode: "fresh"}, {Order: 1, Mode: "reuse"},
	} {
		order := orders[trial.Order]
		width := 1
		if trial.Mode == "reuse" {
			width = len(order)
		}
		begin := time.Now()
		for offset := 0; offset < len(order); offset += width {
			groups := make([]wholeGroup, width)
			for i := range groups {
				groups[i] = order[offset+i].wholeGroup
			}
			start := time.Now()
			results, stats, err := runWholeSession(t.Context(), root, worker, groups, make(chan struct{}))
			elapsed := time.Since(start)
			if err != nil || len(results) != width || stats.HeadroomMiB < wholeBudgetMiB || stats.MinHeadroomMiB < 0 ||
				stats.ObservedPeakBytes == 0 || stats.ObservedPeakBytes > wholeBudgetMiB*MiB ||
				stats.VerifyNs <= 0 || stats.SetupNs <= 0 || stats.CloseNs <= 0 {
				t.Fatalf("Incomplete %s order %d at group %d (capacity refusal: %v)", trial.Mode, trial.Order, offset, errors.Is(err, errWholeCapacity))
			}
			for i, r := range results {
				if !wholeMatches(order[offset+i], r) {
					t.Fatalf("Unmatched tokens in %s order %d group %d", trial.Mode, trial.Order, offset+i)
				}
				trial.Matched += len(r.Tokens)
				results[i].Tokens = nil
			}
			trial.Sessions = append(trial.Sessions, wholeOrder{wholeStats: stats, Order: trial.Order, Groups: results,
				SessionNs: elapsed.Nanoseconds(), Released: true})
		}
		trial.ElapsedNs = time.Since(begin).Nanoseconds()
		matched += trial.Matched
		trials = append(trials, trial)
	}
	data, err := json.Marshal(struct {
		Model            string            `json:"model"`
		Revision         string            `json:"revision"`
		CacheMiB         int               `json:"cache_mib"`
		ProcessBudgetMiB int               `json:"process_budget_mib"`
		Matched          int               `json:"matched"`
		Trials           []wholeReuseTrial `json:"trials"`
	}{qwenModel, shapes[1].asset().Revision, wholeCacheMiB, wholeBudgetMiB, matched, trials})
	if err != nil || matched != 48 {
		t.Fatal("Incomplete comparison.")
	}
	fmt.Println(string(data))
}

// The injected warning can only veto an otherwise healthy host. This test
// never changes system memory pressure, device trust or sharing settings.
func TestWholeReuseNativeLifecycle(t *testing.T) {
	root, worker, orders := wholeReuseInputs(t)
	for _, event := range []string{"pressure", "cancel"} {
		t.Run(event, func(t *testing.T) {
			var warning atomic.Bool
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			w, err := openWholeChecked(ctx, root, worker, func() bool { return wholeNormalPressure() && !warning.Load() })
			if err != nil {
				t.Fatal("Unable to start a local Qwen helper.")
			}
			defer w.Close()
			f := orders[0][0]
			r, err := w.Run(f.wholeGroup)
			if err != nil || !wholeMatches(f, r) {
				t.Fatal("First public group failed.")
			}
			start := time.Now()
			want := errWholeCapacity
			if event == "pressure" {
				warning.Store(true)
			} else {
				want = context.Canceled
				cancel()
			}
			select {
			case <-w.done:
			case <-time.After(5 * time.Second):
				t.Fatal("Idle helper was not reaped automatically.")
			}
			delay := time.Since(start)
			stats, err := w.Close()
			if !errors.Is(err, want) || stats.SetupNs <= 0 || stats.CloseNs <= 0 || stats.ObservedPeakBytes == 0 {
				t.Fatal("Missing lifecycle or release evidence.")
			}
			if r, err := w.Run(f.wholeGroup); err == nil || len(r.Tokens) != 0 {
				t.Fatal("Terminated session accepted another group.")
			}
			t.Logf("Reaped idle helper in %d ns after %s", delay.Nanoseconds(), event)
		})
	}
}
