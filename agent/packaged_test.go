package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

type packagedRun struct {
	Goal  string `json:"goal"`
	Setup int64  `json:"setupNs"`
	Batch int64  `json:"runNs"`
	Local int    `json:"local"`
	Large int    `json:"large"`
	Small int    `json:"small"`
}

type packagedReport struct {
	Storage int64         `json:"storageNs"`
	Runs    []packagedRun `json:"runs"`
}

// Only numerical measurements and known goal names reach the test log.
func (r packagedReport) log(t *testing.T) {
	t.Helper()
	const jobs, rounds = 12, 10
	goals := []string{"local", "speed", "capacity", "throughput"}
	if r.Storage <= 0 || len(r.Runs) != len(goals)*rounds {
		t.Fatal("missing packaged measurements")
	}
	t.Logf("Same host, four temporary providers. Three 1 MiB blocks written and verified in %.3f ms including placement and probes.", float64(r.Storage)/1e6)
	for i, run := range r.Runs {
		slot := i % len(goals)
		if i/len(goals)%2 == 1 {
			slot = len(goals) - 1 - slot
		}
		if run.Goal != goals[slot] || run.Setup <= 0 || run.Batch <= 0 ||
			min(run.Local, run.Large, run.Small) < 0 || run.Local+run.Large+run.Small != jobs ||
			(run.Goal == "capacity" && run.Large != jobs) || (run.Goal == "local" && run.Local != jobs) {
			t.Fatal("invalid packaged schedule measurements")
		}
		t.Logf("Round %02d %-10s setup %.3f ms, batch %.3f ms, total %.3f ms, jobs local/32 MiB/16 MiB %d/%d/%d",
			i/len(goals)+1, run.Goal, float64(run.Setup)/1e6, float64(run.Batch)/1e6, float64(run.Setup+run.Batch)/1e6, run.Local, run.Large, run.Small)
	}
	for _, goal := range goals {
		var setups, batches, totals []int64
		var local, large, small int
		for _, run := range r.Runs {
			if run.Goal == goal {
				setups = append(setups, run.Setup)
				batches = append(batches, run.Batch)
				totals = append(totals, run.Setup+run.Batch)
				local += run.Local
				large += run.Large
				small += run.Small
			}
		}
		// With ten observations, the nearest-rank p95 is the maximum.
		times := func(values []int64) string {
			slices.Sort(values)
			return fmt.Sprintf("%.3f/%.3f", float64(values[4]+values[5])/2e6, float64(values[9])/1e6)
		}
		t.Logf("%s, ten rounds. Median/p95 ms for setup %s, batch %s, total %s, jobs local/32 MiB/16 MiB %d/%d/%d",
			goal, times(setups), times(batches), times(totals), local, large, small)
	}
}

// TestPackagedSDK is opt-in. Only select a trusted interface. One installed
// SDK and one packaged requester discover four test-owned providers on the
// same computer. These measurements do not measure Wi-Fi link performance.
func TestPackagedSDK(t *testing.T) {
	link := os.Getenv("RAMO_TEST_LINK")
	if link == "" || os.Getenv("RAMO_WORKER") == "" || os.Getenv("RAMO_SDK_AGENT") == "" || os.Getenv("RAMO_SDK_PYTHON") == "" {
		t.Skip("Set RAMO_TEST_LINK, RAMO_WORKER, RAMO_SDK_AGENT and RAMO_SDK_PYTHON for the trusted-link packaged test.")
	}
	for _, name := range []string{"RAMO_WORKER", "RAMO_SDK_AGENT", "RAMO_SDK_PYTHON"} {
		path := os.Getenv(name)
		if info, err := os.Stat(path); !filepath.IsAbs(path) || err != nil || !info.Mode().IsRegular() {
			t.Fatalf("%s must be an absolute path to the installed executable", name)
		}
	}
	ctx, cancel := context.WithTimeout(t.Context(), 90*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, os.Getenv("RAMO_SDK_PYTHON"), "-I", "-B", "-u", "testdata/packaged.py")
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal("cannot read installed SDK results")
	}
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal("cannot send test identities to the SDK")
	}
	if err = cmd.Start(); err != nil {
		t.Fatal("cannot launch installed SDK test")
	}
	defer func() {
		stdin.Close()
		if cmd.ProcessState == nil {
			cancel()
			stdout.Close()
			_ = cmd.Wait()
		}
	}()
	out := bufio.NewScanner(stdout)
	if !out.Scan() || !validID(out.Text(), 64) {
		t.Fatal("installed wheel or packaged agent unavailable")
	}
	pin := out.Text()
	requested := []int{256, 256, 32, 32}
	approved := []int{256, 128, 32, 16}
	kinds := []string{"blocks", "blocks", "moe", "moe"}
	providers := []*agent{testAgent(t), testAgent(t), testAgent(t), testAgent(t)}
	var identities [][2]string
	for i, p := range providers {
		p.action(command{Op: "configure", Offer: true, Links: []string{link}, Limit: approved[i]})
		s := p.snapshot()
		if !s.Offer || s.Persistent || !slices.ContainsFunc(s.Links, func(l linkView) bool {
			return l.Enabled && l.Id == link && l.Port > 0
		}) {
			t.Fatal("test provider could not offer on the selected link")
		}
		identities = append(identities, [2]string{s.Alias, s.Fingerprint})
	}
	if json.NewEncoder(stdin).Encode(identities) != nil {
		t.Fatal("failed to send test identities")
	}

	// The private pipe gives both ends the exact expected fingerprints.
	// An unrelated request or a stale review never gets an approval.
	ids := make([]string, len(providers))
	for i, p := range providers {
		deadline := time.Now().Add(25 * time.Second)
		for {
			s := p.snapshot().Incoming
			if s != nil {
				if s.Fingerprint != pin || s.Known || s.State != "pending" || s.Route != link ||
					s.Workload != kinds[i] || s.Adaptive || s.Mib != requested[i] || s.Seconds != 120 ||
					s.Used != 0 || !validID(s.Id, 32) {
					t.Fatalf("unexpected request at test provider %d", i+1)
				}
				ids[i] = s.Id
				p.action(workload("allow", kinds[i], s.Id, approved[i], false))
				break
			}
			if time.Now().After(deadline) || ctx.Err() != nil {
				t.Fatalf("no matching SDK request at test provider %d", i+1)
			}
			time.Sleep(10 * time.Millisecond)
		}
	}
	var report packagedReport
	if !out.Scan() || strictJSON(out.Bytes(), &report) != nil {
		t.Fatal("installed SDK failed storage, route, hardware or scheduling checks")
	}
	for i, p := range providers {
		s := p.snapshot().Incoming
		if s == nil || s.State != "active" || s.Id != ids[i] || s.Fingerprint != pin ||
			s.Workload != kinds[i] || s.Adaptive || s.Mib != approved[i] || s.Seconds != 120 ||
			s.Route != link || s.Used != []int{2 * MiB, MiB, 0, 0}[i] {
			t.Fatalf("unexpected state before revocation at test provider %d", i+1)
		}
	}
	providers[1].action(command{Op: "close", Id: ids[1]})
	if _, err = fmt.Fprintln(stdin, "revoked"); err != nil || !out.Scan() || out.Text() != "closed" {
		t.Fatal("failed to isolate the revoked storage grant")
	}
	if out.Scan() || out.Err() != nil || cmd.Wait() != nil {
		t.Fatal("unexpected packaged test exit")
	}
	for _, p := range providers {
		deadline := time.Now().Add(5 * time.Second)
		for p.snapshot().Incoming != nil {
			if time.Now().After(deadline) {
				t.Fatal("provider retained an incoming grant")
			}
			time.Sleep(10 * time.Millisecond)
		}
	}
	report.log(t)
	t.Log("One storage grant revoked independently. Surviving blocks and both CPUs verified. No outstanding grants.")
}
