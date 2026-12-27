package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"testing"
	"time"
)

type trainedTiming struct {
	TTFT    float64 `json:"ttft_ms"`
	Decode  float64 `json:"decode_tps"`
	Elapsed float64 `json:"elapsed_ms"`
	Peak    float64 `json:"peak_bytes"`
}

func (m trainedTiming) valid() bool {
	return m.TTFT > 0 && m.Decode > 0 && m.Elapsed >= m.TTFT && m.Peak > 0
}

func logTrainedTimings(t *testing.T, mode string, rows []trainedTiming) {
	// With ten timed trials the nearest-rank p95 is the maximum.
	for i, name := range []string{"ttft_ms", "decode_tps", "elapsed_ms", "peak_bytes"} {
		var values [10]float64
		for j, row := range rows {
			values[j] = [4]float64{row.TTFT, row.Decode, row.Elapsed, row.Peak}[i]
		}
		slices.Sort(values[:])
		t.Logf("%s %s median=%.3f p95=%.3f", mode, name, (values[4]+values[5])/2, values[9])
	}
}

// TestTrainedExpertStorage loads a local Qwen3 model on Apple silicon.
// One temporary provider on the same host holds or executes layer-zero experts
// or runs a contiguous range of decoder layers.
// The private pipes carry the expected identities, never the model weights.
func TestTrainedExpertStorage(t *testing.T) {
	if runtime.GOOS != "darwin" || runtime.GOARCH != "arm64" || os.Getenv("RAMO_TEST_METAL") != "1" {
		t.Skip("Set RAMO_TEST_METAL=1 on Apple silicon to opt into the local MLX expert test.")
	}
	for _, key := range []string{"RAMO_TEST_LINK", "RAMO_TEST_QWEN", "RAMO_SDK_PYTHON", "RAMO_SDK_AGENT", "RAMO_WORKER"} {
		value := os.Getenv(key)
		if value == "" {
			t.Skipf("Set %s for the trusted-link MLX expert test.", key)
		}
		if key == "RAMO_TEST_LINK" {
			continue
		}
		info, err := os.Stat(value)
		if err != nil || !filepath.IsAbs(value) || (key == "RAMO_TEST_QWEN" && !info.IsDir()) || (key != "RAMO_TEST_QWEN" && !info.Mode().IsRegular()) {
			t.Fatalf("invalid absolute path for %s", key)
		}
	}
	plan := os.Getenv("RAMO_TEST_PLAN")
	if plan == "" {
		plan = "storage"
	}
	auto := os.Getenv("RAMO_TEST_AUTO") == "1"
	if auto && plan != "stage" {
		t.Fatal("automatic placement requires RAMO_TEST_PLAN=stage")
	}
	approval := command{Op: "allow", Workload: "blocks", Mib: 384, Seconds: 600}
	stageCount := 2
	var expert string
	switch plan {
	case "storage", "cache", "prefetch":
	case "remote", "paired", "stage":
		approval.Workload = "qwen"
		if plan == "stage" {
			if raw := os.Getenv("RAMO_TEST_STAGE_LAYERS"); raw != "" {
				n, err := strconv.Atoi(raw)
				if err != nil || n < 1 || n > 4 {
					t.Fatal("RAMO_TEST_STAGE_LAYERS must be between 1 and 4")
				}
				stageCount = n
			}
			approval.Workload, approval.Mib = "stage", (expertBank{layers: stageCount}).minimumMiB()
		}
		approval.Cpu, approval.Gpu, approval.Model = true, true, true
		expert = os.Getenv("RAMO_TEST_EXPERT")
		if expert == "" {
			t.Skip("Set RAMO_TEST_EXPERT to the installed ramo-expert for compute trials.")
		}
		if !validExpertHelper(expert) {
			t.Fatal("expected an absolute, local, non-symlink RAMO_TEST_EXPERT on macOS 15 or later")
		}
	default:
		t.Fatal("RAMO_TEST_PLAN must be storage, cache, prefetch, remote, paired or stage")
	}
	link := os.Getenv("RAMO_TEST_LINK")
	ctx, cancel := context.WithTimeout(t.Context(), 9*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, os.Getenv("RAMO_SDK_PYTHON"), "-I", "-B", "-u", "testdata/trained.py")
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal("cannot read installed SDK results")
	}
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal("cannot send test identity")
	}
	if err = cmd.Start(); err != nil {
		t.Fatal("cannot launch the installed SDK test")
	}
	defer func() {
		stdin.Close()
		if cmd.ProcessState == nil {
			cancel()
			stdout.Close()
			_ = cmd.Wait()
		}
	}()

	// Do not advertise until the installed wheel and local model both work.
	out := bufio.NewScanner(stdout)
	if !out.Scan() || !validID(out.Text(), 64) {
		t.Fatal("installed SDK, packaged agent or local MLX baseline unavailable")
	}
	pin := out.Text()
	trusted := os.Getenv("RAMO_TEST_TRUSTED") == "1"
	var p *agent
	if trusted {
		// Pair only the SDK identity from our private pipe. Save in a temporary
		// directory, then reconstruct the provider before opening the link.
		owner := policyOwner(t)
		if !owner.save(map[string]bool{pin: false}) {
			t.Fatal("cannot create isolated pairing")
		}
		first := newAgent(owner, "")
		first.action(command{Op: "trust", Fingerprint: pin})
		p = newAgent(owner, os.Getenv("RAMO_WORKER"))
		t.Cleanup(func() { p.action(command{Op: "reset"}) })
		if saved := p.snapshot().Known; len(saved) != 1 || saved[0].Access == nil || !saved[0].Access.Trusted {
			t.Fatal("isolated trust did not survive restart")
		}
		approval.Seconds = 2
	} else {
		p = testAgent(t)
	}
	p.expert = expert
	p.action(command{Op: "configure", Offer: true, Links: []string{link}, Limit: approval.Mib})
	s := p.snapshot()
	if !s.Offer || s.Persistent != trusted || s.Browse || s.Fingerprint == pin ||
		!slices.ContainsFunc(s.Links, func(l linkView) bool { return l.Enabled && l.Id == link && l.Port > 0 }) ||
		slices.ContainsFunc(s.Links, func(l linkView) bool { return l.Enabled && l.Id != link }) {
		t.Fatal("isolated provider unavailable on the selected link")
	}
	if json.NewEncoder(stdin).Encode([2]string{s.Alias, s.Fingerprint}) != nil {
		t.Fatal("cannot send test identity to installed SDK")
	}
	deadline := time.Now().Add(25 * time.Second)
	for p.snapshot().Incoming == nil {
		if time.Now().After(deadline) || ctx.Err() != nil {
			t.Fatal("no matching expert request")
		}
		time.Sleep(10 * time.Millisecond)
	}
	matches := func(v *sessionView) bool {
		return v != nil && v.Fingerprint == pin && v.Route == link && v.Workload == approval.Workload &&
			v.Mib == approval.Mib && v.Seconds == approval.Seconds && !v.Adaptive && validID(v.Id, 32)
	}
	in := p.snapshot().Incoming
	if !matches(in) || in.Known != trusted || in.Automatic != trusted || in.Trusted != trusted ||
		in.RequestedUnlimited != trusted || (!trusted && (in.State != "pending" || in.Used != 0)) {
		t.Fatal("unexpected expert request")
	}
	if !trusted {
		approval.Id = in.Id
		p.action(approval)
	}

	// Pause inside the expert context and after release. Both ends must see
	// the same live lease and allocation at each barrier.
	var report struct {
		LoadMS    float64          `json:"load_ms"`
		ReadMS    float64          `json:"read_ms"`
		UploadMS  float64          `json:"upload_ms"`
		Local     []trainedTiming  `json:"local"`
		Remote    []trainedTiming  `json:"remote"`
		IDs       int              `json:"ids"`
		UnseenIDs int              `json:"unseen_ids"`
		Written   int64            `json:"bytes_written"`
		Read      int64            `json:"bytes_read"`
		Used      int              `json:"used"`
		Sent      int64            `json:"sent_bytes"`
		Received  int64            `json:"received_bytes"`
		Calls     int              `json:"calls"`
		ComputeMS float64          `json:"compute_ms"`
		Stats     map[string]int64 `json:"stats"`
		Paired    json.RawMessage  `json:"paired"`
	}
	if !out.Scan() || strictJSON(out.Bytes(), &report) != nil || len(report.Local) != 10 || len(report.Remote) != 10 ||
		report.LoadMS <= 0 || report.UploadMS <= 0 || report.Written != int64(report.Used) ||
		report.IDs < 2 || report.IDs > 8 || report.UnseenIDs < 1 || report.UnseenIDs > 8 ||
		report.Used <= 0 || report.Used > approval.Mib*MiB {
		t.Fatal("trained expert transfer or token comparison failed")
	}
	for i := range report.Local {
		if !report.Local[i].valid() || !report.Remote[i].valid() {
			t.Fatal("missing or invalid MLX timings")
		}
	}
	cacheKeys := []string{"hits", "misses", "evictions", "prefetched", "useful", "unused", "resident_bytes", "peak_bytes", "steps"}
	if plan == "paired" || plan == "stage" {
		var details struct {
			IDs       bool `json:"same_ids"`
			Stream    bool `json:"api_stream_match"`
			Pairs     int  `json:"pairs"`
			Bank      int  `json:"bank_bytes"`
			Layer     int  `json:"layer"`
			Layers    int  `json:"stage_layers"`
			Placement *struct {
				Layer     int     `json:"layer"`
				Layers    int     `json:"layers"`
				Remote    bool    `json:"remote"`
				Target    int     `json:"target_mib"`
				Bytes     int     `json:"weight_bytes"`
				P95       float64 `json:"p95_ms"`
				Speed     float64 `json:"mib_per_sec"`
				Upload    float64 `json:"upload_s"`
				Remaining *int    `json:"remaining_s"`
				Reason    string  `json:"reason"`
			} `json:"placement"`
		}
		if json.Unmarshal(report.Paired, &details) != nil || !details.IDs || details.Pairs != 10 || details.Bank != report.Used {
			t.Fatal("unexpected paired trial")
		}
		if auto {
			choice := details.Placement
			if choice == nil || !details.Stream || !choice.Remote || choice.Layer != details.Layer || choice.Layers != details.Layers ||
				choice.Layers < 1 || choice.Layers > min(stageCount, 2) || choice.Target != 600 || choice.Bytes != report.Used ||
				choice.P95 <= 0 || choice.P95 > 15 || choice.Speed <= 0 || choice.Upload <= 0 || choice.Upload > 180 ||
				choice.Reason == "" || (choice.Remaining == nil) != trusted ||
				(!trusted && choice.Upload+30 > float64(*choice.Remaining)) {
				t.Fatal("unexpected automatic stage placement")
			}
			stageCount = choice.Layers
		}
	}
	if plan == "stage" && (report.Used != stageCount*stageLayerBytes || report.Sent != report.Received) {
		t.Fatal("expected all requested decoder layers and symmetric hidden states")
	}
	if plan == "remote" || plan == "paired" || plan == "stage" {
		if report.Calls < 11 || report.Sent <= 0 || report.Received <= 0 || report.ComputeMS <= 0 ||
			report.Read != 0 || report.ReadMS != 0 || report.Stats != nil {
			t.Fatal("missing or inconsistent remote expert metrics")
		}
	} else {
		stats := report.Stats
		for _, k := range cacheKeys {
			if n, ok := stats[k]; !ok || n < 0 {
				t.Fatal("missing or invalid cache counter")
			}
		}
		if report.Read <= 0 || report.ReadMS <= 0 || report.Calls != 0 || report.Sent != 0 || report.Received != 0 ||
			report.ComputeMS != 0 || stats["misses"] == 0 || stats["peak_bytes"] > 64*MiB ||
			stats["resident_bytes"] > stats["peak_bytes"] || stats["prefetched"] != stats["useful"]+stats["unused"] ||
			(plan == "storage" && (stats["peak_bytes"] != 0 || stats["hits"] != 0)) ||
			(plan != "storage" && stats["peak_bytes"] == 0) || (plan != "prefetch" && stats["prefetched"] != 0) {
			t.Fatal("missing or inconsistent expert storage metrics")
		}
	}
	checkUsage := func(used int) {
		t.Helper()
		v := p.snapshot().Incoming
		if !matches(v) || v.State != "active" || v.Id != in.Id || v.Used != used ||
			v.Unlimited != trusted || v.Trusted != trusted || (trusted && v.Remaining != 0) {
			t.Fatal("provider and requester disagree about the active grant")
		}
	}
	checkUsage(report.Used)
	if _, err = fmt.Fprintln(stdin, "release"); err != nil || !out.Scan() || out.Text() != "0" {
		t.Fatal("SDK did not confirm release of the expert bank")
	}
	checkUsage(0)
	if _, err = fmt.Fprintln(stdin, "close"); err != nil || out.Scan() || out.Err() != nil || cmd.Wait() != nil {
		t.Fatal("installed SDK did not close cleanly")
	}
	deadline = time.Now().Add(5 * time.Second)
	for p.snapshot().Incoming != nil {
		if time.Now().After(deadline) {
			t.Fatal("test provider retained an incoming grant")
		}
		time.Sleep(10 * time.Millisecond)
	}
	if trusted {
		p.action(command{Op: "revokeAccess", Fingerprint: pin})
		if saved := p.snapshot().Known; len(saved) != 1 || saved[0].Access != nil || p.snapshot().AccessError != "" {
			t.Fatal("temporary trust did not clear")
		}
		t.Log("Automatic trust verified after restart, open-ended grant released and permission revoked.")
	}
	if plan == "paired" || plan == "stage" {
		t.Logf("Same host, ten alternating pairs. Totals include warm-up, held-out input and final remote-only run. Paired report %s", report.Paired)
	} else {
		t.Logf("Same host, local first, then %s. Each mode has one warm-up and ten timed trials. Totals include warm-up and exclude the unseen prompt.", plan)
	}
	t.Logf("load_ms=%.3f upload_ms=%.3f ids=%d unseen_ids=%d bytes_written=%d used_bytes=%d released_used_bytes=0",
		report.LoadMS, report.UploadMS, report.IDs, report.UnseenIDs, report.Written, report.Used)
	if plan == "remote" || plan == "paired" || plan == "stage" {
		t.Logf("sent_bytes=%d received_bytes=%d calls=%d compute_ms=%.3f",
			report.Sent, report.Received, report.Calls, report.ComputeMS)
	} else {
		t.Logf("bytes_read=%d read_ms=%.3f", report.Read, report.ReadMS)
		for _, key := range cacheKeys {
			t.Logf("cache_%s=%d", key, report.Stats[key])
		}
	}
	logTrainedTimings(t, "local", report.Local)
	logTrainedTimings(t, plan, report.Remote)
}
