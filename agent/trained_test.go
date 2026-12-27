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

// TestTrainedExpertStorage loads a local Qwen3 model on Apple silicon.
// One temporary provider on the same host holds layer-zero expert blocks.
// The private pipes carry the expected identities, never the model weights.
func TestTrainedExpertStorage(t *testing.T) {
	if runtime.GOOS != "darwin" || runtime.GOARCH != "arm64" || os.Getenv("RAMO_TEST_METAL") != "1" {
		t.Skip("Set RAMO_TEST_METAL=1 on Apple silicon to opt into the local MLX storage test.")
	}
	for _, key := range []string{"RAMO_TEST_LINK", "RAMO_TEST_QWEN", "RAMO_SDK_PYTHON", "RAMO_SDK_AGENT", "RAMO_WORKER"} {
		value := os.Getenv(key)
		if value == "" {
			t.Skipf("Set %s for the trusted-link MLX storage test.", key)
		}
		if key == "RAMO_TEST_LINK" {
			continue
		}
		info, err := os.Stat(value)
		if err != nil || !filepath.IsAbs(value) || (key == "RAMO_TEST_QWEN" && !info.IsDir()) || (key != "RAMO_TEST_QWEN" && !info.Mode().IsRegular()) {
			t.Fatalf("invalid absolute path for %s", key)
		}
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
	p := testAgent(t)
	p.action(command{Op: "configure", Offer: true, Links: []string{link}, Limit: 384})
	s := p.snapshot()
	if !s.Offer || s.Persistent || s.Browse || s.Fingerprint == pin ||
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
			t.Fatal("no matching storage request")
		}
		time.Sleep(10 * time.Millisecond)
	}
	matches := func(v *sessionView) bool {
		return v != nil && v.Fingerprint == pin && v.Route == link && v.Workload == "blocks" &&
			v.Mib == 384 && v.Seconds == 600 && !v.Adaptive && validID(v.Id, 32)
	}
	in := p.snapshot().Incoming
	if !matches(in) || in.State != "pending" || in.Used != 0 || in.Known {
		t.Fatal("unexpected storage request")
	}
	p.action(command{Op: "allow", Id: in.Id, Workload: "blocks", Mib: 384, Seconds: 600})

	// Pause inside the expert context and after release. Both ends must see
	// the same live lease and allocation at each barrier.
	var report struct {
		LoadMS   float64       `json:"load_ms"`
		ReadMS   float64       `json:"read_ms"`
		UploadMS float64       `json:"upload_ms"`
		Local    trainedTiming `json:"local"`
		Remote   trainedTiming `json:"remote"`
		IDs      int           `json:"ids"`
		Written  int64         `json:"bytes_written"`
		Read     int64         `json:"bytes_read"`
		Used     int           `json:"used"`
	}
	if !out.Scan() || strictJSON(out.Bytes(), &report) != nil || !report.Local.valid() || !report.Remote.valid() ||
		report.LoadMS <= 0 || report.ReadMS <= 0 || report.UploadMS <= 0 || report.Written != int64(report.Used) ||
		report.IDs < 2 || report.IDs > 8 || report.Written <= 0 || report.Read <= 0 || report.Used <= 0 || report.Used > 384*MiB {
		t.Fatal("trained expert transfer or token comparison failed")
	}
	checkUsage := func(used int) {
		t.Helper()
		v := p.snapshot().Incoming
		if !matches(v) || v.State != "active" || v.Id != in.Id || v.Used != used {
			t.Fatal("provider and requester disagree about the active storage grant")
		}
	}
	checkUsage(report.Used)
	if _, err = fmt.Fprintln(stdin, "release"); err != nil || !out.Scan() || out.Text() != "0" {
		t.Fatal("SDK did not confirm release of expert blocks")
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
	t.Logf("One warm-up and ten trials per mode, local first. Median timings. Read totals include warm-up.")
	t.Logf("load_ms=%.3f upload_ms=%.3f read_ms=%.3f", report.LoadMS, report.UploadMS, report.ReadMS)
	t.Logf("ids=%d bytes_written=%d bytes_read=%d used_bytes=%d released_used_bytes=0",
		report.IDs, report.Written, report.Read, report.Used)
	t.Logf("local ttft_ms=%.3f decode_tps=%.3f elapsed_ms=%.3f peak_bytes=%.0f",
		report.Local.TTFT, report.Local.Decode, report.Local.Elapsed, report.Local.Peak)
	t.Logf("remote_storage ttft_ms=%.3f decode_tps=%.3f elapsed_ms=%.3f peak_bytes=%.0f",
		report.Remote.TTFT, report.Remote.Decode, report.Remote.Elapsed, report.Remote.Peak)
}
