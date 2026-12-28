package main

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"testing"
	"time"
)

// Opt in to one full uploaded-bank trial on two temporary TLS identities.
// The requester can only use the approved loopback peer. No discovery, desktop
// pairing, catalog preparation or external model download is involved.
func TestGrantPythonLoopback(t *testing.T) {
	script := os.Getenv("RAMO_TEST_GRANT_SCRIPT")
	if script == "" || !expertSupported {
		t.Skip("Select RAMO_TEST_GRANT_SCRIPT on Apple silicon.")
	}
	python, helper := os.Getenv("RAMO_SDK_PYTHON"), os.Getenv("RAMO_TEST_EXPERT")
	for _, path := range []string{python, script} {
		if st, err := os.Stat(path); err != nil || !filepath.IsAbs(path) || !st.Mode().IsRegular() {
			t.Fatal("Select an absolute SDK interpreter and a trusted local trial script.")
		}
	}
	if !validExpertHelper(helper) || exec.CommandContext(t.Context(), "/usr/bin/codesign", "--verify", "--strict", helper).Run() != nil {
		t.Fatal("Select a signed local RAMO_TEST_EXPERT.")
	}
	model := os.Getenv("RAMO_TEST_GRANT_MODEL")
	if st, err := os.Stat(model); err != nil || !filepath.IsAbs(model) || !st.IsDir() {
		t.Fatal("Select the local Qwen checkpoint directory in RAMO_TEST_GRANT_MODEL.")
	}
	order, schedule := os.Getenv("RAMO_TEST_GRANT_ORDER"), os.Getenv("RAMO_TEST_GRANT_SCHEDULE")
	if order != "0" && order != "1" {
		t.Fatal("Choose order 0 or 1.")
	}
	switch schedule {
	case "queued", "cross", "responsive", "responsive_cross":
	default:
		t.Fatal("Select a supported RAMO_TEST_GRANT_SCHEDULE.")
	}
	path := os.Getenv("RAMO_TEST_GRANT_OUTPUT")
	if _, err := os.Lstat(path); !filepath.IsAbs(path) || !os.IsNotExist(err) {
		t.Fatal("Choose a new absolute RAMO_TEST_GRANT_OUTPUT file.")
	}

	a, b, _, id := trustedExpertSession(t, helper)
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, python, "-I", "-B", "-u", script)
	cmd.Env = append(os.Environ(), "RAMO_TEST_GRANT_ID="+id,
		"HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "HF_HUB_DISABLE_TELEMETRY=1", "TOKENIZERS_PARALLELISM=false")
	var result bytes.Buffer
	cmd.Stderr = &result
	input, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal("Could not open the SDK request pipe.")
	}
	output, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal("Could not open the SDK response pipe.")
	}
	if err = cmd.Start(); err != nil {
		t.Fatal("Could not start the SDK trial.")
	}
	a.runSDKContext(ctx, input, output)
	output.Close()
	if err = cmd.Wait(); err != nil {
		t.Fatalf("Qwen loopback trial failed: %v\n%s", err, result.String())
	}
	waitFor(t, b, func(v screen) bool { return v.Incoming == nil })

	line := bytes.TrimSpace(result.Bytes())
	var report struct {
		Source, Mode, Schedule string
		Order                  *int
		Released               bool
	}
	if bytes.ContainsAny(line, "\r\n") || json.Unmarshal(line, &report) != nil ||
		report.Source != "loopback" || report.Mode != "window_peer" || report.Schedule != schedule ||
		report.Order == nil || strconv.Itoa(*report.Order) != order || !report.Released {
		t.Fatal("Expected a single JSON report for the requested loopback trial and a released grant.")
	}
	file, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		t.Fatal("Could not create the private trial report.")
	}
	_, err = file.Write(append(line, '\n'))
	if closeErr := file.Close(); err != nil || closeErr != nil {
		os.Remove(path)
		t.Fatal("Could not write the trial report.")
	}
}
