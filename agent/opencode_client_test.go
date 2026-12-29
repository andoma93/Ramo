package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// Optional protocol smoke test. Use the actual CLI and profile against the
// real HTTP handler, with a synthetic answer in place of GPU/peer execution.
func TestOpenCodeClient(t *testing.T) {
	exe := os.Getenv("RAMO_TEST_OPENCODE")
	if exe == "" {
		t.Skip("set RAMO_TEST_OPENCODE to the OpenCode CLI executable")
	}
	if !filepath.IsAbs(exe) {
		t.Fatal("provide an absolute path to the CLI")
	}
	raw, err := os.ReadFile("../integrations/opencode/opencode.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, row := range []struct {
		code  byte
		env   string
		title bool
		team  bool
	}{
		{3, "RAMO_TEST_QWEN_TOKENIZER", false, false},
		{4, "RAMO_TEST_DEEPSEEK_TOKENIZER", true, false},
		{4, "RAMO_TEST_DEEPSEEK_TOKENIZER", false, true},
	} {
		id := largeModels[row.code].id
		name := "ramo"
		if row.team {
			id = agentPrefix + id
			name = "ramo-team"
		}
		t.Run(id, func(t *testing.T) {
			var tok *largeTokenizer
			if path := os.Getenv(row.env); path != "" {
				f, err := os.Open(path)
				if err != nil {
					t.Fatal(err)
				}
				defer f.Close()
				tok, err = newLargeTokenizer(row.code, f)
				if err != nil {
					t.Fatal(err)
				}
			}
			var calls, inputs atomic.Int32
			mock := openCodeFixture(func(ctx context.Context, model, prompt string, j *openCodeJob) (func(), int, string) {
				calls.Add(1)
				if model != id || !strings.Contains(prompt, "What is 2 + 2?") || j.limit != maxAnswer {
					return nil, 400, "bad request"
				}
				if tok != nil {
					ids, err := tok.encodeGeneration(prompt, j)
					if err != nil || len(ids) > maxPrompt {
						return nil, 400, "question too long"
					}
					inputs.Store(int32(len(ids)))
				}
				j.publish(&clusterGeneration{Text: "four", Status: "Complete", Tokens: 1})
				return func() {}, 0, ""
			})
			server := httptest.NewUnstartedServer(nil)
			host := server.Listener.Addr().String()
			server.Config.Handler = openCodeHandler{host, mock}
			server.Start()
			defer server.Close()
			out, err := runOpenCode(t, exe, raw, host, id, name, row.title, 20*time.Second)
			if err != nil || calls.Load() != 1 || !bytes.Contains(out, []byte(`"text":"four"`)) || !bytes.Contains(out, []byte(`"reason":"stop"`)) {
				t.Fatalf("OpenCode did not finish one text response (generations %d, error %v)", calls.Load(), err)
			}
			if tok != nil {
				t.Logf("OpenCode request including system text used %d tokens", inputs.Load())
			}
		})
	}
}

func runOpenCode(t *testing.T, exe string, raw []byte, host, id, name string, title bool, timeout time.Duration) ([]byte, error) {
	t.Helper()
	var profile map[string]any
	if err := json.Unmarshal(raw, &profile); err != nil {
		t.Fatal(err)
	}
	if title {
		// Simulate a user-wide agent without overriding other agents.
		delete(profile["agent"].(map[string]any), "title")
	}
	encoded, err := json.Marshal(profile)
	if err != nil {
		t.Fatal(err)
	}
	config := strings.Replace(string(encoded), openCodeAddr, host, 1)
	if config == string(encoded) {
		t.Fatal("profile does not point to the Ramo loopback address")
	}
	dir := t.TempDir()
	ctx, cancel := context.WithTimeout(t.Context(), timeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, exe, "run", "--model", "ramo/"+id, "--agent", name, "--format", "json", "What is 2 + 2?")
	cmd.Dir = dir
	cmd.Env = []string{"HOME=" + dir, "TMPDIR=" + dir, "XDG_CONFIG_HOME=" + dir + "/config", "XDG_DATA_HOME=" + dir + "/data",
		"XDG_CACHE_HOME=" + dir + "/cache", "XDG_STATE_HOME=" + dir + "/state", "PATH=/usr/bin:/bin",
		"HTTP_PROXY=http://127.0.0.1:1", "HTTPS_PROXY=http://127.0.0.1:1", "NO_PROXY=127.0.0.1", "NO_COLOR=1", "OPENCODE_CONFIG_CONTENT=" + config}
	for _, k := range []string{"AUTOUPDATE", "MODELS_FETCH", "SHARE", "PROJECT_CONFIG", "LSP_DOWNLOAD", "DEFAULT_PLUGINS", "CLAUDE_CODE", "EXTERNAL_SKILLS"} {
		cmd.Env = append(cmd.Env, "OPENCODE_DISABLE_"+k+"=1")
	}
	return cmd.Output()
}

// Run the actual CLI, two independent model workers and the final synthesis.
// The isolated profile has no tools or access to the user's OpenCode state.
func TestAgentsOfflineReview(t *testing.T) {
	exe := os.Getenv("RAMO_TEST_OPENCODE")
	if exe == "" || os.Getenv("RAMO_TEST_AGENT_REVIEW") != "1" {
		t.Skip("select the OpenCode CLI and opt in to a full team review")
	}
	if !filepath.IsAbs(exe) {
		t.Fatal("provide the absolute CLI path")
	}
	raw, err := os.ReadFile("../integrations/opencode/opencode.json")
	if err != nil {
		t.Fatal(err)
	}
	bridge, provider, m := offlineTeam(t)
	server := httptest.NewUnstartedServer(nil)
	host := server.Listener.Addr().String()
	server.Config.Handler = openCodeHandler{host, bridge}
	server.Start()
	defer server.Close()
	started := time.Now()
	out, err := runOpenCode(t, exe, raw, host, agentPrefix+m.id, "ramo-team", false, 10*time.Minute)
	if err != nil {
		t.Fatal("OpenCode could not complete its task", err)
	}
	var answer string
	for _, line := range bytes.Split(out, []byte{'\n'}) {
		var event struct {
			Type string
			Part struct{ Text string }
		}
		if json.Unmarshal(line, &event) == nil && event.Type == "text" {
			answer += event.Part.Text
		}
	}
	provider.mu.Lock()
	leases := len(provider.ended)
	provider.mu.Unlock()
	t.Logf("OpenCode team response in %s, remote sessions %d, public answer %q", time.Since(started), leases, answer)
	if leases != 1 || !(strings.Contains(answer, "4") || strings.Contains(strings.ToLower(answer), "four")) {
		t.Fatal("expected a correct answer with one remote reviewer")
	}
}
