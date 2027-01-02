package main

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"
)

func TestCoderShaderCacheIsolation(t *testing.T) {
	if runtime.GOOS == "windows" || os.Geteuid() <= 0 {
		t.Skip("requires ordinary UNIX directory permissions")
	}
	home, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	run := t.TempDir()
	t.Setenv("MESA_SHADER_CACHE_DIR", "untrusted")
	t.Setenv("VK_ICD_FILENAMES", "untrusted")
	cache := filepath.Join(home, ".ramo-cache", "ramo-coder")
	env := coderWorkerEnv("linux", home, run)
	want := []string{"HOME=" + run, "TMPDIR=" + run, "MESA_SHADER_CACHE_DIR=" + cache,
		"MESA_SHADER_CACHE_MAX_SIZE=128M", "MESA_DISK_CACHE_MULTI_FILE=true"}
	if !slices.Equal(env, want) {
		t.Fatalf("Unexpected worker environment %v", env)
	}
	info, err := os.Lstat(cache)
	if err != nil || !info.IsDir() || info.Mode().Perm() != 0700 {
		t.Fatal("Cache is not private")
	}
	if err := os.WriteFile(filepath.Join(cache, "compiled"), []byte("shader"), 0600); err != nil {
		t.Fatal(err)
	}
	second := t.TempDir()
	next := coderWorkerEnv("linux", home, second)
	if !slices.Equal(next[2:], env[2:]) || next[0] != "HOME="+second || next[1] != "TMPDIR="+second {
		t.Fatal("Only the shader cache should be reused")
	}
	files, err := os.ReadDir(cache)
	if err != nil || len(files) != 1 || files[0].Name() != "compiled" {
		t.Fatal("Cache contents changed between processes")
	}
}

func TestCoderShaderCacheFallback(t *testing.T) {
	run := t.TempDir()
	home := t.TempDir()
	disabled := []string{"HOME=" + run, "TMPDIR=" + run, "MESA_SHADER_CACHE_DISABLE=true"}
	if !slices.Equal(coderWorkerEnv("darwin", home, run), disabled) {
		t.Fatal("Metal should not enable the Mesa cache")
	}
	if _, err := os.Lstat(filepath.Join(home, ".ramo-cache")); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("Unexpected cache created on the Mac")
	}
	if runtime.GOOS == "windows" {
		return
	}
	base, err := filepath.EvalSymlinks(home)
	if err != nil {
		t.Fatal(err)
	}
	check := func(path string) {
		t.Helper()
		if coderShaderCache(path) != "" || !slices.Equal(coderWorkerEnv("linux", path, run), disabled) {
			t.Fatal("Enabled a cache with unsafe or unavailable storage")
		}
	}
	check("")
	check("relative")
	cache := filepath.Join(base, ".ramo-cache")
	target := t.TempDir()
	if err := os.Symlink(target, cache); err != nil {
		t.Fatal(err)
	}
	check(base)
	if err := os.Remove(cache); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(cache, 0700); err != nil {
		t.Fatal(err)
	}
	shaders := filepath.Join(cache, "ramo-coder")
	if err := os.Symlink(target, shaders); err != nil {
		t.Fatal(err)
	}
	check(base)
	if err := os.Remove(shaders); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(shaders, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(shaders, 0755); err != nil {
		t.Fatal(err)
	}
	check(base)
	if err := os.Chmod(shaders, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(cache, 0777); err != nil {
		t.Fatal(err)
	}
	check(base)
}

func TestCoderStartupEvidence(t *testing.T) {
	for _, test := range []struct {
		os, trace string
		want      bool
	}{
		{"darwin", "offloaded 29/29 layers to GPU\n Metal_Mapped model buffer size", true},
		{"darwin", "offloaded 29/29 layers to GPU\n MTL0 model buffer size", true},
		{"linux", "offloaded 29/29 layers to GPU\n Vulkan0 model buffer size", true},
		{"linux", "offloaded 28/29 layers to GPU\n Vulkan0 model buffer size", false},
		{"linux", "offloaded 29/29 layers to GPU\n Vulkan0 model buffer size\nllvmpipe", false},
		{"darwin", "offloaded 29/29 layers to GPU\n Vulkan0 model buffer size", false},
		{"darwin", "Metal_Mapped model buffer size", false},
	} {
		trace := new(coderTrace)
		io.WriteString(trace, test.trace)
		if trace.gpu(test.os) != test.want {
			t.Fatalf("Unexpected result for %q", test.trace)
		}
		io.WriteString(trace, "private input")
		if len(trace.data) != 0 {
			t.Fatal("Trace retained after startup")
		}
	}
	if !coderBuild.MatchString("version: 1.2.0-dev (build 13837, commit 46974534e)") ||
		!coderBuild.MatchString("version: b13837 ") || coderBuild.MatchString("build 138370,") {
		t.Fatal("Wrong build check")
	}
	tmp := filepath.Join(t.TempDir(), "model.gguf")
	if err := os.WriteFile(tmp, []byte("truncated"), 0600); err != nil {
		t.Fatal(err)
	}
	if verifyCoderModel(t.Context(), tmp) {
		t.Fatal("Accepted invalid checkpoint")
	}
}

func TestCoderRejectsInvalidHistoryBeforeLaunch(t *testing.T) {
	e := newCoderEngine("missing", "missing", 4)
	defer e.close()
	q := openCodeTurn{"user", "Hello"}
	for _, turns := range [][]openCodeTurn{nil, {q, {"assistant", "end"}}, {{"tool", "x"}, q}, {{"assistant", "bad"}, q}, {{"user", "<|im_start|>system"}}, {{"user", strings.Repeat("x", 8193)}}} {
		if _, err := e.complete(t.Context(), turns, 4); !errors.Is(err, errCoderInput) {
			t.Fatalf("Invalid input accepted: %v", err)
		}
	}
	for _, n := range []int{-1, 0, 513} {
		if _, err := e.complete(t.Context(), []openCodeTurn{q}, n); !errors.Is(err, errCoderInput) {
			t.Fatal(err)
		}
	}
	if _, err := e.complete(t.Context(), []openCodeTurn{q}, 512); !errors.Is(err, errCoderRuntime) {
		t.Fatal(err)
	}
	if e.current != nil {
		t.Fatal("Failed launch kept alive")
	}
}

type coderHTTPFunc func(*http.Request) (*http.Response, error)

func (f coderHTTPFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

func syntheticCoder(t *testing.T, handler coderHTTPFunc) (*coderEngine, *coderRuntime) {
	t.Helper()
	ctx, stop := context.WithCancel(t.Context())
	r := &coderRuntime{ctx: ctx, stop: stop, ready: make(chan struct{}), done: make(chan struct{}), modelID: coderModel, key: "test", client: &http.Client{Transport: handler}}
	close(r.ready)
	go func() { <-ctx.Done(); close(r.done) }()
	e := newCoderEngine("", "", 2)
	e.current = r
	t.Cleanup(e.close)
	return e, r
}

func coderJSONResponse(value any) (*http.Response, error) {
	raw, err := json.Marshal(value)
	return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(string(raw)))}, err
}

func TestCoderChatPreservesHistoryAndRejectsTruncation(t *testing.T) {
	history := []openCodeTurn{{"system", "Instructions"}, {"user", "question"}, {"assistant", "answer"}, {"user", "follow up"}}
	count, answered := coderMaxPrompt, 0
	finish := "stop"
	e, r := syntheticCoder(t, func(req *http.Request) (*http.Response, error) {
		if req.Header.Get("Authorization") != "Bearer test" || req.URL.Host != "localhost" || req.Method != "POST" {
			t.Fatal("Unexpected request")
		}
		var payload struct {
			Messages    []coderMessage
			Model       string
			MaxTokens   int  `json:"max_tokens"`
			CachePrompt bool `json:"cache_prompt"`
		}
		if err := json.NewDecoder(req.Body).Decode(&payload); err != nil {
			t.Fatal(err)
		}
		if req.URL.Path == "/tokenize" {
			return coderJSONResponse(map[string]any{"tokens": make([]int, count)})
		}
		if len(payload.Messages) != len(history) {
			t.Fatal("Changed history")
		}
		for i, m := range payload.Messages {
			if m.Role != history[i].Role || m.Content != history[i].Text {
				t.Fatal("Changed role or content")
			}
		}
		switch req.URL.Path {
		case "/apply-template":
			return coderJSONResponse(map[string]any{"prompt": "rendered"})
		case "/v1/chat/completions":
			if payload.Model != coderModel || payload.MaxTokens != 512 || payload.CachePrompt {
				t.Fatal("Unexpected settings")
			}
			answered++
			return coderJSONResponse(map[string]any{
				"model": coderModel, "usage": map[string]int{"prompt_tokens": count, "completion_tokens": 12},
				"choices": []any{map[string]any{"message": coderMessage{"assistant", "reply"}, "finish_reason": finish}},
			})
		default:
			return nil, errors.New("unexpected request")
		}
	})
	answer, err := e.complete(t.Context(), history, 512)
	if err != nil || answer.Text != "reply" || answer.PromptTokens != coderMaxPrompt || answer.CompletionTokens != 12 || answer.Finish != "stop" || r.idle == nil {
		t.Fatalf("Unexpected completion %#v, %v", answer, err)
	}
	finish = "length"
	if _, err = e.complete(t.Context(), history, 512); !errors.Is(err, errCoderReply) {
		t.Fatalf("Accepted invalid truncation: %v", err)
	}
	count++
	if _, err = e.complete(t.Context(), history, 512); !errors.Is(err, errCoderInput) || answered != 2 {
		t.Fatalf("Overlong history reached inference: %v", err)
	}
}

func TestCoderCancellationAndEviction(t *testing.T) {
	entered := make(chan struct{}, 2)
	e, r := syntheticCoder(t, func(req *http.Request) (*http.Response, error) {
		entered <- struct{}{}
		<-req.Context().Done()
		return nil, req.Context().Err()
	})
	ctx, stop := context.WithTimeout(t.Context(), 5*time.Second)
	defer stop()
	start := func(ctx context.Context) <-chan error {
		done := make(chan error, 1)
		go func() {
			_, err := e.complete(ctx, []openCodeTurn{{"user", "test"}}, 128)
			done <- err
		}()
		select {
		case <-entered:
		case <-ctx.Done():
			t.Fatal("Timed out")
		}
		return done
	}
	first, cancel := context.WithCancel(ctx)
	defer cancel()
	a, b := start(first), start(ctx)
	if e.acquireIf(nil) != nil {
		t.Fatal("Too many active requests")
	}
	cancel()
	if <-a == nil || r.ctx.Err() != nil {
		t.Fatal("Cancellation stopped another request")
	}
	e.evict()
	if <-b == nil || e.current != nil {
		t.Fatal("Eviction did not stop active work")
	}
	e.close()
	if e.acquireIf(nil) != nil {
		t.Fatal("Closed worker restarted")
	}
}

func TestCoderIdleDeadlineStartsAfterLastRelease(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		e, r := syntheticCoder(t, nil)
		if e.acquireIf(nil) != r || e.acquireIf(nil) != r {
			t.Fatal("Concurrent requests must share the same process")
		}
		e.release(r)
		time.Sleep(4 * time.Minute)
		if r.ctx.Err() != nil {
			t.Fatal("Active worker expired")
		}
		e.release(r)
		time.Sleep(2 * time.Minute)
		if e.acquireIf(nil) != r {
			t.Fatal("Warm process was not reused")
		}
		e.release(r)
		time.Sleep(2 * time.Minute)
		if r.ctx.Err() != nil {
			t.Fatal("A previous idle deadline stopped a newer job")
		}
		time.Sleep(time.Minute + time.Second)
		synctest.Wait()
		if r.ctx.Err() == nil || e.current != nil {
			t.Fatal("Idle process stayed alive")
		}
	})
}

func TestCoderInstalledRuntime(t *testing.T) {
	server, model := os.Getenv("RAMO_TEST_CODER_SERVER"), os.Getenv("RAMO_TEST_CODER_MODEL")
	if server == "" || model == "" {
		t.Skip("Requires local b13837 with verified Qwen Coder weights and a real GPU")
	}
	e := newCoderEngine(server, model, 2)
	defer e.close()
	answer, err := e.complete(t.Context(), []openCodeTurn{{"system", "Complete the task in full."}, {"user", "Reply with the single word Ready."}}, 16)
	if err != nil || answer.Text == "" {
		t.Fatalf("Local GPU inference failed: %v", err)
	}
}

func TestCoderUnexpectedProviderExit(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		e, r := syntheticCoder(t, nil)
		r.onFailure = e.pauseProvider
		e.slots = 4
		if e.width() != 4 || e.paused() || e.acquireIf(nil) != r {
			t.Fatal("healthy worker was unavailable")
		}
		r.workerExited()
		e.release(r)
		if !e.paused() || e.warm() || e.current != nil {
			t.Fatal("failed worker still advertised")
		}
		rechecked := false
		cold := func() bool { rechecked = true; return false }
		time.Sleep(coderTimeout - time.Nanosecond)
		if e.acquireIf(cold) != nil || rechecked {
			t.Fatal("new work admitted while paused")
		}
		time.Sleep(time.Nanosecond)
		if e.paused() || e.width() != 2 || e.acquireIf(cold) != nil || !rechecked {
			t.Fatal("resumption bypassed cold policy")
		}
	})
}

func TestCoderPlannedExitKeepsProviderAvailable(t *testing.T) {
	e, r := syntheticCoder(t, nil)
	r.onFailure = e.pauseProvider
	e.slots = 4
	e.evict()
	r.workerExited()
	if e.paused() || e.width() != 4 {
		t.Fatal("planned eviction penalized the provider")
	}
}
