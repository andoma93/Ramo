package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"
)

const (
	coderMaxPrompt   = 1536
	coderMaxReply    = 512
	coderModelSHA256 = "509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c"
	coderModelBytes  = 4683073536
)

var (
	errCoderInput   = errors.New("unsupported Qwen Coder input")
	errCoderRuntime = errors.New("Qwen Coder is unavailable")
	errCoderReply   = errors.New("invalid Qwen Coder result")
	errCoderDigest  = errors.New("Qwen Coder checkpoint verification failed")
	errCoderGPU     = errors.New("Qwen Coder requires full GPU offload")
)

// The process belongs to one desktop agent. No path, option or endpoint
// comes from the network. A warm process has no active conversation.
type coderEngine struct {
	server, model string
	slots         int
	mu            sync.Mutex
	closed        bool
	current       *coderRuntime
	retryAfter    atomic.Pointer[time.Time]
}

type coderRuntime struct {
	ctx         context.Context
	stop        context.CancelFunc
	ready, done chan struct{}
	startErr    error // published by closing ready
	modelID     string
	key         string
	client      *http.Client
	// Guarded by the engine lock. A canceled caller never stops a sibling.
	users     int
	idle      *time.Timer
	onFailure func()
}

func newCoderEngine(server, model string, slots int) *coderEngine {
	return &coderEngine{server: server, model: model, slots: slots}
}

// An unexpected Linux worker exit can mean the device lost its VRAM.
// Pause for one full request window before considering a new cold launch.
// The process waiter must never take e.mu. Eviction joins it under that lock.
func (e *coderEngine) pauseProvider() {
	until := time.Now().Add(coderTimeout)
	e.retryAfter.Store(&until)
}

func (e *coderEngine) paused() bool {
	until := e.retryAfter.Load()
	return until != nil && time.Now().Before(*until)
}

// Keep a recovered provider at the minimum supported width until the
// operator restarts the agent. This affects both the status hint and the
// actual allocation, even for requests sent against a cached wider hint.
func (e *coderEngine) width() int {
	if e.retryAfter.Load() != nil {
		return 2
	}
	return e.slots
}

func (r *coderRuntime) workerExited() {
	if r.ctx.Err() == nil && r.onFailure != nil {
		r.onFailure()
	}
	r.stop()
}

func (e *coderEngine) evictLocked() {
	if r := e.current; r != nil {
		if r.idle != nil {
			r.idle.Stop()
		}
		r.stop()
		// Do not admit a replacement before the GPU allocation is gone.
		<-r.done
		e.current = nil
	}
}

func (e *coderEngine) evict() {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.evictLocked()
}

func (e *coderEngine) close() {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.closed = true
	e.evictLocked()
}

func (e *coderEngine) acquireIf(cold func() bool) *coderRuntime {
	e.mu.Lock()
	defer e.mu.Unlock()
	extended := e.slots == 6 && runtime.GOOS == "linux" && coderModel == coder35Model &&
		filepath.Base(e.model) == coder35FileName
	if e.closed || e.paused() || (e.slots != 2 && e.slots != 4 && !extended) {
		return nil
	}
	r := e.current
	if r == nil || r.ctx.Err() != nil {
		e.evictLocked()
		if e.paused() || (cold != nil && !cold()) {
			return nil
		}
		ctx, stop := context.WithCancel(context.Background())
		r = &coderRuntime{ctx: ctx, stop: stop, ready: make(chan struct{}), done: make(chan struct{})}
		if runtime.GOOS == "linux" {
			r.onFailure = e.pauseProvider
		}
		e.current = r
		go r.serve(e.server, e.model, e.width())
	}
	if r.users >= e.width() {
		return nil
	}
	if r.idle != nil {
		r.idle.Stop()
		r.idle = nil
	}
	r.users++
	return r
}

func (e *coderEngine) release(r *coderRuntime) {
	e.mu.Lock()
	defer e.mu.Unlock()
	r.users--
	if e.current != r || r.users != 0 {
		return
	}
	select {
	case <-r.ready:
		if r.startErr != nil || r.ctx.Err() != nil {
			e.evictLocked()
			return
		}
	default:
		// All requests disappeared during verification or startup.
		e.evictLocked()
		return
	}
	var timer *time.Timer
	timer = time.AfterFunc(3*time.Minute, func() {
		e.mu.Lock()
		defer e.mu.Unlock()
		if e.current == r && r.idle == timer && r.users == 0 {
			e.evictLocked()
		}
	})
	r.idle = timer
}

func (e *coderEngine) complete(ctx context.Context, turns []openCodeTurn, limit int) (coderAnswer, error) {
	return e.completeIf(ctx, turns, limit, nil)
}
func (e *coderEngine) completeIf(ctx context.Context, turns []openCodeTurn, limit int, cold func() bool) (coderAnswer, error) {
	messages, err := coderMessages(turns, limit)
	if err != nil {
		return coderAnswer{}, err
	}
	if ctx.Err() != nil {
		return coderAnswer{}, ctx.Err()
	}
	r := e.acquireIf(cold)
	if r == nil {
		return coderAnswer{}, errCoderRuntime
	}
	defer e.release(r)
	select {
	case <-ctx.Done():
		return coderAnswer{}, ctx.Err()
	case <-r.ready:
		if r.startErr != nil {
			return coderAnswer{}, r.startErr
		}
	}
	request, cancel := context.WithTimeout(ctx, 3*time.Minute)
	defer cancel()
	defer context.AfterFunc(r.ctx, cancel)()
	return r.chat(request, messages, limit)
}

type coderMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

func coderMessages(turns []openCodeTurn, limit int) ([]coderMessage, error) {
	if limit < 1 || limit > coderMaxReply || len(turns) < 1 || len(turns) > 64 || turns[len(turns)-1].Role != "user" {
		return nil, errCoderInput
	}
	out := make([]coderMessage, 0, len(turns))
	size, user := 0, false
	for _, t := range turns {
		size += len(t.Text)
		if size > 8192 || !utf8.ValidString(t.Text) || strings.TrimSpace(t.Text) == "" ||
			t.Role != "user" && t.Role != "system" && (t.Role != "assistant" || !user) ||
			strings.Contains(t.Text, "<|im_start|>") || strings.Contains(t.Text, "<|im_end|>") || strings.Contains(t.Text, "<|endoftext|>") {
			return nil, errCoderInput
		}
		user = user || t.Role == "user"
		out = append(out, coderMessage{t.Role, t.Text})
	}
	return out, nil
}

func coderFile(path string, executable bool) bool {
	if !filepath.IsAbs(path) || filepath.Clean(path) != path {
		return false
	}
	info, err := os.Lstat(path)
	return err == nil && info.Mode().IsRegular() && info.Mode().Perm()&0022 == 0 &&
		(!executable || info.Mode().Perm()&0100 != 0)
}

func verifyCoderModel(ctx context.Context, path string) bool {
	weights := coderWeightsFor(path)
	return verifyCoderDigest(ctx, path, weights.size, weights.digests)
}

// Only the startup trace is retained, in memory, to verify real GPU
// placement. Drop it before the first user request. Never pipe output to
// the desktop protocol or its logs, even if server startup fails.
type coderTrace struct {
	mu      sync.Mutex
	modelID string
	data    []byte
	discard bool
}

func (l *coderTrace) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if !l.discard {
		l.data = append(l.data, p[:min(len(p), 1<<20-len(l.data))]...)
	}
	return len(p), nil
}

var (
	coderBuild    = regexp.MustCompile(`\bbuild 13837,|version:\s*b?13837(\s|$)`)
	coderLayers   = regexp.MustCompile(`offloaded 29/29 layers to GPU\b`)
	coderBuffer   = regexp.MustCompile(`\b(Metal|MTL|Vulkan)\d*(?:_Mapped)?\s+model buffer size`)
	coderSoftware = regexp.MustCompile(`(?i)llvmpipe|lavapipe|swiftshader`)
)

func (l *coderTrace) gpu(osName string) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	trace := l.data
	l.data, l.discard = nil, true
	device := coderBuffer.FindSubmatch(trace)
	layers := coderLayers
	if l.modelID == coder35Model {
		layers = coder35Layers
	}
	return layers.Match(trace) && !coderSoftware.Match(trace) && len(device) == 2 &&
		(osName == "darwin" && (string(device[1]) == "Metal" || string(device[1]) == "MTL") ||
			osName == "linux" && string(device[1]) == "Vulkan")
}

func (r *coderRuntime) serve(server, model string, slots int) {
	defer close(r.done)
	defer r.stop()
	startup, cancel := context.WithTimeout(r.ctx, 3*time.Minute)
	defer cancel()
	var exit <-chan struct{}
	var dir string
	dir, exit, r.startErr = r.start(startup, server, model, slots)
	cancel()
	close(r.ready)
	if r.startErr != nil {
		r.stop()
	}
	if exit != nil {
		<-exit
	}
	r.stop()
	if r.client != nil {
		r.client.CloseIdleConnections()
	}
	if dir != "" {
		os.RemoveAll(dir)
	}
}

// Keep only Mesa's compiled shaders between Linux worker processes. The
// model directory can be read-only. HOME, the socket, credentials and any
// runtime files stay in a separate disposable directory for each process.
func coderWorkerEnv(platform, home, run string) []string {
	env := []string{"HOME=" + run, "TMPDIR=" + run}
	if platform == "linux" && os.Geteuid() > 0 {
		if cache := coderShaderCache(home); cache != "" {
			return append(env, "MESA_SHADER_CACHE_DIR="+cache,
				"MESA_SHADER_CACHE_MAX_SIZE=128M", "MESA_DISK_CACHE_MULTI_FILE=true")
		}
	}
	return append(env, "MESA_SHADER_CACHE_DISABLE=true")
}

func coderShaderCache(home string) string {
	if !filepath.IsAbs(home) || filepath.Clean(home) != home || filepath.Dir(home) == home {
		return ""
	}
	if resolved, err := filepath.EvalSymlinks(home); err != nil || resolved != home {
		return ""
	}
	// Never change an existing directory's permissions, follow a symlink
	// or accept a cache another account can replace or read.
	cache := filepath.Join(home, ".ramo-cache")
	shaders := filepath.Join(cache, "ramo-coder")
	for _, path := range []string{home, cache, shaders} {
		if path != home {
			if err := os.Mkdir(path, 0700); err != nil && !errors.Is(err, os.ErrExist) {
				return ""
			}
		}
		info, err := os.Lstat(path)
		if err != nil || !info.IsDir() || info.Mode().Perm()&0022 != 0 ||
			path == shaders && info.Mode().Perm() != 0700 {
			return ""
		}
	}
	// Check write access as the ordinary worker user. A read-only home
	// should still be able to run the verified model without a disk cache.
	probe, err := os.CreateTemp(shaders, ".probe-")
	if err != nil {
		return ""
	}
	closeErr := probe.Close()
	if os.Remove(probe.Name()) != nil || closeErr != nil {
		return ""
	}
	return shaders
}

func (r *coderRuntime) start(ctx context.Context, server, model string, slots int) (string, <-chan struct{}, error) {
	if runtime.GOOS != "darwin" && runtime.GOOS != "linux" || !coderFile(server, true) {
		return "", nil, errCoderRuntime
	}
	if !verifyCoderModel(ctx, model) {
		return "", nil, errCoderDigest
	}
	r.modelID = coderWeightsFor(model).id
	// Short private path fits sockaddr_un on both platforms. This build
	// accepts a .sock host, so there is no TCP port to discover or claim.
	dir, err := os.MkdirTemp("/tmp", "ramo-coder-")
	if err != nil {
		return "", nil, errCoderRuntime
	}
	home, _ := os.UserHomeDir()
	env := coderWorkerEnv(runtime.GOOS, home, dir)
	version := exec.CommandContext(ctx, server, "--version")
	version.Dir, version.Env = dir, env
	output, err := version.CombinedOutput()
	if err != nil || !coderBuild.Match(output) {
		return dir, nil, errCoderRuntime
	}
	socket, auth := filepath.Join(dir, "worker.sock"), filepath.Join(dir, "auth")
	r.key = randomID() + randomID()
	if os.WriteFile(auth, []byte(r.key+"\n"), 0600) != nil {
		return dir, nil, errCoderRuntime
	}
	r.client = coderClient(socket)
	cmd := exec.CommandContext(r.ctx, server,
		"--model", model, "--alias", r.modelID, "--host", socket, "--api-key-file", auth,
		"--offline", "--no-webui", "--no-agent", "--no-slots", "--parallel", strconv.Itoa(slots),
		"--ctx-size", strconv.Itoa((coderMaxPrompt+coderMaxReply)*slots), "--no-context-shift",
		"--n-gpu-layers", "99", "--fit", "off", "--temp", "0", "--seed", "42",
		"--no-cache-prompt", "--cache-ram", "0", "--sleep-idle-seconds", "240",
		"--verbosity", "4", "--log-colors", "off")
	if r.modelID == coder35Model {
		cmd.Args = append(cmd.Args, coder35Args()...)
	} else {
		cmd.Args = append(cmd.Args, coderSpeculativeArgs(runtime.GOOS, runtime.GOARCH, model)...)
	}
	if runtime.GOOS == "linux" {
		// The authenticated readiness probe below already executes real
		// Vulkan inference. Avoid a second synthetic pass at process launch.
		cmd.Args = append(cmd.Args, "--no-warmup")
	}
	if runtime.GOOS == "darwin" && r.modelID == coder35Model && !r.watchCoder35() {
		return dir, nil, errCoderRuntime
	}
	trace := &coderTrace{modelID: r.modelID}
	cmd.Dir, cmd.Env, cmd.Stdout, cmd.Stderr = dir, env, trace, trace
	if cmd.Start() != nil {
		return dir, nil, errCoderRuntime
	}
	exit := make(chan struct{})
	go func() { cmd.Wait(); r.workerExited(); close(exit) }()
	for ctx.Err() == nil {
		probe, stop := context.WithTimeout(ctx, 2*time.Second)
		var health struct{ Status string }
		err := r.request(probe, "/health", nil, &health)
		stop()
		if err == nil && health.Status == "ok" {
			if os.Remove(auth) != nil {
				return dir, exit, errCoderRuntime
			}
			if !trace.gpu(runtime.GOOS) {
				return dir, exit, errCoderGPU
			}
			_, err := r.chat(ctx, []coderMessage{{"user", "Reply with the single word Ready."}}, 16)
			return dir, exit, err
		}
		select {
		case <-ctx.Done():
		case <-time.After(100 * time.Millisecond):
		}
	}
	return dir, exit, errCoderRuntime
}

func coderClient(socket string) *http.Client {
	return &http.Client{
		Transport: &http.Transport{
			DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
				return (&net.Dialer{}).DialContext(ctx, "unix", socket)
			},
			DisableCompression: true, MaxResponseHeaderBytes: 16 << 10,
			MaxIdleConnsPerHost: 4, IdleConnTimeout: 30 * time.Second,
		},
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
}

func (r *coderRuntime) request(ctx context.Context, endpoint string, input, output any) error {
	method := http.MethodGet
	var body []byte
	if input != nil {
		method = http.MethodPost
		b, err := json.Marshal(input)
		if err != nil {
			return errCoderInput
		}
		body = b
	}
	req, err := http.NewRequestWithContext(ctx, method, "http://localhost"+endpoint, bytes.NewReader(body))
	if err != nil {
		return errCoderRuntime
	}
	if input != nil {
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer "+r.key)
	}
	resp, err := r.client.Do(req)
	if err != nil {
		return errCoderRuntime
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return errCoderRuntime
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 65537))
	if err != nil || len(raw) > 65536 || !utf8.Valid(raw) || json.Unmarshal(raw, output) != nil {
		return errCoderReply
	}
	return nil
}

func (r *coderRuntime) chat(ctx context.Context, messages []coderMessage, limit int) (coderAnswer, error) {
	// Count the complete model-specific chat template, including role markers,
	// before starting inference. Never let a long history shorten the reply.
	var template struct{ Prompt string }
	payload := map[string]any{"messages": messages}
	if r.modelID == coder35Model {
		payload["chat_template_kwargs"] = map[string]bool{"enable_thinking": false}
	}
	if err := r.request(ctx, "/apply-template", payload, &template); err != nil {
		return coderAnswer{}, err
	}
	if template.Prompt == "" {
		return coderAnswer{}, errCoderReply
	}
	var ids struct{ Tokens []int }
	if err := r.request(ctx, "/tokenize", map[string]any{"content": template.Prompt, "parse_special": true, "add_special": true}, &ids); err != nil {
		return coderAnswer{}, err
	}
	if len(ids.Tokens) < 1 || len(ids.Tokens) > coderMaxPrompt {
		return coderAnswer{}, errCoderInput
	}
	payload["model"], payload["max_tokens"] = r.modelID, limit
	payload["temperature"], payload["seed"] = 0, 42
	payload["stream"], payload["cache_prompt"] = false, false
	var reply struct {
		Model   string
		Error   any
		Choices []struct {
			Message struct {
				Role, Content string
				Tools         []json.RawMessage `json:"tool_calls"`
				Function      any               `json:"function_call"`
				Thinking      string            `json:"reasoning_content"`
				Reasoning     string            `json:"reasoning"`
			}
			Finish string `json:"finish_reason"`
		}
		Usage struct {
			Prompt     int `json:"prompt_tokens"`
			Completion int `json:"completion_tokens"`
		}
	}
	if err := r.request(ctx, "/v1/chat/completions", payload, &reply); err != nil {
		return coderAnswer{}, err
	}
	if reply.Model != r.modelID || reply.Error != nil || len(reply.Choices) != 1 {
		return coderAnswer{}, errCoderReply
	}
	c := reply.Choices[0]
	m := c.Message
	if r.modelID == coder35Model && (m.Thinking != "" || m.Reasoning != "" || strings.HasPrefix(strings.TrimSpace(m.Content), "<think>")) {
		return coderAnswer{}, errCoderReply
	}
	answer := coderAnswer{Text: m.Content, PromptTokens: reply.Usage.Prompt,
		CompletionTokens: reply.Usage.Completion, Finish: c.Finish}
	if m.Role != "assistant" || len(m.Tools) != 0 || m.Function != nil || !validCoderReply(answer, limit) {
		return coderAnswer{}, errCoderReply
	}
	return answer, nil
}
