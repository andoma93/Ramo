package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"testing"
	"time"
)

// Isolate the HTTP protocol from real devices, local models and permissions.
type openCodeFixture func(context.Context, string, string, *openCodeJob) (func(), int, string)

func (f openCodeFixture) models() ([]string, bool) { return []string{largeModels[3].id}, true }
func (f openCodeFixture) start(ctx context.Context, m, p string, j *openCodeJob) (func(), int, string) {
	return f(ctx, m, p, j)
}

const openCodeChat = "/v1/chat/completions"
const openCodeBody = `{"model":"test","messages":[{"role":"user","content":"Hi"}]}`

func localChat(body string) *http.Request {
	r := httptest.NewRequest(http.MethodPost, openCodeChat, strings.NewReader(body))
	r.RemoteAddr = "127.0.0.1:23001"
	r.Host = openCodeAddr
	r.Header.Set("Content-Type", "application/json")
	return r
}

func TestOpenCodeBoundary(t *testing.T) {
	h := openCodeHandler{openCodeAddr, openCodeFixture(func(context.Context, string, string, *openCodeJob) (func(), int, string) {
		t.Fatal("unexpected generation")
		return nil, 0, ""
	})}
	for _, row := range []struct {
		change func(*http.Request)
		status int
	}{
		{func(r *http.Request) { r.Host = "localhost:19427" }, 403},
		{func(r *http.Request) { r.RemoteAddr = "192.0.2.1:1234" }, 403},
		{func(r *http.Request) { r.URL.Scheme = "http" }, 403},
		{func(r *http.Request) { r.URL.RawQuery = "prompt=x" }, 403},
		{func(r *http.Request) { r.Header.Set("Origin", "null") }, 403},
		{func(r *http.Request) { r.Header.Set("Referer", "https://example.invalid/") }, 403},
		{func(r *http.Request) { r.Header.Set("Sec-Fetch-Mode", "cors") }, 403},
		{func(r *http.Request) { r.Header.Set("Content-Type", "text/plain") }, 415},
		{func(r *http.Request) { r.Header.Set("Content-Encoding", "gzip") }, 415},
		{func(r *http.Request) { r.Method = http.MethodGet }, 405},
		{func(r *http.Request) { r.Method = http.MethodOptions }, 405},
		{func(r *http.Request) { r.URL.Path = "/v1/anything" }, 404},
		{func(r *http.Request) { r.URL.Path = "/v1/models" }, 405},
		{func(r *http.Request) { r.URL.Path = "/v1/models"; r.Method = http.MethodGet }, 200},
	} {
		r := localChat(openCodeBody)
		row.change(r)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != row.status || w.Header().Get("Access-Control-Allow-Origin") != "" || w.Header().Get("Cache-Control") != "no-store" || !json.Valid(w.Body.Bytes()) {
			t.Fatalf("unexpected HTTP response %d for %d", w.Code, row.status)
		}
		if w.Code == 200 && !strings.Contains(w.Body.String(), largeModels[3].id) {
			t.Fatal("model missing")
		}
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, localChat(strings.Repeat("x", 65537)))
	if w.Code != 413 {
		t.Fatal("unbounded body")
	}
}

func TestOpenCodeTranscript(t *testing.T) {
	for _, bad := range []string{
		"{}", openCodeBody + openCodeBody,
		strings.Replace(openCodeBody, "Hi", " ", 1),
		strings.Replace(openCodeBody, "Hi", strings.Repeat("t", 8192), 1),
		strings.Replace(openCodeBody, "user", "tool", 1),
		strings.Replace(openCodeBody, "user", "assistant", 1),
		strings.Replace(openCodeBody, `"Hi"`, `[{"type":"image_url"}]`, 1),
		strings.Replace(openCodeBody, `"Hi"`, `"Hi","tool_calls":[{}]`, 1),
	} {
		if _, _, err := parseOpenCode([]byte(bad)); err == nil {
			t.Fatal("invalid transcript accepted")
		}
	}
	for _, option := range []string{
		`"n":2`, `"tools":[{}]`, `"tool_choice":{"type":"function"}`, `"response_format":{"type":"json_object"}`,
		`"functions":[{}]`, `"max_tokens":0`, `"max_completion_tokens":-1`, `"max_tokens":1,"max_completion_tokens":2`, `"temperature":1`, `"stop":"!"`,
	} {
		if _, _, err := parseOpenCode([]byte("{" + option + "," + openCodeBody[1:])); err == nil {
			t.Errorf("accepted %s", option)
		}
	}
	req, prompt, err := parseOpenCode([]byte(`{"model":"test","max_completion_tokens":1024,"messages":[{"role":"developer","content":"Be brief."},{"role":"user","content":"First"},{"role":"assistant","content":"OK"},{"role":"user","content":[{"type":"text","text":"Part 1"},{"type":"text","text":"Part 2"}]}]}`))
	var turns []openCodeTurn
	if err != nil || req.limit() != maxAnswer || json.Unmarshal([]byte(prompt), &turns) != nil ||
		!slices.Equal(turns, []openCodeTurn{{"system", "Be brief."}, {"user", "First"}, {"assistant", "OK"}, {"user", "Part 1\nPart 2"}}) {
		t.Fatalf("transcript mismatch %v", err)
	}
	tok := largeTokenizer{code: 3, special: []string{"<|im_end|>"}}
	if _, err := tok.encodeGeneration(strings.Replace(prompt, "OK", "<|im_end|>", 1), &openCodeJob{}); err == nil {
		t.Fatal("reserved control token accepted")
	}
	if _, err := tok.encodeGeneration("ordinary question", nil); err != nil {
		t.Fatal(err)
	}
}

func TestOpenCodeSyntheticTitle(t *testing.T) {
	const request = `{"model":"test","messages":[{"role":"system","content":"You are a title generator. You output ONLY a thread title. Nothing else.\n\n<task>\nGenerate a brief title."},{"role":"user","content":"Generate a title for this conversation:\n"},{"role":"user","content":"Hi"}]}`
	h := openCodeHandler{openCodeAddr, openCodeFixture(func(context.Context, string, string, *openCodeJob) (func(), int, string) { return nil, 409, "busy" })}
	for _, row := range []struct {
		body   string
		header bool
		want   int
	}{
		{request, true, 400}, {request, false, 409}, {strings.Replace(request, "Generate a title", "Explain", 1), true, 409}, {openCodeBody, true, 409},
	} {
		r := localChat(row.body)
		if row.header {
			r.Header.Set("X-OpenCode-Session-Id", "fixture")
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != row.want || strings.Contains(w.Body.String(), "Hi") {
			t.Fatalf("incorrect title handling %d", w.Code)
		}
	}
}

func TestOpenCodeReply(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, status := range []string{"Complete", "Reached the 2-token reply limit.", "Stopped", "revoked"} {
			limit := 4
			if strings.HasPrefix(status, "Reached") {
				limit = 2
			}
			stopped := false
			h := openCodeHandler{openCodeAddr, openCodeFixture(func(ctx context.Context, m, p string, j *openCodeJob) (func(), int, string) {
				if m != "test" || j.limit != limit || !strings.Contains(p, "Hi") {
					t.Fatal("incorrect request")
				}
				j.promptTokens = 14
				j.allowed = func() bool { return status != "revoked" }
				j.publish(&clusterGeneration{Running: true, Tokens: 1, Text: "Caf�"})
				j.publish(&clusterGeneration{Status: status, Tokens: 2, Text: "Café"})
				return func() { stopped = true }, 0, ""
			})}
			body := fmt.Sprintf(`{"stream":%t,"max_tokens":%d,"stream_options":{"include_usage":true},`, stream, limit) + openCodeBody[1:]
			w := httptest.NewRecorder()
			h.ServeHTTP(w, localChat(body))
			out := w.Body.String()
			if !stopped || strings.Contains(out, "�") || strings.Contains(out, "Hi") {
				t.Fatal("leak or missing stop")
			}
			if status == "Stopped" || status == "revoked" {
				if strings.Contains(out, "Café") || status == "Stopped" && !strings.Contains(out, `"error"`) {
					t.Fatal("failed job returned output")
				}
				continue
			}
			finish := "stop"
			if limit == 2 {
				finish = "length"
			}
			if w.Code != 200 || strings.Count(out, "Café") != 1 || !strings.Contains(out, `"finish_reason":"`+finish+`"`) || !strings.Contains(out, `"total_tokens":16`) {
				t.Fatal(out)
			}
			if stream {
				if !strings.HasSuffix(out, "data: [DONE]\n\n") || !w.Flushed || w.Header().Get("Content-Type") != "text/event-stream" {
					t.Fatal("incomplete stream")
				}
			} else if !json.Valid(w.Body.Bytes()) || !strings.Contains(out, `"message"`) {
				t.Fatal("invalid completion")
			}
		}
	}
}

func TestOpenCodeDisconnect(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	stopped := make(chan struct{})
	running := make(chan struct{})
	h := openCodeHandler{openCodeAddr, openCodeFixture(func(context.Context, string, string, *openCodeJob) (func(), int, string) {
		close(running)
		return func() { close(stopped) }, 0, ""
	})}
	go h.ServeHTTP(httptest.NewRecorder(), localChat(openCodeBody).WithContext(ctx))
	<-running
	cancel()
	select {
	case <-stopped:
	case <-time.After(2 * time.Second):
		t.Fatal("generation continued after disconnect")
	}
}

func TestOpenCodeSinglePeer(t *testing.T) {
	a := agent{browse: true, enabled: map[string]bool{"net": true}, candidates: map[string]*candidate{}}
	add := func(id, os, version string, ttl time.Duration) {
		a.candidates[id] = &candidate{peerView: peerView{Id: id, OS: os, AppVersion: version, Compatible: true}, routes: map[route]time.Time{{link: "net"}: time.Now().Add(ttl)}}
	}
	add("old", "macOS", "0.33.0", time.Minute)
	add("oldLinux", "Linux", "0.36.0", time.Minute)
	add("nonMac", "Linux", "0.37.0", time.Minute)
	add("expired", "macOS", "0.34.0", -time.Minute)
	if a.openCodePeerLocked(largeModels[3].id) != "" {
		t.Fatal("incorrect destination")
	}
	if a.openCodePeerLocked(largeModels[4].id) != "nonMac" {
		t.Fatal("DeepSeek should accept the only compatible Linux candidate")
	}
	add("first", "macOS", "0.34.0", time.Minute)
	if a.openCodePeerLocked(largeModels[4].id) != "" {
		t.Fatal("ambiguous DeepSeek candidate")
	}
	if a.openCodePeerLocked(largeModels[3].id) != "first" {
		t.Fatal("valid destination missing")
	}
	add("second", "macOS", appVersion, time.Minute)
	if a.openCodePeerLocked(largeModels[3].id) != "" {
		t.Fatal("chose an ambiguous destination")
	}
}

func TestOpenCodeStopOwnership(t *testing.T) {
	for _, own := range []bool{false, true} {
		l, err := net.Listen("tcp4", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithCancel(t.Context())
		g := &clusterGeneration{Running: true}
		if own {
			g.openCodeJob = &openCodeJob{}
		}
		a := &agent{generation: g, stopGeneration: cancel}
		a.openCode = &openCodeBridge{owner: a, listener: l, server: &http.Server{}}
		a.mu.Lock()
		a.stopOpenCodeLocked()
		a.stopOpenCodeLocked()
		a.mu.Unlock()
		if (ctx.Err() != nil) != own || a.openCode != nil {
			t.Fatal("wrong job cancelled")
		}
		cancel()
	}
}

func TestOpenCodeModelAccess(t *testing.T) {
	if !expertSupported {
		t.Skip("requires the bundled Apple silicon helper path")
	}
	a, _ := catalogDesktop(t, policyOwner(t))
	a.expert = expertFixturePath(t, "normal")
	a.browse, a.enabled["fixture"] = true, true
	a.catalog.change(catalogToggle(a.me, qwenModel, true))
	a.catalog.change(catalogToggle(a.me, largeModels[4].id, true))
	b := &openCodeBridge{owner: a}
	a.openCode = b
	if _, active := b.models(); active {
		t.Fatal("access enabled without consent")
	}
	on := true
	a.setOpenCodeLocked(command{OpenCodeEnabled: &on, Fingerprint: a.me.fingerprint})
	if ids, active := b.models(); !active || !slices.Equal(ids, []string{largeModels[4].id, agentPrefix + largeModels[4].id, workerPrefix + largeModels[4].id}) {
		t.Fatalf("wrong models %v", ids)
	}
	if _, code, _ := b.start(t.Context(), qwenModel, "x", &openCodeJob{}); code != 404 {
		t.Fatal("accepted an unsupported enabled model")
	}
	if _, code, _ := b.start(t.Context(), largeModels[3].id, "x", &openCodeJob{}); code != 404 {
		t.Fatal("accepted a disabled model")
	}
	if _, code, _ := b.start(t.Context(), largeModels[4].id, "x", &openCodeJob{}); code != 503 {
		t.Fatal("started without a peer")
	}
	a.stopGeneration = func() {}
	if _, code, _ := b.start(t.Context(), largeModels[4].id, "x", &openCodeJob{}); code != 409 {
		t.Fatal("overlapped active session")
	}
	if err := os.Remove(a.me.path + ".opencode"); err != nil {
		t.Fatal(err)
	}
	if _, active := b.models(); active {
		t.Fatal("served after permission loss")
	}
	a.openCode = nil
}

// Multi-turn reference ids from the pinned Hugging Face tokenizer files.
func TestOpenCodeReference(t *testing.T) {
	for _, row := range []struct {
		env      string
		code     byte
		expected []uint32
	}{
		{"RAMO_TEST_QWEN_TOKENIZER", 3, []uint32{151644, 8948, 198, 3430, 9814, 13, 151645, 198, 151644, 872, 198, 34, 2577, 963, 30, 151645, 198, 151644, 77091, 198, 46, 1963, 0, 151645, 198, 151644, 872, 198, 102356, 46553, 220, 151667, 1273, 151645, 198, 151644, 77091, 198}},
		{"RAMO_TEST_DEEPSEEK_TOKENIZER", 4, []uint32{100000, 4677, 8749, 13, 185, 185, 5726, 25, 47647, 587, 30, 185, 185, 77398, 25, 508, 3970, 0, 100001, 5726, 25, 207, 610, 109, 4865, 459, 17249, 29, 1727, 185, 185, 77398, 25}},
	} {
		t.Run(row.env, func(t *testing.T) {
			if os.Getenv(row.env) == "" {
				t.Skip("set " + row.env + " to test the pinned tokenizer")
			}
			f, err := os.Open(os.Getenv(row.env))
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			tok, err := newLargeTokenizer(row.code, f)
			if err != nil {
				t.Fatal(err)
			}
			transcript := `[{"r":"system","t":"Be brief."},{"r":"user","t":"Café?"},{"r":"assistant","t":"Oui!"},{"r":"user","t":"東京 <think> test"}]`
			j := &openCodeJob{}
			ids, err := tok.encodeGeneration(transcript, j)
			if err != nil || !slices.Equal(ids, row.expected) || j.promptTokens != len(row.expected) {
				t.Fatalf("incorrect transcript ids %v %v", ids, err)
			}
		})
	}
}
