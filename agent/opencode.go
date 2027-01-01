package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"mime"
	"net"
	"net/http"
	"slices"
	"strings"
	"sync/atomic"
	"time"
)

const openCodeAddr = "127.0.0.1:19427"

type openCodeView struct {
	Coder      *bool  `json:"coder,omitempty"`
	CoderPeers int    `json:"coderPeers,omitempty"`
	CoderModel string `json:"coderModel,omitempty"`
	Enabled    bool   `json:"enabled"`
	Active     bool   `json:"active"`
	Status     string `json:"status"`
}

type openCodeBridge struct {
	owner    *agent
	listener net.Listener
	server   *http.Server
	waves    map[workerScope]*workerWave // guarded by owner.mu
}

func (a *agent) openCodeViewLocked() *openCodeView {
	if a.caller != "desktop" || a.me.path == "" {
		return nil
	}
	v := &openCodeView{Enabled: a.openCodeEnabled, Active: a.openCode != nil}
	if a.coder != nil && !a.coder.provider {
		enabled := a.coder.permitted("")
		v.Coder = &enabled
		v.CoderModel = coderModel
		if enabled && v.Active {
			v.CoderPeers = len(a.coderTargetsLocked(time.Now()))
		}
	}
	switch {
	case !v.Enabled:
		v.Status = "Off"
	case v.Active && a.team.busy():
		peers := 0
		for _, released := range a.team.reserved {
			if released.IsZero() {
				peers++
			}
		}
		v.Status = fmt.Sprintf("Agents on this Mac · %d   Remote computers · %d", a.team.local, peers)
	case v.Active:
		v.Status = "Listening on this Mac"
		for _, idle := range a.idle {
			if idle.key.pin == "" && time.Now().Before(idle.expires) {
				select {
				case <-idle.ready:
					v.Status = "Listening on this Mac · Model warm"
				default:
				}
			}
		}
	case !a.browse || len(a.enabled) == 0:
		v.Status = "Select a local network in Settings."
	case a.remoteRestartReadyLocked():
		v.Status = "Waiting for Ramo to restart."
	case !a.settingsReadyLocked():
		v.Status = "Review your saved access settings."
	default:
		v.Status = "Port 19427 is unavailable. Close the other local service."
	}
	return v
}

func (a *agent) openCodeReadyLocked() bool {
	return a.openCodeEnabled && a.browse && len(a.enabled) > 0 && !a.remoteRestartReadyLocked() &&
		a.settingsReadyLocked() && a.openCodeAllowed()
}

func (a *agent) syncOpenCodeLocked() {
	if a.openCodeEnabled && !a.openCodeAllowed() {
		a.openCodeEnabled = false
	}
	if !a.openCodeReadyLocked() {
		a.stopOpenCodeLocked()
		return
	}
	if a.openCode != nil {
		return
	}
	l, err := net.Listen("tcp4", openCodeAddr)
	if err != nil {
		return
	}
	b := &openCodeBridge{owner: a, listener: l}
	b.server = &http.Server{
		Handler:           openCodeHandler{openCodeAddr, b},
		ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 15 * time.Second, IdleTimeout: 30 * time.Second,
		MaxHeaderBytes: 16 << 10, ErrorLog: log.New(io.Discard, "", 0),
	}
	a.openCode = b
	go func() {
		b.server.Serve(l)
		a.mu.Lock()
		defer a.mu.Unlock()
		if a.openCode == b {
			a.stopOpenCodeLocked()
			a.changed()
		}
	}()
}

func (a *agent) stopOpenCodeLocked() {
	b := a.openCode
	if b == nil {
		return
	}
	a.openCode = nil
	a.evictCoderLocked()
	a.purgeIdleLocked()
	if a.team != nil {
		a.team.cancelLocked()
	}
	if g := a.generation; g != nil && g.openCodeJob != nil && g.Running {
		a.cancelGenerationLocked()
	}
	b.listener.Close()
	// Tear down live requests outside the agent lock. Their disconnect
	// handlers also acquire it and must never cancel a replacement job.
	go b.server.Close()
}

type openCodeBackend interface {
	models() ([]string, bool)
	start(context.Context, string, string, *openCodeJob) (func(), int, string)
}

func (b *openCodeBridge) models() ([]string, bool) {
	a := b.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.openCode != b || !a.openCodeReadyLocked() {
		return nil, false
	}
	var ids []string
	if a.coder.permitted("") {
		ids = append(ids, coderModel)
	}
	var reserved map[string]time.Time
	if a.team != nil {
		reserved = a.team.reserved
	}
	for _, m := range largeModels {
		if a.catalog.allowed(m.id) {
			ids = append(ids, m.id, agentPrefix+m.id, workerPrefix+m.id)
			if m.code == vulkanModelCode && (a.q4 != nil || slices.ContainsFunc(a.targetsLocked(m.code, reserved), func(r clusterRoute) bool { return r.longQ4 && r.Ready&(1<<m.code) != 0 })) {
				ids = append(ids, workerPrefix+q4DeepSeek)
			}
			if m.code == vulkanModelCode && slices.ContainsFunc(a.targetsLocked(m.code, reserved), func(r clusterRoute) bool { return r.q4 && r.Ready&(1<<m.code) != 0 }) {
				ids = append(ids, workerPrefix+mixedDeepSeek)
			}
		}
	}
	slices.Sort(ids)
	return ids, true
}

// Discovery can suggest a single destination, never prove trust. The
// generation path authenticates the peer against the owner's trusted pins
// and verifies reciprocal approval before any prompt processing.
func (a *agent) openCodePeerLocked(model string) string {
	if a.cluster != nil {
		for code, m := range largeModels {
			if m.id == model {
				if nodes := a.clusterTargetsLocked(code); len(nodes) > 0 {
					return nodes[0].peer
				}
			}
		}
		return ""
	}
	peer := ""
	for id, c := range a.candidates {
		if c == nil || !c.Compatible || len(a.routesLocked(command{Peer: id})) == 0 {
			continue
		}
		minMinor := 34
		if c.OS == "Linux" && model == largeModels[vulkanModelCode].id {
			minMinor = 37
		} else if c.OS != "macOS" {
			continue
		}
		var major, minor, patch int
		if n, _ := fmt.Sscanf(c.AppVersion, "%d.%d.%d", &major, &minor, &patch); n != 3 || major == 0 && minor < minMinor {
			continue
		}
		if peer != "" {
			return ""
		}
		peer = id
	}
	return peer
}

func (b *openCodeBridge) start(ctx context.Context, model, prompt string, j *openCodeJob) (func(), int, string) {
	if strings.HasPrefix(model, workerPrefix) {
		return b.startWorker(ctx, strings.TrimPrefix(model, workerPrefix), prompt, j)
	}
	if strings.HasPrefix(model, agentPrefix) {
		return b.startTeam(ctx, model, prompt, j)
	}
	a := b.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	if ctx.Err() != nil || a.openCode != b || !a.openCodeReadyLocked() {
		return nil, 503, "Local access is unavailable."
	}
	if a.stopGeneration != nil || a.team.busy() || a.in != nil || a.connecting != nil || len(a.out) != 0 {
		return nil, 409, "Ramo is busy. Finish the current session first."
	}
	if model != largeModels[3].id && model != largeModels[4].id || !a.catalog.allowed(model) {
		return nil, 404, "Enable this model in Ramo first."
	}
	peer := a.openCodePeerLocked(model)
	if peer == "" && !a.localModelLocked(model) {
		if model == largeModels[vulkanModelCode].id {
			return nil, 503, "No available DeepSeek provider in this cluster. Check mutual trust, model access and memory."
		}
		return nil, 503, "No available Mac in this cluster. Check mutual trust, model access and memory."
	}
	j.allowed = func() bool {
		a.mu.Lock()
		defer a.mu.Unlock()
		pin := j.peer.Load()
		return a.openCode == b && a.openCodeReadyLocked() && a.catalog.allowed(model) && (pin == nil || a.trustsLocked(*pin) && a.inClusterLocked(*pin))
	}
	previous := a.generation
	a.generationLocked(command{Op: "generateCluster", Peer: peer, CatalogID: model, Prompt: prompt, Fingerprint: a.me.fingerprint, openCodeJob: j})
	g := a.generation
	if g == nil || g.openCodeJob != j {
		return nil, 503, "Ramo could not start a local generation."
	}
	if !g.Running {
		a.generation = previous
		return nil, 503, g.Status
	}
	a.changed()
	return func() {
		a.mu.Lock()
		defer a.mu.Unlock()
		if a.generation == g && g.Running {
			a.cancelGenerationLocked()
		}
	}, 0, ""
}

type openCodeHandler struct {
	host    string
	backend openCodeBackend
}

func openCodeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(v)
}

func openCodeError(message string) any {
	return map[string]any{"error": map[string]string{"message": message, "type": "ramo_error", "code": "local_generation"}}
}

func (h openCodeHandler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	reject := func(code int, msg string) { openCodeJSON(w, code, openCodeError(msg)) }
	ip, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil || ip != "127.0.0.1" || r.Host != h.host || r.URL.IsAbs() || r.URL.RawQuery != "" ||
		len(r.Header.Values("Origin")) != 0 || len(r.Header.Values("Referer")) != 0 ||
		len(r.Header.Values("Sec-Fetch-Site")) != 0 || len(r.Header.Values("Sec-Fetch-Dest")) != 0 ||
		len(r.Header.Values("Sec-Fetch-Mode")) != 0 || len(r.Header.Values("Sec-Fetch-User")) != 0 {
		reject(403, "Only local clients are supported.")
		return
	}
	switch r.URL.Path {
	case "/v1/models":
		if r.Method != http.MethodGet {
			reject(405, "Use GET.")
			return
		}
		ids, ok := h.backend.models()
		if !ok {
			reject(503, "Local access is unavailable.")
			return
		}
		items := make([]any, 0, len(ids))
		for _, id := range ids {
			items = append(items, map[string]any{"id": id, "object": "model", "created": 0, "owned_by": "ramo"})
		}
		openCodeJSON(w, 200, map[string]any{"object": "list", "data": items})
		return
	case "/v1/chat/completions", "/v1/agents":
		if r.Method != http.MethodPost {
			reject(405, "Use POST.")
			return
		}
	default:
		reject(404, "Unknown endpoint.")
		return
	}
	media, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || media != "application/json" || len(r.Header.Values("Content-Type")) != 1 || r.Header.Get("Content-Encoding") != "" {
		reject(415, "Use a JSON request.")
		return
	}
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 64<<10))
	if err != nil {
		reject(413, "Request exceeds 64 KiB or is incomplete.")
		return
	}
	if r.URL.Path == "/v1/agents" {
		b, ok := h.backend.(*openCodeBridge)
		if !ok {
			reject(503, "Agent dispatch is unavailable.")
			return
		}
		b.serveAgents(w, r, body)
		return
	}
	req, prompt, err := parseOpenCode(body)
	if err != nil {
		reject(400, err.Error())
		return
	}
	if req.title && r.Header.Get("X-Opencode-Session-Id") != "" {
		reject(400, "Automatic session titles are disabled for Ramo.")
		return
	}
	if req.Model == coderModel {
		b, ok := h.backend.(*openCodeBridge)
		if !ok {
			reject(503, "The Ramo desktop bridge is required.")
			return
		}
		b.serveCoderChat(w, r, req, prompt)
		return
	}
	job := &openCodeJob{limit: req.limit(), updates: make(chan openCodeUpdate, 1)}
	ctx, done := context.WithTimeout(r.Context(), 30*time.Minute)
	defer done()
	stop, code, problem := h.backend.start(ctx, req.Model, prompt, job)
	if code != 0 {
		reject(code, problem)
		return
	}
	defer stop()
	job.respond(ctx, w, req)
}

// A bounded mailbox holds only the latest cumulative text. A slow or
// disconnected client must not block token processing or the agent lock.
type openCodeJob struct {
	finish                 string // Explicit reason when the backend can distinguish EOS at the limit.
	observeWorker          func(agentResult)
	hedgeStarted, hedgeWon bool
	weightReadBytes        uint64
	weightWaitMS           int64
	routedQ4               bool
	peer                   atomic.Pointer[string]
	allowed                func() bool
	limit                  int
	promptTokens           int
	updates                chan openCodeUpdate
}

func (j *openCodeJob) setPeer(peer string) {
	if j != nil {
		if peer == "" {
			j.peer.Store(nil)
		} else {
			j.peer.Store(&peer)
		}
	}
}

type openCodeUpdate struct {
	text, status string
	tokens       int
	done         bool
}

func (j *openCodeJob) publish(g *clusterGeneration) {
	if j == nil || j.updates == nil || g.Running && g.Tokens == 0 {
		return
	}
	event := openCodeUpdate{g.Text, g.Status, g.Tokens, !g.Running}
	select {
	case <-j.updates:
	default:
	}
	j.updates <- event
}

func (j *openCodeJob) respond(ctx context.Context, w http.ResponseWriter, req openCodeRequest) {
	id, created := "chatcmpl-"+randomID(), time.Now().Unix()
	ctl := http.NewResponseController(w)
	write := func(line string) bool {
		if ctx.Err() == context.Canceled || j.allowed != nil && !j.allowed() {
			return false
		}
		ctl.SetWriteDeadline(time.Now().Add(10 * time.Second))
		_, err := io.WriteString(w, line+"\n\n")
		return err == nil && ctl.Flush() == nil
	}
	event := func(data any) bool { raw, err := json.Marshal(data); return err == nil && write("data: "+string(raw)) }
	frame := func(kind string, choices []any) map[string]any {
		return map[string]any{"id": id, "created": created, "object": "chat.completion" + kind, "model": req.Model, "choices": choices}
	}
	chunk := func(delta map[string]string, finish any) bool {
		return event(frame(".chunk", []any{map[string]any{"index": 0, "delta": delta, "finish_reason": finish}}))
	}
	fail := func(message string) {
		if !req.Stream {
			openCodeJSON(w, 422, openCodeError(message))
			return
		}
		if event(openCodeError(message)) {
			write("data: [DONE]")
		}
	}
	if req.Stream {
		w.Header().Set("Content-Type", "text/event-stream")
		if !chunk(map[string]string{"role": "assistant"}, nil) {
			return
		}
	}
	ticker := time.NewTicker(5 * time.Second)
	defer ticker.Stop()
	sent := ""
	for {
		select {
		case <-ctx.Done():
			if ctx.Err() == context.DeadlineExceeded {
				fail("Generation timed out.")
			}
			return
		case <-ticker.C:
			if req.Stream && !write(": preparing") {
				return
			}
		case progress := <-j.updates:
			if ctx.Err() != nil {
				return
			}
			if j.allowed != nil && !j.allowed() {
				if !req.Stream {
					openCodeJSON(w, 403, openCodeError("Local access stopped."))
				}
				return
			}
			if progress.done && progress.status != "Complete" && !(progress.tokens == j.limit && strings.HasPrefix(progress.status, "Reached ")) {
				fail(progress.status)
				return
			}
			if req.Stream {
				// A token may end mid-character. Wait for the next byte before
				// publishing a replacement character that could change.
				text := progress.text
				if !progress.done {
					text = strings.TrimRight(text, "\uFFFD")
				}
				if !strings.HasPrefix(text, sent) {
					fail("The model returned inconsistent text.")
					return
				}
				if text != sent && !chunk(map[string]string{"content": text[len(sent):]}, nil) {
					return
				}
				sent = text
			}
			if !progress.done {
				continue
			}
			finish := "stop"
			if j.finish != "" {
				finish = j.finish
			} else if progress.tokens == j.limit {
				finish = "length"
			}
			usage := map[string]int{"prompt_tokens": j.promptTokens, "completion_tokens": progress.tokens, "total_tokens": j.promptTokens + progress.tokens}
			if !req.Stream {
				message := map[string]string{"role": "assistant", "content": progress.text}
				out := frame("", []any{map[string]any{"index": 0, "message": message, "finish_reason": finish}})
				out["usage"] = usage
				openCodeJSON(w, 200, out)
				return
			}
			if !chunk(map[string]string{}, finish) {
				return
			}
			if req.StreamOptions.IncludeUsage {
				out := frame(".chunk", []any{})
				out["usage"] = usage
				if !event(out) {
					return
				}
			}
			write("data: [DONE]")
			return
		}
	}
}
