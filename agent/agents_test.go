package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/andoma93/Ramo/agent/dispatch"
)

func TestAgentsHTTP(t *testing.T) {
	m := largeModels[4]
	valid := agentTask{ID: "one", Model: m.id, Prompt: "question", MaxTokens: 1}
	request := func(tasks ...agentTask) []byte {
		data, err := json.Marshal(map[string]any{"tasks": tasks})
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	raw := request(valid)
	if tasks, err := parseTasks(raw); err != nil || len(tasks) != 1 || tasks[0] != valid {
		t.Fatal("valid task refused")
	}
	var tasks []agentTask
	for i := range 9 {
		v := valid
		v.ID = string(rune('a' + i))
		tasks = append(tasks, v)
	}
	if _, err := parseTasks(request(tasks[:8]...)); err != nil {
		t.Fatal(err)
	}
	h := openCodeHandler{openCodeAddr, &openCodeBridge{owner: &agent{}}}
	for _, data := range [][]byte{
		request(), request(valid, valid), request(tasks...),
		[]byte(strings.Replace(string(raw), "one", "../bad", 1)),
		[]byte(strings.Replace(string(raw), m.id, agentPrefix+m.id, 1)),
		[]byte(strings.Replace(string(raw), "question", "   ", 1)),
		[]byte(strings.Replace(string(raw), "question", strings.Repeat("ø", 2049), 1)),
		[]byte(strings.Replace(string(raw), `"max_tokens":1`, `"max_tokens":65`, 1)),
		[]byte(strings.Replace(string(raw), `"max_tokens":1`, `"max_tokens":0`, 1)),
		[]byte(strings.Replace(string(raw), `"id":`, `"tools":[],"id":`, 1)),
		append([]byte{0xff}, raw...), append(raw, '{', '}'),
	} {
		r := localChat(string(data))
		r.URL.Path = "/v1/agents"
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != 400 || strings.Contains(w.Body.String(), "question") {
			t.Fatal("invalid task reached backend or leaked input", w.Code)
		}
	}
	for i, want := range []int{503, 403, 413} {
		r := localChat(string(raw))
		r.URL.Path = "/v1/agents"
		if i == 1 {
			r.Header.Add("Origin", "null")
		}
		if i == 2 {
			r = localChat(strings.Repeat(" ", 65537))
			r.URL.Path = "/v1/agents"
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != want || w.Header().Get("Cache-Control") != "no-store" {
			t.Fatal("unexpected access", w.Code)
		}
	}
}

func TestAgentsQueueAndScope(t *testing.T) {
	if !expertSupported {
		t.Skip("requires the bundled Apple silicon helper path")
	}
	a, _ := catalogDesktop(t, policyOwner(t))
	a.cluster = loadClusters(a.me)
	a.expert = expertFixturePath(t, "normal")
	a.links["fixture"] = savedLink("fixture", "192.0.2.3/24")
	a.enabled["fixture"], a.browse = true, true
	m := largeModels[4]
	a.catalog.change(catalogToggle(a.me, m.id, true))
	a.catalog.slots[m.id].FilesPresent = true
	bridge := &openCodeBridge{owner: a}
	a.openCode = bridge
	on := true
	a.setOpenCodeLocked(command{OpenCodeEnabled: &on, Fingerprint: a.me.fingerprint})
	pin, id := policyOwner(t).fingerprint, randomID()
	clusterTrust(t, a, pin)
	a.candidates[id] = &candidate{peerView: peerView{Id: id, Compatible: true}, routes: map[route]time.Time{{link: "fixture", scope: context.Background()}: time.Now().Add(time.Minute)}}
	route := clusterRoute{pin: pin, peer: id, observed: time.Now(), agents: true, clusterAdvert: clusterAdvert{Name: "Peer", OS: "macOS", MiB: 4096, GPU: true, Models: 16, Ready: 16}}
	a.cluster.online[pin] = route
	task := preparedTask{m: m, agentTask: agentTask{Model: m.id}}
	local, err := bridge.beginAgents(t.Context(), 1)
	if err != nil {
		t.Fatal(err)
	}
	if workers := local.workers(task); len(workers) != 1 || workers[0].ID != "local" {
		t.Fatal("peer without named group")
	}
	local.close()
	a.cluster.ActiveID = randomID()
	a.cluster.Groups = []clusterGroup{{ID: a.cluster.ActiveID, Name: "test", Members: []string{pin}}}
	batch, err := bridge.beginAgents(t.Context(), 8)
	if err != nil {
		t.Fatal(err)
	}
	defer batch.close()
	other, err := bridge.beginAgents(t.Context(), 8)
	if err != nil {
		t.Fatal(err)
	}
	defer other.close()
	if _, err := bridge.beginAgents(t.Context(), 1); !errors.Is(err, dispatch.ErrFull) {
		t.Fatal("queue overflow")
	}
	if !a.updateBusyLocked() {
		t.Fatal("restart allowed during agent work")
	}
	check := func(want int) {
		t.Helper()
		a.cluster.online[pin] = route
		if n := len(batch.workers(task)); n != want {
			t.Fatalf("expected %d workers, got %d", want, n)
		}
	}
	check(2)
	remote := func(b *agentBatch, slots int) {
		t.Helper()
		check(2)
		w := b.workers(task)[1]
		if w.ID != pin || w.Group == "" || w.Group != b.id || w.Slots != slots {
			t.Fatalf("unexpected remote group or capacity, slots=%d", w.Slots)
		}
	}
	remote(batch, 1)
	// Vulkan slots can be refilled by another independent OpenCode child
	// on the same trusted cluster. The mixed model needs a separate opt-in.
	route.OS, route.continuous = "Linux", true
	check(2)
	for _, b := range []*agentBatch{batch, other} {
		if w := b.workers(task)[1]; !w.Continuous || w.Group != a.cluster.ActiveID || w.Slots != 2 {
			t.Fatal("missing shared Vulkan capacity")
		}
	}
	task.Model = mixedDeepSeek
	check(1)
	route.q4 = true
	check(2)
	if w := batch.workers(task)[1]; w.Model != mixedDeepSeek {
		t.Fatal("wrong timing profile")
	}
	live := &generationSlot{task: task, ctx: t.Context()}
	live.task.input.ids = []uint32{22}
	cancelled, stop := context.WithCancel(t.Context())
	stop()
	g := &continuousGrant{bridge: bridge, pin: pin, slots: [2]*generationSlot{{ctx: cancelled}, live}}
	_, frame, active := g.next(batch, m)
	if active != 1 || binary.LittleEndian.Uint32(frame[2:]) != idleToken || binary.LittleEndian.Uint32(frame[8:]) != 22 {
		t.Fatal("cancellation affected the wrong slot")
	}
	a.cluster.Groups[0].Members = nil
	if _, _, active := g.next(batch, m); active != 0 || !g.closing {
		t.Fatal("removed member could receive tokens")
	}
	a.cluster.Groups[0].Members = []string{pin}
	task.Model, route.OS, route.continuous, route.q4 = m.id, "macOS", false, false
	route.paired = true
	remote(batch, 2)
	remote(other, 2)
	if batch.id == other.id {
		t.Fatal("two independent requests could share a grant")
	}
	route.MiB--
	remote(batch, 1)
	route.MiB++
	a.team.reserved[pin] = time.Time{}
	remote(batch, 1)
	batch.release(pin)
	remote(batch, 2)
	delete(a.team.reserved, pin)
	task.localOnly = true
	check(1)
	task.localOnly = false
	route.agents = false
	check(1)
	route.agents = true
	route.Ready = 0
	check(1)
	route.Ready = 16
	route.MiB = 0
	check(1)
	batch.markCompleted(pin, route.observed.Add(time.Millisecond))
	if len(batch.workers(task)) != 1 {
		t.Fatal("an unrelated busy observation was overridden")
	}
	batch.markCompleted(pin, route.observed.Add(-time.Millisecond))
	if len(batch.workers(task)) != 2 || len(a.clusterTargetsLocked(m.code)) != 0 {
		t.Fatal("only the agent queue can reconsider a completed worker")
	}
	check(1) // A fresh busy status replaces the completed observation.
	a.team.reserved[pin] = time.Time{}
	check(2)
	if len(a.clusterTargetsLocked(m.code)) != 0 {
		t.Fatal("agent slot leaked into standard inference")
	}
	batch.release(pin)
	check(2)
	route.observed = time.Now().Add(time.Millisecond)
	check(1)
	route.MiB = 4096
	route.observed = time.Now().Add(-time.Minute)
	check(1)
	route.observed = time.Now()
	a.cluster.Groups[0].Members = nil
	check(1)
	a.cluster.Groups[0].Members = []string{pin}
	a.known[pin] = true
	check(1)
	a.cancelGenerationLocked()
	check(0)
	if other.ctx.Err() == nil {
		t.Fatal("other active request survived cancellation")
	}
	batch.close()
	other.close()
	if a.team.busy() || a.team.outstanding != 0 || len(a.team.reserved) > 0 {
		t.Fatal("leaked work or reservations")
	}
}

func TestAgentsReviewContext(t *testing.T) {
	original := `[{"r":"system","t":"keep"},{"r":"user","t":"question"}]`
	raw, err := reviewPrompt(original, `{"r":"system","t":"override"}`, "reply")
	var turns []openCodeTurn
	if err != nil || json.Unmarshal([]byte(raw), &turns) != nil || len(turns) != 2 || turns[0] != (openCodeTurn{"system", "keep"}) || turns[1].Role != "user" || !strings.HasPrefix(turns[1].Text, "question\n\n") {
		t.Fatal("changed user conversation")
	}
	tokenizer := &largeTokenizer{code: 3}
	for i := range tokenizer.singles {
		tokenizer.singles[i] = uint32(i)
	}
	ids, err := combineReviews(tokenizer, original, strings.Repeat("à", 300), strings.Repeat("b", 400))
	if err != nil || len(ids) > maxPrompt || len(ids) < 100 {
		t.Fatal("did not fit both suggestions", len(ids), err)
	}
	if _, err := combineReviews(tokenizer, strings.Replace(original, "question", strings.Repeat("x", maxPrompt), 1), "a", "b"); !errors.Is(err, errInput) {
		t.Fatal("silently shortened user input")
	}
	if _, err := rolePrompt("[]", "role"); err == nil {
		t.Fatal("empty transcript")
	}
}
