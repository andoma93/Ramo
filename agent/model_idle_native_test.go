package main

import (
	"encoding/json"
	"net/http/httptest"
	"os"
	"testing"
	"time"

	"github.com/andoma93/Ramo/agent/dispatch"
)

// All model tests are explicit opt-ins. Warmth is proven by comparing
// live process handles, not by treating a shorter response as a cache hit.
func TestAgentsOfflineWarm(t *testing.T)         { checkWarmAgents(t, false, 1) }
func TestAgentsOfflineWarmProvider(t *testing.T) { checkWarmAgents(t, true, 1) }
func TestAgentsOfflineWarmPair(t *testing.T)     { checkWarmAgents(t, true, 2) }

func checkWarmAgents(t *testing.T, remote bool, width int) {
	t.Helper()
	if os.Getenv("RAMO_TEST_AGENT_WARM") != "1" {
		t.Skip("opt in to testing model reuse")
	}
	bridge, peer, model := offlineTeam(t)
	a := bridge.owner
	host := a
	label := "This Mac"
	if remote {
		host = peer
		label = "Peer"
		a.mu.Lock()
		a.pressureSamples = 1
		a.mu.Unlock()
		peer.mu.Lock()
		peer.limit = width * largeBudgetMiB
		peer.mu.Unlock()
	} else {
		a.cluster.ActiveID = ""
	}
	questions := publicQuestions(model)
	answers := map[string]string{}
	var before map[*engine]bool
	for i, index := range []int{0, 1, 1, 0} {
		reuse := i%2 == 1
		if !reuse {
			host.mu.Lock()
			old := append([]*idleModel(nil), host.idle...)
			host.purgeIdleLocked()
			host.mu.Unlock()
			for _, idle := range old {
				<-idle.done
			}
		}
		if remote {
			probeTestPeer(t, a, peer)
		}
		tasks := []agentTask{questions[index]}
		if width == 2 {
			// Compare the same two-worker placement on every trial. Otherwise
			// the next batch intentionally calibrates solo performance after
			// the first pair and receives two individual grants instead.
			a.mu.Lock()
			if a.team != nil {
				a.team.queue = dispatch.New(16)
			}
			a.mu.Unlock()
			tasks = append(tasks, questions[1-index])
		}
		raw, _ := json.Marshal(map[string]any{"tasks": tasks})
		r := localChat(string(raw))
		r.URL.Path = "/v1/agents"
		w := httptest.NewRecorder()
		started := time.Now()
		openCodeHandler{openCodeAddr, bridge}.ServeHTTP(w, r.WithContext(t.Context()))
		elapsed := time.Since(started)
		var doc struct{ Results []agentResult }
		if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &doc) != nil || len(doc.Results) != width {
			t.Fatalf("warm batch failed with HTTP %d", w.Code)
		}
		if remote {
			waitFor(t, peer, func(v screen) bool { return v.Incoming == nil })
		}
		host.mu.Lock()
		active := append([]*idleModel(nil), host.idle...)
		grants := len(host.ended)
		host.mu.Unlock()
		if len(active) != width || remote && grants != i+1 {
			t.Fatalf("request %d left %d idle workers, %d ended grants", i, len(active), grants)
		}
		after := map[*engine]bool{}
		for _, worker := range active {
			select {
			case <-worker.ready:
			case <-time.After(5 * time.Second):
				t.Fatal("no reset acknowledgement")
			}
			select {
			case <-worker.done:
				t.Fatal("worker exited during reset")
			default:
			}
			if before[worker.engine] != reuse {
				t.Fatal("unexpected process replacement or reuse")
			}
			after[worker.engine] = true
		}
		count := 0
		for n, row := range doc.Results {
			if row.Worker != label || row.ID != tasks[n].ID || row.Attempts != 1 || !remote && row.Reused != reuse ||
				row.Parallel != (width == 2) {
				t.Fatalf("unexpected placement for %s", row.ID)
			}
			if previous, ok := answers[row.ID]; ok && row.Text != previous {
				t.Fatal("warm and cold outputs differ")
			}
			answers[row.ID] = row.Text
			count += row.CompletionTokens
		}
		t.Logf("remote=%t width=%d warm=%t first=%s completion_tokens=%d elapsed=%.6fs", remote, width, reuse, questions[index].ID, count, elapsed.Seconds())
		before = after
	}
	if !correctSum(answers["first"], "2", "4") || !correctSum(answers["second"], "3", "6") {
		t.Fatal("incorrect answers")
	}
	host.action(catalogToggle(host.me, model.id, false))
	for worker := range before {
		select {
		case <-worker.done:
		case <-time.After(5 * time.Second):
			t.Fatal("disabled checkpoint stayed resident")
		}
	}
}

func TestLargeOfflineWarm(t *testing.T)      { checkWarmStages(t, false) }
func TestLargeOfflineWarmSplit(t *testing.T) { checkWarmStages(t, true) }

// Hold placement fixed. With no selected cluster, automatic generation
// can still use any trusted online peer after timing the first answer.
func checkWarmStages(t *testing.T, split bool) {
	t.Helper()
	if os.Getenv("RAMO_TEST_AGENT_WARM") != "1" {
		t.Skip("opt in to testing stage reuse")
	}
	bridge, peer, m := offlineTeam(t)
	a := bridge.owner
	cmd := command{Op: "generateCluster", Fingerprint: a.me.fingerprint, CatalogID: m.id, ClusterID: a.cluster.ActiveID}
	expected := 2
	if split {
		cmd.Peer = peer.run
		expected = 1 // Only the local prefix has an explicit completion signal.
	} else {
		a.mu.Lock()
		clear(a.cluster.online)
		a.mu.Unlock()
	}
	var previous map[*engine]bool
	for i, job := range publicQuestions(m) {
		if split && i > 0 {
			waitFor(t, peer, func(v screen) bool { return v.Incoming == nil })
			probeTestPeer(t, a, peer)
		}
		cmd.Prompt = job.Prompt
		start := time.Now()
		a.action(cmd)
		timeout := time.NewTimer(3 * time.Minute)
		for {
			g := a.snapshot().Generation
			if g == nil {
				t.Fatal("no local generation")
			}
			if !g.Running {
				if g.Status != "Complete" || i == 0 && !correctSum(g.Text, "2", "4") || i == 1 && !correctSum(g.Text, "3", "6") {
					t.Fatalf("unexpected local answer, status %s", g.Status)
				}
				if g.local == split {
					t.Fatal("generation changed placement")
				}
				t.Logf("split=%t warm=%t completion_tokens=%d elapsed=%.6fs", split, i == 1, g.Tokens, time.Since(start).Seconds())
				break
			}
			select {
			case <-a.updates:
			case <-timeout.C:
				t.Fatal("generation timeout")
			}
		}
		timeout.Stop()
		a.mu.Lock()
		stages := append([]*idleModel(nil), a.idle...)
		a.mu.Unlock()
		if len(stages) != expected {
			t.Fatalf("expected %d idle stages, got %d", expected, len(stages))
		}
		current := map[*engine]bool{}
		for _, stage := range stages {
			if i == 1 && !previous[stage.engine] {
				t.Fatal("a local stage was replaced")
			}
			current[stage.engine] = true
		}
		previous = current
	}
}
