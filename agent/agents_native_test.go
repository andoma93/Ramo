package main

import (
	"context"
	"encoding/json"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
	"github.com/andoma93/Ramo/agent/modelstore"
)

// Two ephemeral identities and a private loopback TLS listener. The helper
// and weights must be supplied by the developer. Never download or enroll.
func offlineTeam(t *testing.T) (*openCodeBridge, *agent, largeModel) {
	t.Helper()
	root, helper := os.Getenv("RAMO_TEST_CLUSTER_ROOT"), os.Getenv("RAMO_TEST_EXPERT")
	m := agentModel(os.Getenv("RAMO_TEST_LARGE_ID"))
	if !expertSupported || root == "" || helper == "" || m.code == 0 {
		t.Skip("select a verified Apple silicon checkpoint and helper")
	}
	if !validExpertHelper(helper) {
		t.Fatal("helper not available")
	}
	store := offlineCatalogStore{modelstore.New(root)}
	if _, err := store.Prepare(t.Context(), m.id, false, nil); err != nil {
		t.Fatal("offline checkpoint verification failed")
	}
	a, b, _ := largeTestPair(t, m, store, helper)
	a.cluster, b.cluster = loadClusters(a.me), loadClusters(b.me)
	a.catalog.slots[m.id].FilesPresent = true
	b.catalog.slots[m.id].FilesPresent = true
	a.cluster.ActiveID = randomID()
	a.cluster.Groups = []clusterGroup{{ID: a.cluster.ActiveID, Name: "test", Members: []string{b.me.fingerprint}}}
	b.cluster.NodeName = "Peer"
	if !replacePrivate(a.me.path+".opencode", []byte("opencode-local-v1 "+a.me.fingerprint)) {
		t.Fatal("test approval failed")
	}
	a.openCodeEnabled = true
	bridge := &openCodeBridge{owner: a}
	a.openCode = bridge
	t.Cleanup(func() { a.mu.Lock(); a.openCode = nil; a.openCodeEnabled = false; a.mu.Unlock() })
	probeTestPeer(t, a, b)
	return bridge, b, m
}

func probeTestPeer(t *testing.T, a, b *agent) {
	t.Helper()
	c := a.candidates[b.run]
	c.AppVersion = appVersion
	a.cluster.probing++
	a.inspectNode(&agent{me: &identity{cert: a.me.cert, fingerprint: a.me.fingerprint}, known: map[string]bool{b.me.fingerprint: false}, sdkLinks: map[string]string{}}, c, c.peerView, a.routesLocked(command{Peer: b.run}))
	if !a.cluster.online[b.me.fingerprint].agents {
		t.Fatal("missing authenticated capability")
	}
}

func publicQuestions(m largeModel) []agentTask {
	return []agentTask{
		{ID: "first", Model: m.id, Prompt: "What is 2 + 2? Reply with a single digit.", MaxTokens: 16},
		{ID: "second", Model: m.id, Prompt: "What is 3 + 3? Reply with a single digit.", MaxTokens: 16},
	}
}

// A serial control submits one task at a time. Removing the selected cluster
// is no longer enough to force serial execution on a capable Mac.
func measureAgentTasks(t *testing.T, bridge *openCodeBridge, m largeModel, serial bool) [2]agentResult {
	t.Helper()
	tasks := publicQuestions(m)
	var rows []agentResult
	ctx, stop := context.WithTimeout(t.Context(), 5*time.Minute)
	defer stop()
	step := 2
	if serial {
		step = 1
	}
	available := hardware.AvailableMiB()
	started := time.Now()
	for i := 0; i < len(tasks); i += step {
		raw, _ := json.Marshal(map[string]any{"tasks": tasks[i : i+step]})
		r := localChat(string(raw))
		r.URL.Path = "/v1/agents"
		w := httptest.NewRecorder()
		openCodeHandler{openCodeAddr, bridge}.ServeHTTP(w, r.WithContext(ctx))
		var doc struct {
			Results []agentResult `json:"results"`
		}
		if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &doc) != nil || len(doc.Results) != step {
			t.Fatalf("batch failed with HTTP %d: %s", w.Code, w.Body.String())
		}
		rows = append(rows, doc.Results...)
	}
	elapsed := time.Since(started)
	raw, _ := json.Marshal(rows)
	t.Logf("serial=%t available=%d MiB elapsed=%s results=%s", serial, available, elapsed, raw)
	one, two := rows[0], rows[1]
	if one.ID != "first" || two.ID != "second" || one.Attempts != 1 || two.Attempts != 1 ||
		!correctSum(one.Text, "2", "4") || !correctSum(two.Text, "3", "6") {
		t.Fatal("expected correct, ordered responses on the first attempt")
	}
	if serial && (one.Parallel || two.Parallel || one.Worker != "This Mac" || two.Worker != "This Mac") {
		t.Fatal("the single-worker control reached another worker")
	}
	if !serial && one.RunMS+two.RunMS <= elapsed.Milliseconds() {
		t.Fatal("the tasks did not actually overlap")
	}
	return [2]agentResult{one, two}
}

func TestAgentsOfflinePair(t *testing.T) {
	compareAgents(t, true)
}

func TestAgentsOfflineAdaptive(t *testing.T) {
	if os.Getenv("RAMO_TEST_AGENT_ADAPTIVE") != "1" {
		t.Skip("opt in to testing two workers on one Mac")
	}
	compareAgents(t, false)
}

func compareAgents(t *testing.T, acrossPeers bool) {
	t.Helper()
	bridge, b, m := offlineTeam(t)
	a := bridge.owner
	group := a.cluster.ActiveID
	t.Logf("Metal working set %d MiB, reserve %d MiB", metalWorkingSetMiB(), wholeReserveMiB(a.hardware.TotalMiB))
	order := []bool{false}
	switch os.Getenv("RAMO_TEST_AGENT_SERIAL") {
	case "1":
		order = []bool{false, true}
	case "first":
		order = []bool{true, false}
	}
	var previous [2]string
	for i, serial := range order {
		a.mu.Lock()
		a.cluster.ActiveID = ""
		if acrossPeers && !serial {
			a.cluster.ActiveID = group
		}
		a.mu.Unlock()
		if !serial && !acrossPeers {
			// A preceding control can leave transient allocations. Wait for
			// eligibility outside the measurement, without overriding policy.
			deadline := time.Now().Add(15 * time.Second)
			for {
				a.mu.Lock()
				ready := a.metalPairLocked(false)
				a.mu.Unlock()
				if ready {
					break
				}
				if time.Now().After(deadline) {
					t.Fatalf("insufficient headroom for two Metal workers (%d MiB available)", hardware.AvailableMiB())
				}
				time.Sleep(250 * time.Millisecond)
			}
		}
		if acrossPeers && !serial && i != 0 {
			probeTestPeer(t, a, b)
		}
		got := measureAgentTasks(t, bridge, m, serial)
		if !serial {
			if acrossPeers {
				if got[0].Worker == got[1].Worker {
					t.Fatal("the eligible peer was not used")
				}
				waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
			} else {
				for _, row := range got {
					if row.Worker != "This Mac" || !row.Parallel || row.Slots != 2 {
						t.Fatal("expected two local Metal workers")
					}
				}
			}
		}
		output := [2]string{got[0].Text, got[1].Text}
		if i != 0 && output != previous {
			t.Fatal("parallel and serial generations diverged")
		}
		previous = output
	}
}

// Simulate a coordinator whose own GPU cannot accept work. The provider
// uses its live headroom, one grant and two real, supervised helpers.
func TestAgentsOfflineDualProvider(t *testing.T) {
	if os.Getenv("RAMO_TEST_AGENT_ADAPTIVE") != "1" {
		t.Skip("opt in to the paired Metal provider")
	}
	bridge, b, m := offlineTeam(t)
	a := bridge.owner
	a.mu.Lock()
	a.pressureSamples = 1
	a.mu.Unlock()
	b.mu.Lock()
	b.limit = agentPairBudgetMiB
	b.mu.Unlock()
	probeTestPeer(t, a, b)
	if !a.cluster.online[b.me.fingerprint].acceptsPair() {
		t.Fatal("provider did not advertise a pair")
	}
	got := measureAgentTasks(t, bridge, m, false)
	for _, row := range got {
		if row.Worker != "Peer" || !row.Parallel || row.Slots != 2 {
			t.Fatal("expected two workers on one peer")
		}
	}
	waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
	b.mu.Lock()
	defer b.mu.Unlock()
	if len(b.ended) != 1 {
		t.Fatal("expected one provider grant for two tasks")
	}
}

// Use the desktop's periodic authenticated probes while work waits in the
// queue. A single initial status expires while long tasks are running.
func refreshAgentRoutes(ctx context.Context, a *agent) {
	tick := time.NewTicker(time.Second)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
			a.mu.Lock()
			a.refreshClusterLocked()
			a.mu.Unlock()
		}
	}
}

func TestAgentsOfflinePeerQueue(t *testing.T) {
	runProviderQueue(t, false)
}

// A peer can lose capacity after discovery. A 4 GiB refusal must allow
// two separate 2 GiB admissions, with no prompt sent on the refused grant.
func TestAgentsOfflineCapacityDrop(t *testing.T) {
	runProviderQueue(t, true)
}

func runProviderQueue(t *testing.T, drop bool) {
	t.Helper()
	if os.Getenv("RAMO_TEST_AGENT_ADAPTIVE") != "1" {
		t.Skip("opt in to testing a remote queue")
	}
	bridge, b, m := offlineTeam(t)
	a := bridge.owner
	tasks := publicQuestions(m)
	if !drop {
		third := tasks[0]
		third.ID = "third"
		tasks = append(tasks, third)
	}
	job, err := bridge.beginAgents(t.Context(), len(tasks))
	if err != nil {
		t.Fatal(err)
	}
	defer job.close()
	prepared, err := job.prepare(tasks)
	if err != nil {
		t.Fatal(err)
	}
	a.mu.Lock()
	a.pressureSamples = 1
	a.mu.Unlock()
	b.mu.Lock()
	b.limit = agentPairBudgetMiB
	b.mu.Unlock()
	probeTestPeer(t, a, b)
	if !a.cluster.online[b.me.fingerprint].acceptsPair() {
		t.Fatal("provider did not advertise a pair")
	}
	if drop {
		b.mu.Lock()
		b.limit = largeBudgetMiB
		b.mu.Unlock()
	}
	go refreshAgentRoutes(job.ctx, a)
	got, err := job.runPrepared(prepared)
	if err != nil {
		t.Fatal(err)
	}
	overlap := 0
	for i, row := range got {
		if row.Worker != "Peer" || row.ID != tasks[i].ID || drop && (row.Parallel || row.Slots != 1 || row.Attempts != 2) ||
			!drop && row.Attempts != 1 {
			t.Fatalf("unexpected placement, slots %d, overlap %v, attempts %d", row.Slots, row.Parallel, row.Attempts)
		}
		if row.Parallel {
			overlap++
		}
	}
	if !correctSum(got[0].Text, "2", "4") || !correctSum(got[1].Text, "3", "6") ||
		!drop && (overlap != 2 || got[0].Text != got[2].Text) {
		t.Fatal("unexpected answers or overlap")
	}
	waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
	if !drop {
		b.mu.Lock()
		defer b.mu.Unlock()
		if len(b.ended) != 2 {
			t.Fatal("expected one pair followed by a single grant")
		}
	}
}

func correctSum(text, operand, sum string) bool {
	answer := strings.TrimSuffix(strings.Join(strings.Fields(text), ""), ".")
	return answer == sum || answer == operand+"+"+operand+"="+sum
}
