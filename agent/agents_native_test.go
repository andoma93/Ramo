package main

import (
	"context"
	"encoding/json"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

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

func TestAgentsOfflinePair(t *testing.T) {
	bridge, b, m := offlineTeam(t)
	tasks := []agentTask{
		{ID: "first", Model: m.id, Prompt: "What is 2 + 2? Reply with a single digit.", MaxTokens: 16},
		{ID: "second", Model: m.id, Prompt: "What is 3 + 3? Reply with a single digit.", MaxTokens: 16},
	}
	raw, _ := json.Marshal(map[string]any{"tasks": tasks})
	a := bridge.owner
	group := a.cluster.ActiveID
	order := []bool{true}
	// The same public inputs through one local worker, with no selected group.
	switch os.Getenv("RAMO_TEST_AGENT_SERIAL") {
	case "1":
		order = []bool{true, false}
	case "first":
		order = []bool{false, true}
	}
	var previous []agentResult
	for i, parallel := range order {
		a.mu.Lock()
		a.cluster.ActiveID = ""
		if parallel {
			a.cluster.ActiveID = group
		}
		a.mu.Unlock()
		if parallel && i != 0 {
			probeTestPeer(t, a, b)
		}
		r := localChat(string(raw))
		r.URL.Path = "/v1/agents"
		ctx, stop := context.WithTimeout(t.Context(), 4*time.Minute)
		w := httptest.NewRecorder()
		start := time.Now()
		openCodeHandler{openCodeAddr, bridge}.ServeHTTP(w, r.WithContext(ctx))
		elapsed := time.Since(start)
		stop()
		var doc struct {
			Results []agentResult `json:"results"`
		}
		if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &doc) != nil || len(doc.Results) != 2 {
			t.Fatalf("batch failed with HTTP %d: %s", w.Code, w.Body.String())
		}
		t.Logf("parallel=%t in %s, %s", parallel, elapsed, w.Body.String())
		one, two := doc.Results[0], doc.Results[1]
		if one.ID != "first" || two.ID != "second" || one.Attempts != 1 || two.Attempts != 1 ||
			!correctSum(one.Text, "2", "4") || !correctSum(two.Text, "3", "6") {
			t.Fatal("expected correct, ordered responses on the first attempt")
		}
		if parallel {
			if one.Worker == two.Worker || one.RunMS+two.RunMS <= elapsed.Milliseconds() {
				t.Fatal("expected overlapping work on both agents")
			}
			waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
		} else if one.Worker != "This Mac" || two.Worker != "This Mac" {
			t.Fatal("the single-worker control reached a peer")
		}
		if i != 0 && (previous[0].Text != one.Text || previous[1].Text != two.Text) {
			t.Fatal("parallel and serial generations diverged")
		}
		previous = doc.Results
	}
}

func correctSum(text, operand, sum string) bool {
	answer := strings.TrimSuffix(strings.Join(strings.Fields(text), ""), ".")
	return answer == sum || answer == operand+"+"+operand+"="+sum
}
