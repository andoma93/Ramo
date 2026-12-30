package main

import (
	"context"
	"os"
	"testing"
	"time"

	"github.com/andoma93/Ramo/agent/modelstore"
)

// Wait only in the opt-in physical tests. The desktop exposes this profile
// asynchronously and continues serving the original model during setup.
func awaitLocalQ4(t *testing.T, a *agent) {
	t.Helper()
	deadline := time.After(5 * time.Minute)
	tick := time.NewTicker(50 * time.Millisecond)
	defer tick.Stop()
	for {
		a.mu.Lock()
		ok, loading := a.q4 != nil, a.q4Loading != nil
		a.mu.Unlock()
		if ok {
			return
		}
		if !loading {
			t.Fatal("Q4 unavailable. Verify the derived file and model approval.")
		}
		select {
		case <-deadline:
			t.Fatal("Q4 verification timed out")
		case <-tick.C:
		}
	}
}

func testOpenCodeMac(t *testing.T, ctx context.Context, owner *identity, root, helper string) *openCodeBridge {
	t.Helper()
	m := largeModels[vulkanModelCode]
	a := newAgent(owner, "")
	a.caller, a.expert = "desktop", helper
	a.catalog = newClusterCache(owner, a.changed)
	a.catalog.store = offlineCatalogStore{modelstore.New(root)}
	a.action(catalogToggle(owner, m.id, true))
	if _, err := a.catalog.verifyInstalled(ctx, m.id, true); err != nil {
		t.Fatal("checkpoint unavailable")
	}
	if os.Getenv("RAMO_DEEPSEEK_Q4_DIR") != "" {
		awaitLocalQ4(t, a)
	}
	a.cluster = loadClusters(owner)
	if !replacePrivate(a.me.path+".opencode", []byte("opencode-local-v1 "+a.me.fingerprint)) {
		t.Fatal("test approval failed")
	}
	a.openCodeEnabled = true
	bridge := &openCodeBridge{owner: a}
	a.openCode = bridge
	t.Cleanup(func() {
		a.mu.Lock()
		a.openCode = nil
		a.openCodeEnabled = false
		a.mu.Unlock()
		a.action(command{Op: "reset"})
	})
	return bridge
}

func TestOpenCodeQ4Local(t *testing.T) {
	if !expertSupported || os.Getenv("RAMO_TEST_LOCAL_Q4") != "1" {
		t.Skip("select an offline Q4 model and helper")
	}
	root, helper := os.Getenv("RAMO_TEST_CLUSTER_ROOT"), os.Getenv("RAMO_TEST_EXPERT")
	if root == "" || !validExpertHelper(helper) || os.Getenv("RAMO_DEEPSEEK_Q4_DIR") == "" {
		t.Fatal("select a verified DeepSeek checkpoint, Q4 directory and helper")
	}
	ctx, stop := context.WithTimeout(t.Context(), 30*time.Minute)
	defer stop()
	bridge := testOpenCodeMac(t, ctx, policyOwner(t), root, helper)
	a := bridge.owner
	a.cluster.ActiveID = ""
	a.browse, a.enabled["test"] = true, true
	runOpenCodeLAN(t, ctx, bridge, "")
}
