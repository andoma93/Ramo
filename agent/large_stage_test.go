package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/andoma93/Ramo/agent/modelstore"
)

func TestLargeProtocol(t *testing.T) {
	for code, m := range largeModels {
		if _, ok := shapes[code]; ok {
			t.Fatal("mixed catalog precisions")
		}
		blank := expertBank{}
		split := largeBoundary(m.layers, 24576, 16384)
		if split <= m.layers/2 || split >= m.layers || largeBoundary(m.layers, 0, 0) >= m.layers {
			t.Fatal("invalid automatic split")
		}
		if b, n, err := blank.plan("catalog", m.header(0, 0, 0)); err != nil || n != 2 || b != blank {
			t.Fatal("preparation must be idempotent")
		}
		init := m.header(1, split, 0)
		bank, n, err := blank.plan("catalog", init)
		if err != nil || n != 1 || bank.size != largeBudgetMiB*MiB {
			t.Fatal("incorrect reservation")
		}
		step := append(m.header(2, split, 0), make([]byte, stageRowBytes)...)
		next, n, err := bank.plan("catalog", step)
		if err != nil || n != 5 || next.largePosition != 1 {
			t.Fatal("invalid first token")
		}
		other := largeModels[7-code]
		changed := append([]byte(nil), init...)
		changed[3] ^= 1
		for _, bad := range [][]byte{m.header(0, split, 0), m.header(1, m.layers, 0), m.header(1, 0, 0), m.header(1, split, maxPrompt), m.header(0, 0, 1), changed, step, init[:len(init)-1], append(init, 1)} {
			if _, _, err := blank.plan("catalog", bad); err == nil {
				t.Fatal("invalid stage admitted")
			}
		}
		for _, work := range []string{"stage", "qwen", "moe", "blocks"} {
			if _, _, err := blank.plan(work, init); err == nil {
				t.Fatal("cross-workload initialization")
			}
		}
		for _, bad := range [][]byte{init, m.header(0, 0, 0), catalogHeader(t, cachePrepare, shapes[1]), {wholeOp}, {4}, step[:len(step)-1], append(step, 0), append(other.header(2, split, 0), step[largeHeader:]...)} {
			if _, _, err := bank.plan("catalog", bad); err == nil {
				t.Fatal("inconsistent transition")
			}
		}
		if _, _, err := next.plan("catalog", step); err == nil {
			t.Fatal("accepted replay")
		}
		binary.LittleEndian.PutUint16(step[largeHeader:], 0x7fc0)
		if _, _, err := bank.plan("catalog", step); err == nil {
			t.Fatal("accepted NaN")
		}
		binary.LittleEndian.PutUint16(step[largeHeader:], 0xff80)
		if _, _, err := bank.plan("catalog", step); err == nil {
			t.Fatal("accepted infinity")
		}
		if bank.largeLimit != maxAnswer {
			t.Fatal("short prompt exceeds output budget")
		}
		bank.largePosition = maxAnswer
		if _, _, err := bank.plan("catalog", append(m.header(2, split, maxAnswer), make([]byte, stageRowBytes)...)); err == nil {
			t.Fatal("output limit not enforced")
		}
		bank.largePosition = largeContext
		if _, _, err := bank.plan("catalog", append(m.header(2, split, largeContext), make([]byte, stageRowBytes)...)); err == nil {
			t.Fatal("context overflow")
		}
	}
}

func TestLargeDesktopConsent(t *testing.T) {
	owner := policyOwner(t)
	a, store := catalogDesktop(t, owner)
	for _, m := range largeModels {
		toggle := catalogToggle(owner, m.id, true)
		toggle.Op = "enableAndPrepare"
		for _, op := range []string{"generateCluster", "enableAndPrepare", "stopGeneration", "clearGeneration"} {
			if a.handle(t.Context(), query{command: command{Op: op, CatalogID: m.id}}, &reply{}) == nil {
				t.Fatal("SDK issued a desktop command")
			}
		}
		a.action(toggle)
		transfer := store.next(t)
		if transfer.id != m.id || a.catalog.allowed(shapes[1].id) || a.catalog.allowed(shapes[2].id) {
			t.Fatal("unexpected permission")
		}
		a.action(catalogToggle(owner, m.id, false))
		select {
		case <-transfer.ctx.Done():
		case <-time.After(time.Second):
			t.Fatal("download survived disable")
		}
		awaitCatalog(t, a, m.id, "failed")
		a.action(command{Op: "generateCluster", CatalogID: m.id, Fingerprint: owner.fingerprint, Prompt: "private question"})
		v := a.snapshot()
		b, _ := json.Marshal(v)
		if v.Generation == nil || v.Generation.Running || strings.Contains(string(b), "private question") {
			t.Fatal("disabled generation or leaked question")
		}
		a.action(command{Op: "clearGeneration"})
		if a.snapshot().Generation != nil {
			t.Fatal("answer still visible")
		}
	}
}

type largeTestStore interface {
	clusterStore
	largeStore
}

// Two isolated identities use only a loopback listener. No discovery, saved
// user decisions, SDK setting, external downloads or new network permissions.
func largeTestPair(t *testing.T, m largeModel, store largeTestStore, helper string) (*agent, *agent, command) {
	t.Helper()
	user, peer := policyOwner(t), policyOwner(t)
	desktop := func(owner, other *identity) *agent {
		db := owner.peers()
		db[other.fingerprint] = false
		owner.access[other.fingerprint] = trustedRule()
		if !owner.save(db) {
			t.Fatal("could not save isolated test trust")
		}
		a := newAgent(owner, "")
		a.caller, a.expert = "desktop", helper
		a.catalog = newClusterCache(a.me, a.changed)
		a.catalog.store = store
		a.action(catalogToggle(owner, m.id, true))
		a.limit = largeBudgetMiB
		t.Cleanup(func() { a.action(command{Op: "reset"}) })
		return a
	}
	a, b := desktop(user, peer), desktop(peer, user)
	r := provide(t, b)
	a.browse, a.enabled[r.link] = true, true
	a.links[r.link] = &network{listening: r.source.String()}
	a.candidates[b.run] = &candidate{peerView: peerView{Id: b.run, Compatible: true}, routes: map[route]time.Time{r: time.Now().Add(time.Hour)}, last: time.Now()}
	return a, b, command{Op: "generateCluster", Peer: b.run, Fingerprint: user.fingerprint, CatalogID: m.id, Prompt: "What is 2 + 2? Reply with a single digit."}
}

// Explicit developer opt-in. The store refuses network and removal even if
// a checkpoint becomes unavailable during the test.
func TestLargeOfflinePair(t *testing.T) {
	id := os.Getenv("RAMO_TEST_LARGE_ID")
	root, helper := os.Getenv("RAMO_TEST_CLUSTER_ROOT"), os.Getenv("RAMO_TEST_EXPERT")
	if id == "" || root == "" || helper == "" || !expertSupported {
		t.Skip("Select one installed large checkpoint and packaged Mac helper.")
	}
	var m largeModel
	for _, model := range largeModels {
		if model.id == id {
			m = model
		}
	}
	if m.code == 0 || !validExpertHelper(helper) {
		t.Fatal("check model selection and helper")
	}
	store := offlineCatalogStore{modelstore.New(root)}
	start := time.Now()
	if _, err := store.Prepare(t.Context(), id, false, nil); err != nil {
		t.Fatal("selected checkpoint failed offline verification")
	}
	t.Logf("verified in %s", time.Since(start))
	a, b, c := largeTestPair(t, m, store, helper)
	start = time.Now()
	a.action(c)
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Minute)
	defer cancel()
	var previous string
	active := false
	for {
		v := a.snapshot().Generation
		if v == nil {
			t.Fatal("no generation")
		}
		if v.Status != previous {
			t.Logf("%s %s", time.Since(start), v.Status)
			previous = v.Status
		}
		if inc := b.snapshot().Incoming; inc != nil && inc.Trusted && inc.Automatic && inc.Unlimited && inc.Used == largeBudgetMiB*MiB {
			active = true
		}
		if !v.Running {
			if !active || v.Status != "Complete" || strings.TrimSpace(v.Text) != "4" {
				t.Fatalf("expected the public arithmetic answer, got %q with status %s", v.Text, v.Status)
			}
			t.Logf("%d output tokens in %s including setup and prompt", v.Tokens, time.Since(start))
			break
		}
		select {
		case <-ctx.Done():
			t.Fatal("timeout")
		case <-time.After(60 * time.Millisecond):
		}
	}
	waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
}

// Use an offline store and no candidates. Exercise a restored permission
// with files on disk, including the first verification after a restart.
func TestLargeOfflineAutomatic(t *testing.T) {
	id := os.Getenv("RAMO_TEST_LARGE_ID")
	root, helper := os.Getenv("RAMO_TEST_CLUSTER_ROOT"), os.Getenv("RAMO_TEST_EXPERT")
	if id == "" || root == "" || helper == "" || !expertSupported {
		t.Skip("Select one installed large checkpoint and packaged Mac helper.")
	}
	owner := policyOwner(t)
	a := newAgent(owner, "")
	a.caller, a.expert, a.browse = "desktop", helper, true
	a.cluster = loadClusters(a.me)
	a.catalog = newClusterCache(a.me, a.changed)
	a.catalog.store = offlineCatalogStore{modelstore.New(root)}
	slot := a.catalog.slots[id]
	if slot == nil {
		t.Fatal("unknown model")
	}
	slot.FilesPresent = true
	a.action(catalogToggle(owner, id, true))
	t.Cleanup(func() { a.action(command{Op: "reset"}) })
	a.action(command{Op: "generateCluster", Fingerprint: owner.fingerprint, CatalogID: id, Prompt: "What is 2 + 2? Reply with a single digit."})
	ctx, stop := context.WithTimeout(t.Context(), 3*time.Minute)
	defer stop()
	for {
		g := a.snapshot().Generation
		if g == nil {
			t.Fatal("no generation")
		}
		if !g.Running {
			if g.Status != "Complete" || strings.TrimSpace(g.Text) != "4" || !strings.Contains(g.Details, "This Mac") {
				t.Fatalf("local generation failed: %s (%s)", g.Status, g.Details)
			}
			t.Log(g.Details)
			return
		}
		select {
		case <-a.updates:
		case <-ctx.Done():
			t.Fatal("timeout")
		}
	}
}
