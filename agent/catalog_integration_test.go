package main

import (
	"bytes"
	"context"
	"encoding/hex"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/andoma93/Ramo/agent/modelstore"
)

// Even if the files disappear after preflight, this fixture cannot download
// or remove models. It retains the production verifier and shard access.
type offlineCatalogStore struct{ *modelstore.Store }

func (s offlineCatalogStore) Prepare(ctx context.Context, id string, _ bool, progress func(int64, int64)) (string, error) {
	return s.Store.Prepare(ctx, id, false, progress)
}
func (offlineCatalogStore) Remove(string) error { return errWorkload }

func loopbackPythonShape(name string) (modelShape, bool) {
	switch name {
	case "", qwenModel:
		return shapes[1], true
	case deepseekModel:
		return shapes[2], true
	default:
		return modelShape{}, false
	}
}

func TestCatalogLoopbackSelection(t *testing.T) {
	for name, code := range map[string]byte{"": 1, qwenModel: 1, deepseekModel: 2} {
		m, ok := loopbackPythonShape(name)
		asset := m.asset()
		if !ok || m.code != code || m.id != asset.ID || (name != "" && name != m.id) || len(asset.Revision) != 40 {
			t.Fatal("The loopback model must select exactly one pinned revision.")
		}
	}
	if _, ok := loopbackPythonShape("unknown"); ok {
		t.Fatal("An unknown test model must not fall back to another model.")
	}
}

func loopbackCatalog(t *testing.T, model modelShape) (*agent, *agent, string) {
	return loopbackCatalogGrant(t, model, false)
}

func loopbackCatalogGrant(t *testing.T, model modelShape, whole bool) (*agent, *agent, string) {
	t.Helper()
	root, helper, worker := os.Getenv("RAMO_TEST_CLUSTER_ROOT"), os.Getenv("RAMO_TEST_EXPERT"), os.Getenv("RAMO_WORKER")
	if root == "" || helper == "" || worker == "" || !expertSupported {
		t.Skip("Select RAMO_TEST_CLUSTER_ROOT, RAMO_TEST_EXPERT and RAMO_WORKER on Apple silicon.")
	}
	if !validExpertHelper(helper) {
		t.Fatal("Expected a trusted native expert helper.")
	}
	store := offlineCatalogStore{modelstore.New(root)}
	requestStore := store
	if separate := os.Getenv("RAMO_TEST_REQUESTER_ROOT"); separate != "" {
		local, e1 := os.Stat(separate)
		peer, e2 := os.Stat(root)
		if e1 != nil || e2 != nil || os.SameFile(local, peer) {
			t.Fatal("Select two distinct private model roots.")
		}
		// Both agents must complete a cold verification from the request.
		requestStore = offlineCatalogStore{modelstore.New(separate)}
	} else {
		start := time.Now()
		if _, err := store.Prepare(t.Context(), model.id, false, nil); err != nil {
			t.Fatalf("Preflight failed. Provide the complete private pinned %s directory.", model.id)
		}
		t.Logf("offline verification %s", time.Since(start))
	}

	user, owner := policyOwner(t), policyOwner(t)
	peers := owner.peers()
	peers[user.fingerprint] = false
	owner.access[user.fingerprint] = trustedRule()
	if !owner.save(peers) {
		t.Fatal("Could not save an isolated trusted pairing.")
	}
	// Both isolated desktops require a separate, local opt-in.
	desktop := func(me *identity, files offlineCatalogStore) *agent {
		p := newAgent(me, worker)
		p.caller = "desktop"
		p.catalog = newClusterCache(p.me, p.changed)
		p.catalog.store = files
		enabled := true
		p.action(command{Op: "setClusterModel", CatalogID: model.id, Fingerprint: me.fingerprint, ModelEnabled: &enabled})
		for _, candidate := range shapes {
			if p.catalog.allowed(candidate.id) != (candidate.id == model.id) {
				t.Fatal("Expected only the test model to be enabled.")
			}
		}
		return p
	}
	requester, b := desktop(user, requestStore), desktop(owner, store)
	b.expert = helper
	bridge := sdkBridge{catalog: requester.catalog, links: map[string]string{}, pins: map[string]bool{owner.fingerprint: false}}
	a := bridge.outbound(user, worker, randomID())
	t.Cleanup(func() {
		a.action(command{Op: "reset"})
		b.action(command{Op: "reset"})
	})
	r := provide(t, b)
	if !r.target.Addr().IsLoopback() {
		t.Fatal("Expected a loopback route.")
	}
	req := expertCommand("request", randomID())
	req.Workload, req.Unlimited, req.Reconnect = "catalog", true, true
	if whole {
		if model.id != qwenModel {
			t.Fatal("Expected Qwen.")
		}
		b.mu.Lock()
		b.limit = wholeBudgetMiB
		b.mu.Unlock()
		req.Mib = wholeBudgetMiB
		start := time.Now()
		for {
			status, _ := b.catalog.prepare(t.Context(), qwenModel)
			if status == 2 {
				break
			}
			if status == 0 || time.Since(start) > 90*time.Second {
				t.Fatal("Offline provider preflight failed.")
			}
			time.Sleep(25 * time.Millisecond)
		}
		b.action(command{Op: "armWholeBenchmark", Fingerprint: owner.fingerprint, TargetFingerprint: user.fingerprint})
		if v := b.snapshot().WholeBenchmark; v == nil || v.Orders != 2 {
			t.Fatal("Check provider memory and explicit public job approval.")
		}
	}
	a.mu.Lock()
	a.startReviewLocked([]route{r}, req)
	a.mu.Unlock()
	out := waitFor(t, a, func(v screen) bool { return !v.Connecting }).Outgoing
	if out == nil || !out.Known || !out.Reconnect || out.Fingerprint != owner.fingerprint || out.State != "verify" {
		t.Fatal("Missing isolated SDK pairing.")
	}
	confirm := expertCommand("confirm", out.Id)
	confirm.Workload = "catalog"
	confirm.Mib = req.Mib
	invoke(t, a, query{command: confirm})
	out = waitFor(t, a, func(v screen) bool { return v.Outgoing == nil || v.Outgoing.State == "active" }).Outgoing
	in := b.snapshot().Incoming
	if out == nil || in == nil || !in.Automatic || !out.Trusted || !out.Unlimited || out.Workload != "catalog" || in.Workload != "catalog" || in.Caller != "sdk" || in.Fingerprint != user.fingerprint {
		t.Fatal("Missing trusted catalog grant.")
	}
	return a, b, out.Id
}

// Run an explicitly selected, trusted integration script on the requesting
// side only, after the loopback grant has been approved. The child writes SDK
// requests to stdout and reads replies from stdin. Keep stderr aggregate-only.
func TestCatalogPythonLoopback(t *testing.T) {
	python, script := os.Getenv("RAMO_SDK_PYTHON"), os.Getenv("RAMO_TEST_CLUSTER_SCRIPT")
	if python == "" || script == "" {
		t.Skip("Select RAMO_SDK_PYTHON and a trusted local RAMO_TEST_CLUSTER_SCRIPT.")
	}
	for _, path := range []string{python, script} {
		if st, err := os.Stat(path); err != nil || !filepath.IsAbs(path) || !st.Mode().IsRegular() {
			t.Fatal("Expected absolute regular file paths for the SDK interpreter and test script.")
		}
	}
	model, ok := loopbackPythonShape(os.Getenv("RAMO_TEST_CLUSTER_MODEL"))
	if !ok {
		t.Fatal("Select a supported RAMO_TEST_CLUSTER_MODEL.")
	}
	a, b, id := loopbackCatalogGrant(t, model, os.Getenv("RAMO_TEST_WHOLE_PAIR") == "1")
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Minute)
	defer cancel()
	// Reproduce two desktops whose model stores are already verified.
	// Measure this separately. The grant remains empty until Python loads it.
	var verifiedNS int64
	if os.Getenv("RAMO_TEST_PREVERIFY") == "1" {
		if os.Getenv("RAMO_TEST_REQUESTER_ROOT") == "" {
			t.Fatal("Preverification needs two independent offline stores.")
		}
		start := time.Now()
		for {
			local, _ := a.catalog.prepare(ctx, model.id)
			peer, _ := b.catalog.prepare(ctx, model.id)
			if local == 2 && peer == 2 {
				break
			}
			if local == 0 || peer == 0 || time.Since(start) >= 90*time.Second {
				t.Fatal("Offline preverification failed.")
			}
			time.Sleep(10 * time.Millisecond)
		}
		verifiedNS = time.Since(start).Nanoseconds()
	}
	cmd := exec.CommandContext(ctx, python, "-I", "-B", "-u", script)
	cmd.Env = append(os.Environ(), "RAMO_TEST_CLUSTER_ID="+id, "RAMO_TEST_CLUSTER_MODEL="+model.id,
		"RAMO_TEST_PREVERIFIED_NS="+strconv.FormatInt(verifiedNS, 10),
		"RAMO_TEST_CLUSTER_REVISION="+model.asset().Revision,
		"HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "HF_HUB_DISABLE_TELEMETRY=1", "TOKENIZERS_PARALLELISM=false")
	cmd.Stderr = os.Stderr
	input, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal("Could not open the SDK request pipe.")
	}
	output, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal("Could not open the SDK response pipe.")
	}
	if err = cmd.Start(); err != nil {
		t.Fatal("Could not start the SDK integration script.")
	}
	a.runSDK(input, output)
	output.Close()
	if err = cmd.Wait(); err != nil {
		t.Fatalf("SDK integration script failed: %v", err)
	}
	waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
}

func TestCatalogNativeLoopback(t *testing.T) {
	a, b, id := loopbackCatalog(t, shapes[1])
	send := func(data []byte) []byte {
		t.Helper()
		return invoke(t, a, query{command: command{Op: "expert", Id: id}, Data: data}).Data
	}
	used := func(n int) {
		t.Helper()
		out, in := a.snapshot().Outgoing, b.snapshot().Incoming
		if out == nil || in == nil || out.Used != n || in.Used != n {
			t.Fatal("Unexpected catalog reservation.")
		}
	}
	revision, err := hex.DecodeString(shapes[1].asset().Revision)
	if err != nil || len(revision) != 20 {
		t.Fatal("Expected the pinned model revision.")
	}
	header := append([]byte{cachePrepare, 1}, revision...)
	start := time.Now()
	for {
		status := send(header)
		if bytes.Equal(status, []byte{1, 2}) {
			break
		}
		if !bytes.Equal(status, []byte{1, 1}) || time.Since(start) > 90*time.Second {
			t.Fatal("Expected the pinned model to be ready.")
		}
		time.Sleep(5 * time.Millisecond)
	}
	used(0)
	t.Logf("attach and prepare %s", time.Since(start))
	header[0] = cacheLoad
	load := func(coords []byte) {
		t.Helper()
		body := append(bytes.Clone(header), coords...)
		start := time.Now()
		if !bytes.Equal(send(body), []byte{1}) {
			t.Fatal("Catalog load failed.")
		}
		elapsed := time.Since(start)
		n := len(coords) / 2
		used(n * 2654208)
		t.Logf("slots=%d load_body_bytes=%d provider_bytes=%d load=%s", n, len(body), n*2654208, elapsed)
	}
	release := func() {
		t.Helper()
		start := time.Now()
		if !bytes.Equal(send([]byte{4}), []byte{1}) {
			t.Fatal("Release failed.")
		}
		t.Logf("release=%s", time.Since(start))
		used(0)
	}
	input := bytes.Repeat([]byte{0x80, 0x3e, 0x00, 0xbf}, 1024)
	run := func(slots ...byte) []byte {
		t.Helper()
		body := append([]byte{cacheRows, byte(len(slots))}, slots...)
		body = append(body, input...)
		first := send(body)
		if len(first) != 1+len(slots)*4096 || first[0] != 1 || bytes.Equal(first[1:], make([]byte, len(first)-1)) {
			t.Fatal("Invalid selected expert reply.")
		}
		start := time.Now()
		for range 32 {
			if !bytes.Equal(first, send(body)) {
				t.Fatal("Warm selected rows changed.")
			}
		}
		t.Logf("selected=%d input_bytes=%d reply_bytes=%d mean_32=%s", len(slots), len(body), len(first), time.Since(start)/32)
		return first[1:]
	}
	var coords []byte
	for i := range 128 {
		coords = append(coords, 3, byte(i))
	}
	load(coords)
	bulk := run(127, 0, 38)
	release()
	// Same layer-three row at a different slot, plus two distant layers.
	sparse := []byte{0, 7, 47, 18, 3, 127}
	load(sparse)
	rows := run(2, 0, 1)
	if !bytes.Equal(rows[:4096], bulk[:4096]) || bytes.Equal(rows[:4096], rows[4096:8192]) || bytes.Equal(rows[4096:8192], rows[8192:]) {
		t.Fatal("Catalog coordinates or result ordering changed.")
	}
	// Compare two non-contiguous updates with the full reference. Slot
	// one must keep its old values throughout both replacements.
	patch := func(triples ...byte) {
		t.Helper()
		body := append(catalogHeader(t, cachePatch, shapes[1]), triples...)
		if !bytes.Equal(send(body), []byte{1}) {
			t.Fatal("In-place replacement failed.")
		}
		used(3 * shapes[1].rowBytes())
	}
	patch(2, 3, 38, 0, 3, 0)
	changed := run(0, 1, 2)
	if !bytes.Equal(changed[:4096], bulk[4096:8192]) || !bytes.Equal(changed[4096:8192], rows[8192:]) || !bytes.Equal(changed[8192:], bulk[8192:]) {
		t.Fatal("Patched rows did not match the full bank and retained slot.")
	}
	patch(0, 0, 7, 2, 3, 127)
	if !bytes.Equal(run(2, 0, 1), rows) {
		t.Fatal("Restoring a previous selection changed the output.")
	}
	release()
	load(sparse)
	if !bytes.Equal(rows[4096:], run(0, 1)) {
		t.Fatal("Results changed after reloading the same coordinates.")
	}
	b.mu.Lock()
	engine := b.in.compute
	b.mu.Unlock()
	enabled := false
	b.action(command{Op: "setClusterModel", CatalogID: qwenModel, Fingerprint: b.me.fingerprint, ModelEnabled: &enabled})
	waitFor(t, a, func(v screen) bool { return v.Outgoing == nil })
	select {
	case <-engine.done:
	case <-time.After(5 * time.Second):
		t.Fatal("The helper survived catalog revocation.")
	}
	q := query{command: command{Op: "expert", Id: id}, Data: append([]byte{cacheRows, 1, 0}, input...)}
	if b.catalog.allowed(qwenModel) || b.snapshot().Incoming != nil || a.handle(t.Context(), q, &reply{}) == nil {
		t.Fatal("The disabled model was still accessible.")
	}
}
