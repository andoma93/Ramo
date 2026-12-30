package main

import (
	"bytes"
	"context"
	"encoding/hex"
	"errors"
	"os"
	"strings"
	"testing"
	"time"
)

// The tests exercise the production consent path without allowing downloads,
// native helper launches, or model reads. Each transfer waits for the test to
// finish it, unless its owning lease or the desktop cancels first.
type catalogAttempt struct {
	ctx      context.Context
	id       string
	progress func(int64, int64)
	finish   chan error
}
type catalogFixture struct {
	attempts      chan catalogAttempt
	removed       chan string
	verifyErr     error
	verifications int
}

func (f *catalogFixture) Prepare(ctx context.Context, id string, download bool, progress func(int64, int64)) (string, error) {
	if !download {
		f.verifications++
		return id, f.verifyErr
	}
	attempt := catalogAttempt{ctx, id, progress, make(chan error, 1)}
	select {
	case f.attempts <- attempt:
	case <-ctx.Done():
		return "", ctx.Err()
	}
	select {
	case err := <-attempt.finish:
		return id, err
	case <-ctx.Done():
		return "", ctx.Err()
	}
}
func (f *catalogFixture) Remove(id string) error { f.removed <- id; return nil }

func catalogDesktop(t *testing.T, owner *identity) (*agent, *catalogFixture) {
	t.Helper()
	a := settingsDesktop(owner)
	f := &catalogFixture{attempts: make(chan catalogAttempt, 4), removed: make(chan string, 2)}
	a.catalog = newClusterCache(a.me, a.changed)
	a.catalog.store = f
	t.Cleanup(func() {
		for _, m := range a.catalog.view() {
			if m.State == "preparing" {
				a.catalog.change(command{Op: "cancelClusterModel", CatalogID: m.ID})
			}
		}
	})
	return a, f
}

func catalogToggle(owner *identity, id string, on bool) command {
	return command{Op: "setClusterModel", Fingerprint: owner.fingerprint, CatalogID: id, ModelEnabled: &on}
}

func (f *catalogFixture) next(t *testing.T) catalogAttempt {
	t.Helper()
	select {
	case attempt := <-f.attempts:
		return attempt
	case <-time.After(3 * time.Second):
		t.Fatal("preparation did not begin")
		return catalogAttempt{}
	}
}

func awaitCatalog(t *testing.T, a *agent, id, state string) clusterModel {
	t.Helper()
	timeout := time.After(3 * time.Second)
	for {
		for _, item := range a.catalog.view() {
			if item.ID == id && item.State == state {
				return item
			}
		}
		select {
		case <-a.updates:
		case <-timeout:
			t.Fatalf("expected %s in %s, got %+v", id, state, a.catalog.view())
		}
	}
}

func TestWholePairInstalledModel(t *testing.T) {
	owner := policyOwner(t)
	a, files := catalogDesktop(t, owner)
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	if path, err := a.catalog.verifiedWhole(ctx); path != "" || err == nil || files.verifications != 0 {
		t.Fatal("A disabled model reached the store.")
	}
	a.action(catalogToggle(owner, qwenModel, true))
	if path, err := a.catalog.verified(ctx, qwenModel); path != "" || err == nil || files.verifications != 0 {
		t.Fatal("An ordinary request accepted an idle cache.")
	}
	files.verifyErr = os.ErrNotExist
	if path, err := a.catalog.verifiedWhole(ctx); path != "" || err == nil || files.verifications != 1 || len(files.attempts) != 0 {
		t.Fatal("A missing checkpoint must fail offline.")
	}
	awaitCatalog(t, a, qwenModel, "idle")
	files.verifyErr = nil
	if path, err := a.catalog.verifiedWhole(ctx); path != qwenModel || err != nil || files.verifications != 2 {
		t.Fatal("A locally restored checkpoint did not verify.")
	}
	if item := awaitCatalog(t, a, qwenModel, "ready"); item.Done != item.Bytes || !item.FilesPresent {
		t.Fatal("Missing verified model size.")
	}
	files.verifyErr = os.ErrNotExist
	if path, err := a.catalog.verifiedWhole(ctx); path != "" || err == nil || files.verifications != 3 || len(files.attempts) != 0 {
		t.Fatal("A new order must recheck the files.")
	}
	if awaitCatalog(t, a, qwenModel, "failed").FilesPresent {
		t.Fatal("stale files after failed verification")
	}
}

func TestCatalogLocalPermission(t *testing.T) {
	owner := policyOwner(t)
	a, _ := catalogDesktop(t, owner)
	if newClusterCache(loadRecord(generate()), a.changed) != nil || a.catalog.allowed("") ||
		len(a.snapshot().ClusterModels) != 4 {
		t.Fatal("unexpected permissions at launch")
	}
	enable := catalogToggle(owner, qwenModel, true)
	wrong := enable
	wrong.Fingerprint = loadRecord(generate()).fingerprint
	a.action(wrong)
	a.action(catalogToggle(owner, "unknown", true))
	a.action(command{Op: "setClusterModel", Fingerprint: owner.fingerprint, CatalogID: qwenModel})
	a.accessError = "saving paused"
	a.action(enable)
	a.accessError = ""
	if a.catalog.allowed("") {
		t.Fatal("invalid desktop command changed model permissions")
	}

	bridge := sdkBridge{catalog: a.catalog, links: map[string]string{}}
	sdk := bridge.outbound(a.me, "", randomID())
	for _, c := range []command{enable, {Op: "snapshot", ModelEnabled: enable.ModelEnabled},
		{Op: "prepareClusterModel"}, {Op: "importClusterModel"}, {Op: "snapshot", ImportFolder: t.TempDir()},
		{Op: "cancelClusterModel"}, {Op: "removeClusterModel"}} {
		c.CatalogID, c.Fingerprint = qwenModel, owner.fingerprint
		if err := sdk.handle(t.Context(), query{command: c}, &reply{}); !errors.Is(err, errWorkload) {
			t.Fatal(c.Op, err)
		}
	}
	sdk.action(enable)
	if a.catalog.allowed("") || len(sdk.snapshot().ClusterModels) != 0 {
		t.Fatal("SDK gained desktop controls")
	}
	a.action(enable)
	if !a.catalog.allowed(qwenModel) || a.catalog.allowed(deepseekModel) || a.offer || a.browse || len(a.known) != 0 {
		t.Fatal("local model permission changed other scopes")
	}
	restore := func(d *identity) bool { return newClusterCache(d, a.changed).allowed(qwenModel) }
	if !restore(owner) {
		t.Fatal("local permission did not survive restart")
	}
	other := policyOwner(t)
	other.path = owner.path
	if restore(other) {
		t.Fatal("permission survived a change of identity")
	}

	path := a.catalog.permission(qwenModel)
	data, err := readSettings(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{string(data) + "\n", strings.Replace(string(data), qwenModel, deepseekModel, 1),
		strings.Replace(string(data), shapes[1].asset().Revision, shapes[2].asset().Revision, 1)} {
		if !replacePrivate(path, []byte(bad)) || restore(owner) {
			t.Fatal("unbound catalog permission")
		}
	}
	a.action(enable)
	a.accessError = "saving paused"
	a.action(catalogToggle(owner, qwenModel, false))
	if a.catalog.allowed("") || restore(owner) {
		t.Fatal("disabling failed during a settings error")
	}
	if _, err := os.Lstat(path); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("permission file survived revocation")
	}
}

func TestCatalogRequiresTrustAndLocalPermission(t *testing.T) {
	owner, pin := policyWithGrant(t, workload("allow", "blocks", "", 1, false))
	a, _ := catalogDesktop(t, owner)
	a.enabled["test"], a.offer, a.limit = true, true, expertMinMiB
	s := a.newSession(pin, "test", expertMinMiB, 60)
	defer s.cancel()
	s.Caller, s.Workload, s.wireTrust, s.RequestedUnlimited = "sdk", "catalog", true, true
	s.catalogApproved = true
	a.action(catalogToggle(owner, qwenModel, true))
	if _, ok := a.savedApprovalLocked(s); ok {
		t.Fatal("scoped pairing became trusted")
	}
	a.action(command{Op: "trust", Fingerprint: pin})
	s.catalogApproved = false
	if _, ok := a.savedApprovalLocked(s); ok {
		t.Fatal("missing catalog approval")
	}
	s.catalogApproved = true
	if c, ok := a.savedApprovalLocked(s); !ok || !c.Trust || !c.Cpu || !c.Gpu || !c.Model {
		t.Fatal("trusted request rejected")
	}
	s.State, s.Trusted, s.Unlimited, s.Automatic = "active", true, true, true
	a.in = s
	header := catalogHeader(t, cachePrepare, shapes[2])
	if _, err := a.catalogReply(s, header, 2); !errors.Is(err, errWorkload) {
		t.Fatal("model permission leaked to DeepSeek")
	}
	a.action(catalogToggle(owner, qwenModel, false))
	if a.in != nil || s.ctx.Err() == nil || !a.trustsLocked(pin) {
		t.Fatal("revocation must stop work but preserve computer trust")
	}
	if _, ok := a.savedApprovalLocked(s); ok {
		t.Fatal("prior trust substituted for local model permission")
	}
}

func TestCatalogCancelRetryAndRemove(t *testing.T) {
	owner := policyOwner(t)
	a, store := catalogDesktop(t, owner)
	c := a.catalog
	ctx := t.Context()
	id := deepseekModel
	op := func(name string) bool { return c.change(command{Op: name, CatalogID: id}) }
	if status, path := c.prepare(ctx, id); status != 0 || path != "" || op("prepareClusterModel") {
		t.Fatal("disabled model started")
	}
	a.action(catalogToggle(owner, id, true))
	if op("removeClusterModel") {
		t.Fatal("enabled model removed")
	}
	lease, cancel := context.WithCancel(ctx)
	defer cancel()
	if status, path := c.prepare(lease, id); status != 1 || path != "" {
		t.Fatal("missing preparation")
	}
	first := store.next(t)
	if first.id != id || op("prepareClusterModel") {
		t.Fatal("concurrent transfer")
	}
	if status, path := c.prepare(ctx, id); status != 1 || path != "" {
		t.Fatal("duplicate request was not coalesced")
	}
	total := awaitCatalog(t, a, id, "preparing").Bytes
	first.progress(8*MiB, total)
	first.progress(-1, total)
	first.progress(total+1, total)
	first.progress(1, total-1)
	if awaitCatalog(t, a, id, "preparing").Done != 8*MiB {
		t.Fatal("bad progress accepted")
	}
	cancel()
	if awaitCatalog(t, a, id, "failed").Done != 0 || first.ctx.Err() == nil {
		t.Fatal("lease cancellation left partial data")
	}
	if status, path := c.prepare(ctx, id); status != 0 || path != "" {
		t.Fatal("failed transfer restarted automatically")
	}
	if !op("prepareClusterModel") {
		t.Fatal("local retry rejected")
	}
	second := store.next(t)
	if !op("cancelClusterModel") {
		t.Fatal("cancel rejected")
	}
	awaitCatalog(t, a, id, "failed")
	if second.ctx.Err() == nil || op("cancelClusterModel") {
		t.Fatal("cancellation did not finish")
	}
	if !op("prepareClusterModel") {
		t.Fatal("second retry rejected")
	}
	store.next(t).finish <- nil
	if awaitCatalog(t, a, id, "ready").Done != total {
		t.Fatal("complete transfer missing")
	}
	if status, path := c.prepare(ctx, id); status != 2 || path != id {
		t.Fatal("cache unavailable")
	}
	if path, err := c.verified(ctx, id); err != nil || path != id || store.verifications != 1 {
		t.Fatal("missing offline revalidation")
	}
	store.verifyErr = os.ErrNotExist
	if path, err := c.verified(ctx, id); err == nil || path != "" {
		t.Fatal("invalid cached files used")
	}
	awaitCatalog(t, a, id, "failed")
	a.action(catalogToggle(owner, id, false))
	if !op("removeClusterModel") {
		t.Fatal("disabled model removal rejected")
	}
	awaitCatalog(t, a, id, "idle")
	if len(store.removed) != 1 || <-store.removed != id || len(store.attempts) != 0 {
		t.Fatal("unexpected file operations")
	}
}

func catalogHeader(t *testing.T, op byte, m modelShape) []byte {
	t.Helper()
	pin, err := hex.DecodeString(m.asset().Revision)
	if err != nil || len(pin) != 20 {
		t.Fatal("missing catalog revision")
	}
	return append([]byte{op, m.code}, pin...)
}

func TestCatalogFrames(t *testing.T) {
	for _, m := range []modelShape{shapes[1], shapes[2]} {
		t.Run(m.id, func(t *testing.T) {
			empty := expertBank{}
			reject := func(bank expertBank, work string, frames ...[]byte) {
				t.Helper()
				for i, frame := range frames {
					if next, n, err := bank.plan(work, frame); err == nil || n != 0 || next != bank {
						t.Fatalf("invalid frame %d changed the bank", i)
					}
				}
			}
			prep := catalogHeader(t, cachePrepare, m)
			if next, n, err := empty.plan("catalog", prep); err != nil || next != empty || n != 2 {
				t.Fatal("prepare must not reserve weights")
			}
			unknown, wrong := bytes.Clone(prep), bytes.Clone(prep)
			unknown[1] = 0
			wrong[2] ^= 1
			reject(empty, "catalog", nil, unknown, wrong, prep[:cacheHeader-1], append(bytes.Clone(prep), 0), []byte{1, 2}, []byte{5, 1})
			reject(empty, "qwen", prep)
			reject(empty, "stage", prep)
			load := func(coords ...byte) []byte { return append(catalogHeader(t, cacheLoad, m), coords...) }
			layer := byte(m.first)
			reject(empty, "catalog", load(), load(layer), load(layer, 0, layer, 0), load(byte(m.layers), 0), load(layer, byte(m.experts)))
			if m.id == deepseekModel {
				reject(empty, "catalog", load(0, 0))
			}
			coords := make([]byte, 0, 2*m.experts)
			for i := 0; i < m.experts; i++ {
				coords = append(coords, layer, byte(i))
			}
			reject(empty, "catalog", load(append(coords, layer+1, 0)...))
			bank, n, err := empty.plan("catalog", load(coords...))
			if err != nil || n != 1 || bank.catalog != m.code || bank.slots != m.experts || bank.size != m.experts*m.rowBytes() || bank.remaining != 0 || bank.size > expertMinMiB*MiB {
				t.Fatal("invalid catalog accounting")
			}
			rows := func(indices ...byte) []byte {
				return append(append([]byte{cacheRows, byte(len(indices))}, indices...), make([]byte, 4096)...)
			}
			ids := make([]byte, m.top+1)
			for i := range ids {
				ids[i] = byte(i)
			}
			valid := rows(ids[:m.top]...)
			reject(empty, "catalog", valid)
			reject(bank, "catalog", prep, load(layer, 0), rows(), rows(0, 0), rows(byte(m.experts)), rows(ids...), valid[:len(valid)-1], append(bytes.Clone(valid), 0))
			reject(bank, "qwen", valid)
			if next, n, err := bank.plan("catalog", valid); err != nil || next != bank || n != 1+4096*m.top {
				t.Fatal("bad raw expert response shape")
			}
			last := load(byte(m.layers-1), byte(m.experts-1))
			small, _, err := empty.plan("catalog", last)
			if err != nil || small.slots != 1 {
				t.Fatal("last valid expert rejected")
			}
			reject(small, "catalog", rows(1))
			for _, op := range []byte{3, expertTimed} {
				frame := append([]byte{op, 1}, make([]byte, 4096+3*m.top)...)
				reject(small, "catalog", frame)
				if _, _, err := bank.plan("catalog", frame); (err == nil) != (m.id == qwenModel) {
					t.Fatal("weighted evaluation must require a full Qwen3 bank")
				}
			}
			if next, n, err := bank.plan("catalog", []byte{4}); err != nil || next != empty || n != 1 {
				t.Fatal("release retained a reservation")
			}
		})
	}
}

func TestCatalogSDKRevalidatesBeforeReturningLocalPath(t *testing.T) {
	owner := policyOwner(t)
	a, store := catalogDesktop(t, owner)
	a.action(catalogToggle(owner, qwenModel, true))
	pin := loadRecord(generate()).fingerprint
	bridge := sdkBridge{catalog: a.catalog, links: map[string]string{}, pins: map[string]bool{pin: false}}
	sdk := bridge.outbound(a.me, "", randomID())
	lease := sdk.newSession(pin, "test", expertMinMiB, 60)
	defer lease.cancel()
	lease.State, lease.Workload, lease.Caller = "active", "catalog", "sdk"
	lease.wireTrust, lease.RequestedUnlimited = true, true
	sdk.out = []*session{lease}
	request := func(id string) (reply, error) {
		var response reply
		err := sdk.handle(t.Context(), query{command: command{Op: "prepareLocalModel", Id: lease.Id, CatalogID: id}}, &response)
		return response, err
	}
	denied := func(id string) {
		t.Helper()
		if r, err := request(id); err == nil || r.ModelPath != "" || len(store.attempts) != 0 {
			t.Fatal("unexpected SDK model access")
		}
	}
	denied(qwenModel)
	lease.Trusted = true
	denied(qwenModel)
	lease.Unlimited = true
	lease.Used = 1
	denied(qwenModel)
	lease.Used = 0
	denied("")
	denied(deepseekModel)
	if r, err := request(qwenModel); err != nil || r.ModelStatus != 1 || r.ModelPath != "" {
		t.Fatal("expected pending status", err)
	}
	store.next(t).finish <- nil
	awaitCatalog(t, a, qwenModel, "ready")
	if r, err := request(qwenModel); err != nil || r.ModelStatus != 2 || r.ModelPath != qwenModel || store.verifications != 1 {
		t.Fatal("expected a verified local directory", err)
	}
	store.verifyErr = os.ErrNotExist
	denied(qwenModel)
	awaitCatalog(t, a, qwenModel, "failed")
	if store.verifications != 2 {
		t.Fatal("SDK reused a stale path")
	}
}

type overlappingVerification struct {
	entered chan chan string
}

func (f overlappingVerification) Prepare(ctx context.Context, id string, download bool, _ func(int64, int64)) (string, error) {
	if download {
		return "", errWorkload
	}
	done := make(chan string, 1)
	select {
	case f.entered <- done:
	case <-ctx.Done():
		return "", ctx.Err()
	}
	select {
	case path := <-done:
		return path, nil
	case <-ctx.Done():
		return "", ctx.Err()
	}
}
func (f overlappingVerification) Remove(string) error { return errWorkload }

func TestOverlappingLocalVerification(t *testing.T) {
	for _, test := range []string{"same", "moved", "revoked", "cancelled"} {
		t.Run(test, func(t *testing.T) {
			a, _ := catalogDesktop(t, policyOwner(t))
			c := a.catalog
			m := largeModels[vulkanModelCode]
			if !c.change(catalogToggle(a.me, m.id, true)) {
				t.Fatal("cannot enable model")
			}
			store := overlappingVerification{make(chan chan string, 2)}
			c.store = store
			ctx, stop := context.WithTimeout(t.Context(), 5*time.Second)
			defer stop()
			check := func() (<-chan error, chan string) {
				out := make(chan error, 1)
				go func() { _, err := c.verifyInstalled(ctx, m.id, true); out <- err }()
				select {
				case gate := <-store.entered:
					return out, gate
				case <-ctx.Done():
					t.Fatal("verification did not start")
					return nil, nil
				}
			}
			first, start := check()
			second, finish := check()
			start <- "verified"
			if err := <-first; err != nil {
				t.Fatal(err)
			}
			path := "verified"
			switch test {
			case "moved":
				path = "other"
			case "revoked":
				if !c.change(catalogToggle(a.me, m.id, false)) {
					t.Fatal("could not revoke")
				}
			case "cancelled":
				stop()
			}
			finish <- path
			if err := <-second; (err == nil) != (test == "same") {
				t.Fatal("wrong verification result", err)
			}
		})
	}
}
