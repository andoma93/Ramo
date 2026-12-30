package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"
)

func TestVulkanModelPermission(t *testing.T) {
	owner := policyOwner(t)
	id := largeModels[vulkanModelCode].id
	mac := newClusterCache(owner, func() {})
	grant := catalogToggle(owner, id, true)
	if !mac.change(grant) {
		t.Fatal("could not save model permission")
	}
	cache := newDesktopCache(owner, func() {}, true)
	if list := cache.view(); len(list) != 1 || list[0].ID != id || list[0].Enabled {
		t.Fatal("previous model approval became a GPU approval")
	}
	if cache.change(grant) || cache.allowed("") {
		t.Fatal("enabled GPU without explicit permission")
	}
	grant.Gpu = true
	if !cache.change(grant) || !newDesktopCache(owner, func() {}, true).allowed(id) || newClusterCache(owner, func() {}).allowed(id) {
		t.Fatal("GPU opt-in not bound to the correct backend")
	}
	if !cache.change(catalogToggle(owner, id, false)) || newDesktopCache(owner, func() {}, true).allowed(id) {
		t.Fatal("model survived revocation")
	}
}

func TestVulkanProtocol(t *testing.T) {
	m := largeModels[vulkanModelCode]
	if !m.validPreparation(vulkanReadyStatus) || largeModels[3].validPreparation(vulkanReadyStatus) ||
		m.validPreparation(0) || m.validPreparation(4) || !m.validPreparation(1) || !m.validPreparation(2) {
		t.Fatal("incorrect readiness negotiation")
	}
	s := &session{vulkan: true, catalogApproved: true, sessionView: sessionView{
		Caller: "sdk", Trusted: true, Unlimited: true, Mib: largeBudgetMiB, Workload: "catalog",
	}}
	if !s.pendingVulkan() || !s.validVulkanOperation(m.header(0, 0, 0)) || !s.validVulkanOperation(m.header(1, 23, 1)) {
		t.Fatal("expected an empty provider to accept preparation and initialization")
	}
	for _, frame := range [][]byte{nil, {wholeOp}, {cachePrepare}, m.header(1, 22, 0), m.header(2, 23, 0), largeModels[3].header(0, 0, 0)} {
		if s.validVulkanOperation(frame) {
			t.Fatal("accepted a different workload, split or an uninitialized row")
		}
	}
	s.compute = &engine{}
	if s.pendingVulkan() || s.validVulkanOperation(m.header(1, 23, 0)) || !s.validVulkanOperation(m.header(2, 23, 0)) {
		t.Fatal("incorrect worker state")
	}
}

// Re-executed test child. Verify mode, framing and inherited read-only
// shards with synthetic bytes. This fixture has no GPU or checkpoint.
func vulkanFixture() int {
	if len(os.Args) != 2 || len(os.Environ()) != 1 || os.Getenv("MESA_SHADER_CACHE_DISABLE") != "true" {
		return 2
	}
	if os.Args[1] == "--probe" {
		os.Stdout.WriteString("RAMO_VULKAN_OK\n")
		return 0
	}
	agentMode := os.Args[1] == "--agent-model"
	if !agentMode && os.Args[1] != "--large-stage" {
		return 2
	}
	for i := 0; i < 4; i++ {
		f := os.NewFile(uintptr(3+i), "shard")
		var value [1]byte
		if _, err := io.ReadFull(f, value[:]); err != nil || value[0] != byte(i) {
			return 3
		}
		if _, err := f.Write(value[:]); err == nil {
			return 3
		}
		f.Close()
	}
	var position, skip uint16
	for frame := 0; ; frame++ {
		var n uint32
		if err := binary.Read(os.Stdin, binary.LittleEndian, &n); err != nil {
			return 0
		}
		if n > stageRowBytes {
			return 4
		}
		data := make([]byte, n)
		if _, err := io.ReadFull(os.Stdin, data); err != nil {
			return 4
		}
		reply := []byte{1}
		if frame == 0 {
			want := []byte{4, 23, 27, 0, 2}
			if agentMode {
				want[1] = 0
			}
			if (n != 5 && n != 7) || !bytes.Equal(data[:5], want) {
				return 5
			}
			if n == 7 {
				skip = binary.LittleEndian.Uint16(data[5:])
				if skip == 0 || skip >= maxPrompt {
					return 5
				}
			}
			if !agentMode && skip != 1 {
				return 5
			}
		} else if agentMode && n == 3 {
			skip = binary.LittleEndian.Uint16(data[1:])
			if data[0] != 0x52 || skip >= maxPrompt || skip+maxAnswer > largeContext {
				return 5
			}
			position = 0
		} else {
			if agentMode && n != 4 || !agentMode && n != stageRowBytes || position >= skip+maxAnswer {
				return 6
			}
			token := uint32(42)
			if position < skip {
				token = ^uint32(0)
			}
			position++
			reply = binary.LittleEndian.AppendUint32(reply, token)
		}
		if _, err := os.Stdout.Write(append(binary.LittleEndian.AppendUint32(nil, uint32(len(reply))), reply...)); err != nil {
			return 7
		}
	}
}

type vulkanFiles string

func (d vulkanFiles) Prepare(_ context.Context, id string, _ bool, _ func(int64, int64)) (string, error) {
	if id != largeModels[vulkanModelCode].id {
		return "", errWorkload
	}
	return string(d), nil
}
func (d vulkanFiles) OpenVerified(_ context.Context, id, name string) (*os.File, error) {
	if id != largeModels[vulkanModelCode].id || filepath.Base(name) != name {
		return nil, errWorkload
	}
	return os.Open(filepath.Join(string(d), name))
}
func (d vulkanFiles) Remove(string) error { return errWorkload }

func vulkanTestProvider(t *testing.T) (*agent, *agent, route) {
	t.Helper()
	if runtime.GOOS != "linux" || runtime.GOARCH != "amd64" {
		t.Skip("Linux x64 provider only")
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "ramo-agent")
	helper := filepath.Join(dir, "ramo-vulkan")
	test, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	if os.WriteFile(path, nil, 0700) != nil || os.Symlink(test, helper) != nil || bundledVulkan(path) != "" {
		t.Fatal("accepted a symlink instead of a bundled worker")
	}
	bin, err := os.ReadFile(test)
	if err != nil || os.Remove(helper) != nil || os.WriteFile(helper, bin, 0700) != nil || bundledVulkan(path) != helper {
		t.Fatal("unable to install local fixture")
	}
	m := largeModels[vulkanModelCode]
	index := 0
	for _, f := range (modelShape{id: m.id}).asset().Files {
		if filepath.Ext(f.Name) == ".safetensors" {
			if err := os.WriteFile(filepath.Join(dir, f.Name), []byte{byte(index)}, 0600); err != nil {
				t.Fatal(err)
			}
			index++
		}
	}
	if index != 4 {
		t.Fatal("unexpected checkpoint layout")
	}
	return newVulkanPair(t, path, vulkanFiles(dir))
}

func TestLinuxVulkanAgent(t *testing.T) {
	a, b, r := vulkanTestProvider(t)
	ctx, stop := context.WithTimeout(t.Context(), 20*time.Second)
	defer stop()
	s, problem := a.largeSession(ctx, []route{r})
	if s == nil {
		t.Fatalf("no Vulkan grant: %s (%s)", problem, b.snapshot().Notice)
	}
	m := largeModels[vulkanModelCode]
	// Opening the full model must verify the installed files without a prepare call.
	if _, err := a.expertCall(s, m.header(agentInit, 0, 1)); err != nil {
		t.Fatal(err)
	}
	body := binary.LittleEndian.AppendUint32(m.header(agentSubmit, 2, 2), 1)
	body = binary.LittleEndian.AppendUint32(body, 2)
	if _, err := a.expertCall(s, body); err != nil {
		t.Fatal(err)
	}
	if _, err := a.expertCall(s, body); !errors.Is(err, errProtocol) {
		t.Fatal("second prompt accepted")
	}
	reply, err := a.expertCall(s, m.header(agentCollect, 0, 0))
	if err != nil || len(reply) != agentReplySize || reply[1] != 2 || binary.LittleEndian.Uint32(reply[18:]) != 42 || binary.LittleEndian.Uint32(reply[22:]) != 42 {
		t.Fatal("wrong full-model result", err)
	}
	b.action(catalogToggle(b.me, m.id, false))
	waitFor(t, a, func(v screen) bool { return len(v.Outgoings) == 0 })
}

func TestLinuxVulkanGrant(t *testing.T) {
	m := largeModels[vulkanModelCode]
	a, b, r := vulkanTestProvider(t)
	ctx, stop := context.WithTimeout(t.Context(), 20*time.Second)
	defer stop()
	s, problem := a.largeSession(ctx, []route{r})
	if s == nil {
		t.Fatalf("no Vulkan grant: %s (%s)", problem, b.snapshot().Notice)
	}
	call := func(frame, want []byte) {
		t.Helper()
		got, err := a.expertCall(s, frame)
		if err != nil || !bytes.Equal(got, want) {
			t.Fatalf("reply %x want %x error %v", got, want, err)
		}
	}
	call(m.header(0, 0, 0), []byte{1, 1})
	awaitCatalog(t, b, m.id, "ready")
	call(m.header(0, 0, 0), []byte{1, vulkanReadyStatus})
	b.mu.Lock()
	pending := b.in.pendingVulkan()
	b.mu.Unlock()
	if !pending {
		t.Fatal("loaded a worker during verification")
	}
	call(m.header(1, vulkanSplit, 1), []byte{1})
	call(append(m.header(2, vulkanSplit, 0), make([]byte, stageRowBytes)...), []byte{1, 255, 255, 255, 255})
	call(append(m.header(2, vulkanSplit, 1), make([]byte, stageRowBytes)...), []byte{1, 42, 0, 0, 0})
	if _, err := a.expertCall(s, m.header(1, vulkanSplit, 1)); !errors.Is(err, errProtocol) {
		t.Fatal("accepted a second initialization")
	}
	b.mu.Lock()
	worker := b.in.compute
	b.mu.Unlock()
	b.action(catalogToggle(b.me, m.id, false))
	select {
	case <-worker.done:
	case <-ctx.Done():
		t.Fatal("worker survived revocation")
	}
	waitFor(t, a, func(v screen) bool { return len(v.Outgoings) == 0 })
}

func newVulkanPair(t *testing.T, path string, files largeTestStore) (*agent, *agent, route) {
	t.Helper()
	m := largeModels[vulkanModelCode]
	owner, user := policyOwner(t), policyOwner(t)
	db := owner.peers()
	db[user.fingerprint] = false
	owner.access[user.fingerprint] = trustedRule()
	if !owner.save(db) {
		t.Fatal("could not save isolated trust")
	}
	b := settingsDesktop(owner)
	b.catalog = newDesktopCache(b.me, b.changed, true)
	b.catalog.store = files
	b.initVulkan(path)
	snap := waitFor(t, b, func(v screen) bool { return v.Vulkan != "checking" })
	if snap.Vulkan != "ready" || len(snap.ClusterModels) != 1 {
		t.Fatal("provider check failed")
	}
	b.limit = largeBudgetMiB
	if b.supportsExpertsLocked("catalog", largeBudgetMiB) {
		t.Fatal("trusted peer received GPU access before local opt-in")
	}
	enable := catalogToggle(owner, m.id, true)
	enable.Gpu = true
	b.action(enable)
	if !b.supportsExpertsLocked("catalog", largeBudgetMiB) || b.supportsExpertsLocked("stage", largeBudgetMiB) || b.supportsExpertsLocked("catalog", 256) {
		t.Fatal("unexpected provider eligibility")
	}
	if _, fixture := files.(vulkanFiles); fixture && b.hardware.AvailableMiB < largeBudgetMiB+wholeReserveMiB(b.hardware.TotalMiB)+128 {
		t.Skip("not enough headroom for a 2 GiB test reservation")
	}
	local := newClusterCache(user, func() {})
	if !local.change(catalogToggle(user, m.id, true)) {
		t.Fatal("local model not enabled")
	}
	bridge := sdkBridge{catalog: local, links: map[string]string{}, pins: map[string]bool{owner.fingerprint: false}}
	a := bridge.outbound(user, "", randomID())
	t.Cleanup(func() { a.action(command{Op: "reset"}); b.action(command{Op: "reset"}) })
	r := provide(t, b)
	return a, b, r
}
