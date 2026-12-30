package main

import (
	"context"
	"encoding/binary"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/andoma93/Ramo/agent/modelstore"
)

// Use a fresh TLS grant and data connection for every prompt. Only the
// provider can observe whether the private Vulkan process survived.
func vulkanAgentRequest(t *testing.T, ctx context.Context, a, b *agent, r route, prompt, want []uint32) *modelUse {
	t.Helper()
	m := largeModels[vulkanModelCode]
	start := time.Now()
	s, problem := a.largeSession(ctx, []route{r})
	if s == nil {
		t.Fatalf("no Vulkan grant: %s (%s)", problem, b.snapshot().Notice)
	}
	if _, err := a.expertCall(s, m.header(agentInit, 0, uint16(len(prompt)-1))); err != nil {
		t.Fatal("opening the Vulkan model:", err)
	}
	setup := time.Since(start)
	b.mu.Lock()
	var use *modelUse
	if incoming := b.in; b.live(incoming) && incoming.Trusted && incoming.Automatic && incoming.vulkan {
		use = incoming.modelUses[0]
	}
	b.mu.Unlock()
	if use == nil || use.key.pin != a.me.fingerprint || use.key.model != m || use.key.first != 0 || use.key.end != m.layers {
		t.Fatal("expected a full model bound to this requester")
	}
	body := m.header(agentSubmit, byte(len(want)), uint16(len(prompt)))
	for _, id := range prompt {
		body = binary.LittleEndian.AppendUint32(body, id)
	}
	if _, err := a.expertCall(s, body); err != nil {
		t.Fatal("submitting the prompt:", err)
	}
	var reply []byte
	for {
		if ctx.Err() != nil {
			t.Fatal(ctx.Err())
		}
		var err error
		reply, err = a.expertCall(s, m.header(agentCollect, 0, 0))
		if err != nil || len(reply) != agentReplySize {
			t.Fatal("collecting the answer:", err)
		}
		if reply[1] != 0 {
			break
		}
	}
	wall := time.Since(start)
	// Close immediately, as a real requester does. Do not wait for an
	// internal reset before relinquishing the network grant.
	a.action(command{Op: "close", Id: s.Id})
	if int(reply[1]) != len(want) {
		t.Fatalf("got %d tokens, want %d", reply[1], len(want))
	}
	for i, id := range want {
		if binary.LittleEndian.Uint32(reply[18+4*i:]) != id {
			t.Fatalf("Vulkan prediction %d differs from the reference", i)
		}
	}
	first := time.Duration(binary.BigEndian.Uint64(reply[2:]))
	total := time.Duration(binary.BigEndian.Uint64(reply[10:]))
	if first <= 0 || total <= first || total > wall {
		t.Fatal("invalid provider timings")
	}
	if _, synthetic := b.catalog.store.(vulkanFiles); !synthetic {
		t.Logf("reused=%t input=%d matched=%d grant_and_init=%s provider_first=%s provider_total=%s decode=%.3f tokens/s loopback_total=%s",
			use.reused, len(prompt), len(want), setup, first, total, float64(len(want)-1)/(total-first).Seconds(), wall)
	}

	waitFor(t, a, func(v screen) bool { return len(v.Outgoings) == 0 })
	waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
	b.mu.Lock()
	var idle *idleModel
	if len(b.idle) == 1 {
		idle = b.idle[0]
	}
	b.mu.Unlock()
	if s.ctx.Err() == nil || use.ctx.Err() == nil {
		t.Fatal("grant still active after both peers disconnected")
	}
	if idle == nil || idle.modelProcess != use.modelProcess {
		t.Fatalf("completed worker was not parked after client close (reused=%t)", use.reused)
	}
	select {
	case <-idle.ready:
	case <-idle.done:
		t.Fatal("idle worker exited during reset")
	case <-time.After(5 * time.Second):
		t.Fatal("the idle worker did not acknowledge reset")
	}
	b.mu.Lock()
	parked := len(b.idle) == 1 && b.idle[0] == idle && b.in == nil
	b.mu.Unlock()
	if !parked {
		t.Fatal("worker was not reusable after reset")
	}
	return use
}

func checkVulkanReuse(t *testing.T, first, second *modelUse) {
	t.Helper()
	if first.reused || !second.reused || first == second || first.ctx == second.ctx ||
		first.modelProcess != second.modelProcess || first.process != second.process {
		t.Fatal("the new grant must reuse the process with a fresh request context")
	}
}

func stopIdleVulkan(t *testing.T, b *agent, use *modelUse, revoke command) {
	t.Helper()
	b.action(revoke)
	b.mu.Lock()
	retained := len(b.idle) != 0 || b.in != nil
	b.mu.Unlock()
	if retained {
		t.Fatal("provider retained a grant or cached worker after revocation")
	}
	select {
	case <-use.done:
	case <-time.After(5 * time.Second):
		t.Fatal("idle process survived revocation")
	}
}

func TestLinuxVulkanWarmAgent(t *testing.T) {
	for _, reason := range []string{"trust", "model"} {
		t.Run(reason, func(t *testing.T) {
			a, b, r := vulkanTestProvider(t)
			ctx, stop := context.WithTimeout(t.Context(), 30*time.Second)
			defer stop()
			want := []uint32{42, 42}
			first := vulkanAgentRequest(t, ctx, a, b, r, []uint32{1, 2}, want)
			// A different prompt length requires a new skip count on the same pipe.
			second := vulkanAgentRequest(t, ctx, a, b, r, []uint32{7, 8, 9}, want)
			checkVulkanReuse(t, first, second)
			revoke := command{Op: "revokeAccess", Fingerprint: a.me.fingerprint}
			if reason == "model" {
				revoke = catalogToggle(b.me, second.key.model.id, false)
			}
			stopIdleVulkan(t, b, second, revoke)
		})
	}
}

// Submitting a second request and disconnecting without collecting it must
// retire the previously warm process, even if it already computed the answer.
func TestLinuxVulkanAbandonedAgent(t *testing.T) {
	a, b, r := vulkanTestProvider(t)
	ctx, stop := context.WithTimeout(t.Context(), 30*time.Second)
	defer stop()
	first := vulkanAgentRequest(t, ctx, a, b, r, []uint32{1, 2}, []uint32{42, 42})
	s, problem := a.largeSession(ctx, []route{r})
	if s == nil {
		t.Fatal(problem)
	}
	m := largeModels[vulkanModelCode]
	if _, err := a.expertCall(s, m.header(agentInit, 0, 0)); err != nil {
		t.Fatal(err)
	}
	b.mu.Lock()
	reused := b.in != nil && b.in.compute == first.engine
	b.mu.Unlock()
	if !reused {
		t.Fatal("expected to resume the same worker")
	}
	body := binary.LittleEndian.AppendUint32(m.header(agentSubmit, 1, 1), 7)
	if _, err := a.expertCall(s, body); err != nil {
		t.Fatal(err)
	}
	a.action(command{Op: "close", Id: s.Id})
	waitFor(t, b, func(v screen) bool { return v.Incoming == nil })
	select {
	case <-first.done:
	case <-time.After(5 * time.Second):
		t.Fatal("worker survived an abandoned request")
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if len(b.idle) != 0 {
		t.Fatal("abandoned request left an idle entry")
	}
}

// Optional hardware regression using the first public prompt from
// linux-vulkan/verify-agent.py. All identities and permissions are temporary.
func TestVulkanOfflineWarmAgent(t *testing.T) {
	dir, root := os.Getenv("RAMO_TEST_VULKAN_DIR"), os.Getenv("RAMO_TEST_CLUSTER_ROOT")
	if runtime.GOOS != "linux" || runtime.GOARCH != "amd64" || dir == "" || root == "" {
		t.Skip("Select a local Linux amd64 Vulkan build and an installed DeepSeek checkpoint.")
	}
	if !filepath.IsAbs(dir) || !filepath.IsAbs(root) {
		t.Fatal("Expected absolute paths for the release directory and cluster root.")
	}
	ctx, stop := context.WithTimeout(t.Context(), 12*time.Minute)
	defer stop()
	m := largeModels[vulkanModelCode]
	files := offlineCatalogStore{modelstore.New(root)}
	start := time.Now()
	if _, err := files.Prepare(ctx, m.id, false, nil); err != nil {
		t.Fatal("Offline model verification failed.")
	}
	t.Logf("Verified checkpoint in %s", time.Since(start))
	a, b, r := newVulkanPair(t, filepath.Join(dir, "ramo-agent"), files)
	prompt := []uint32{100000, 5726, 25, 37727, 185, 185, 77398, 25}
	want := []uint32{37727, 0, 1724, 481}
	first := vulkanAgentRequest(t, ctx, a, b, r, prompt, want)
	second := vulkanAgentRequest(t, ctx, a, b, r, prompt, want)
	checkVulkanReuse(t, first, second)
	stopIdleVulkan(t, b, second, catalogToggle(b.me, m.id, false))
}
