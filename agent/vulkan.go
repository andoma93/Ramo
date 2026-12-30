package main

import (
	"bytes"
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"time"

	"github.com/andoma93/Ramo/agent/modelstore"
)

// Only the trusted catalog protocol can use this fixed provider. The
// discovery OS is a hint, never a capability or an authorization.
const (
	vulkanReadyStatus byte = 3 // Phase 0 of largeOp, only after verification.
	vulkanModelCode   byte = 4
	vulkanSplit       byte = 23
)

func validVulkanHelper(path string) bool {
	if runtime.GOOS != "linux" || runtime.GOARCH != "amd64" || !filepath.IsAbs(path) ||
		filepath.Clean(path) != path || filepath.Base(path) != "ramo-vulkan" {
		return false
	}
	target, err := filepath.EvalSymlinks(path)
	if err != nil || target != path {
		return false
	}
	info, err := os.Lstat(path)
	return err == nil && info.Mode().IsRegular() && info.Mode().Perm()&0111 != 0 && info.Mode().Perm()&0022 == 0
}

func bundledVulkan(agentPath string) string {
	if !filepath.IsAbs(agentPath) || filepath.Clean(agentPath) != agentPath || filepath.Base(agentPath) != "ramo-agent" {
		return ""
	}
	info, err := os.Lstat(agentPath)
	if err != nil || !info.Mode().IsRegular() {
		return ""
	}
	path := filepath.Join(filepath.Dir(agentPath), "ramo-vulkan")
	if !validVulkanHelper(path) {
		return ""
	}
	return path
}

func vulkanCommand(ctx context.Context, helper, mode string) *exec.Cmd {
	cmd := exec.CommandContext(ctx, helper, mode)
	cmd.Dir = "/"
	// Do not inherit PyInstaller's libraries or any driver/layer overrides.
	cmd.Env = []string{"MESA_SHADER_CACHE_DISABLE=true"}
	return cmd
}

// A session can close before its child exits. Hold the single physical
// GPU slot across grants and idle periods until cmd.Wait has returned.
func (a *agent) claimVulkan(ctx context.Context) (func(), error) {
	a.mu.Lock()
	if a.vulkanSlot == nil {
		a.vulkanSlot = make(chan struct{}, 1)
	}
	slot := a.vulkanSlot
	a.mu.Unlock()
	select {
	case slot <- struct{}{}:
		return func() { <-slot }, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-time.After(5 * time.Second):
		return nil, errUnavailable
	}
}

// Keep diagnostics local and require the helper's numeric check, not a
// display adapter label. There is no software rendering fallback on a grant.
func probeVulkan(parent context.Context, helper string, packed bool) bool {
	if !validVulkanHelper(helper) {
		return false
	}
	mode := "--probe"
	if packed {
		mode = "--probe-q4"
	}
	ctx, stop := context.WithTimeout(parent, 15*time.Second)
	defer stop()
	cmd := vulkanCommand(ctx, helper, mode)
	output, err := cmd.Output()
	return err == nil && (bytes.Equal(output, []byte("RAMO_VULKAN_OK")) || bytes.Equal(output, []byte("RAMO_VULKAN_OK\n")))
}

// Called once before the desktop starts listening. The helper is an
// immutable sibling of the desktop agent, never selected by a peer.
func (a *agent) initVulkan(path string) {
	if runtime.GOOS != "linux" || runtime.GOARCH != "amd64" || a.caller != "desktop" || a.catalog == nil {
		return
	}
	a.vulkan = bundledVulkan(path)
	a.vulkanStatus = "unavailable"
	if a.vulkan == "" {
		return
	}
	a.vulkanStatus = "checking"
	go func() {
		ok := probeVulkan(context.Background(), a.vulkan, false)
		a.mu.Lock()
		defer a.mu.Unlock()
		a.vulkanStatus = "unavailable"
		if ok {
			a.vulkanStatus = "ready"
			a.prepareRoutedLocked()
		}
		a.changed()
	}()
}

func (a *agent) vulkanReadyLocked() bool {
	return a.caller == "desktop" && a.vulkanStatus == "ready" && validVulkanHelper(a.vulkan) &&
		a.catalog != nil && a.catalog.vulkanOnly && a.catalog.allowed(largeModels[vulkanModelCode].id)
}

func (a *agent) supportsExpertsLocked(work string, mib int) bool {
	return validExpertHelper(a.expert) || work == "catalog" && mib == largeBudgetMiB && a.vulkanReadyLocked()
}

// An approved Vulkan lease starts without a worker. It may attach only
// to prepare a checkpoint or start a fixed suffix or full model. Each step
// requires a successfully initialized worker and an exact bank match.
func (s *session) pendingVulkan() bool {
	return s.vulkan && s.Workload == "catalog" && s.catalogApproved && s.Trusted && s.Unlimited &&
		s.Mib == largeBudgetMiB && s.Caller == "sdk" && s.bank == (expertBank{}) && s.compute == nil
}

func (s *session) validVulkanOperation(body []byte) bool {
	if len(body) < largeHeader || body[0] != largeOp || body[1] != vulkanModelCode {
		return false
	}
	switch body[22] {
	case 0:
		return s.pendingVulkan()
	case 1:
		return s.pendingVulkan() && body[23] == vulkanSplit
	case batchInit:
		return s.pendingVulkan() && s.Automatic
	case batchStep, batchFinish:
		return s.compute != nil && s.bank.continuous.mode != 0 && s.Automatic
	case agentInit:
		return s.pendingVulkan() && body[23] == 0
	case agentSubmit, agentCollect:
		return s.compute != nil && s.bank.largeCode == vulkanModelCode && s.bank.largeSplit == 0
	case 2:
		return s.compute != nil && body[23] == vulkanSplit
	}
	return false
}

func (a *agent) routedEnabledLocked() bool {
	if a.vulkan != "" {
		return a.vulkanReadyLocked()
	}
	return a.caller == "desktop" && validExpertHelper(a.expert) && a.catalog.allowed(largeModels[vulkanModelCode].id)
}

// Verify once in the background when the operator opts in to both the
// local conversion and DeepSeek. A missing or invalid file never blocks
// BF16 inference and cannot trigger repeated verification from the network.
func (a *agent) prepareRoutedLocked() {
	if !a.routedEnabledLocked() {
		if a.q4Cancel != nil {
			a.q4Cancel()
		}
		a.q4, a.q4Loading, a.q4Cancel = nil, nil, nil
		return
	}
	dir := os.Getenv("RAMO_DEEPSEEK_Q4_DIR")
	if a.q4 != nil || a.q4Loading != nil || !filepath.IsAbs(dir) || filepath.Clean(dir) != dir {
		return
	}
	store := modelstore.New(dir)
	ctx, stop := context.WithTimeout(context.Background(), 5*time.Minute)
	a.q4Loading, a.q4Cancel = store, stop
	go func() {
		defer stop()
		// Check the optional packed shader independently. A BF16-only driver
		// must stay eligible for the original model and skip the file scan.
		ready := a.vulkan == ""
		if !ready {
			if release, err := a.claimVulkan(ctx); err == nil {
				ready = probeVulkan(ctx, a.vulkan, true)
				release()
			}
		}
		// On an opted-in host, check existing files before a first task arrives.
		// Keep the derived weights last so their pages are most recently used.
		if ready {
			for _, slot := range a.catalog.view() {
				if slot.ID == largeModels[vulkanModelCode].id && slot.Enabled && slot.FilesPresent && slot.State == "idle" {
					_, _ = a.catalog.verifyInstalled(ctx, slot.ID, true)
				}
			}
		}
		if ready {
			f, err := store.OpenRoutedQ4(ctx)
			ready = err == nil
			if ready {
				f.Close()
			}
		}
		a.mu.Lock()
		defer a.mu.Unlock()
		if a.q4Loading != store {
			return
		}
		a.q4Loading, a.q4Cancel = nil, nil
		if ready && ctx.Err() == nil && a.routedEnabledLocked() {
			a.q4 = store
			a.changed()
		}
	}()
}
