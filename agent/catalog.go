package main

import (
	"context"
	"os"
	"path/filepath"
	"sync"

	"github.com/andoma93/Ramo/agent/modelstore"
)

// The catalog is built into the agent. Neither a peer nor an SDK client can
// choose a URL, a path, executable code or a new revision. Computer trust and
// this additional local opt-in are independent and both are required.
const (
	qwenModel     = "qwen3-30b-a3b-4bit"
	deepseekModel = "deepseek-v2-lite-chat-4bit"
)

type clusterModel struct {
	ID           string `json:"id"`
	Bytes        int64  `json:"bytes"`
	Enabled      bool   `json:"enabled"`
	State        string `json:"state"`
	Done         int64  `json:"done"`
	FilesPresent bool   `json:"filesPresent,omitempty"`
}
type modelSlot struct {
	clusterModel
	revision string
	path     string
	cancel   context.CancelFunc
}
type clusterStore interface {
	Prepare(context.Context, string, bool, func(int64, int64)) (string, error)
	Remove(string) error
}
type clusterCache struct {
	mu                  sync.Mutex
	slots               map[string]*modelSlot
	store               clusterStore
	vulkanOnly          bool
	identityPath, owner string
	changed             func()
}

func (c *clusterCache) permission(id string) string { return c.identityPath + ".cluster-" + id }
func (c *clusterCache) marker(s *modelSlot) string {
	prefix := "cluster-model-v1 "
	if c.vulkanOnly {
		// A prior generic model approval never enables a new GPU backend.
		prefix = "cluster-model-vulkan-v1 "
	}
	return prefix + c.owner + " " + s.ID + " " + s.revision
}
func newClusterCache(me *identity, changed func()) *clusterCache {
	return newDesktopCache(me, changed, false)
}
func newDesktopCache(me *identity, changed func(), vulkanOnly bool) *clusterCache {
	if me.path == "" {
		return nil
	}
	store := modelstore.New(filepath.Join(filepath.Dir(me.path), "ClusterModels"))
	c := &clusterCache{owner: me.fingerprint, identityPath: me.path, slots: map[string]*modelSlot{}, changed: changed,
		store: store, vulkanOnly: vulkanOnly}
	for _, m := range modelstore.Catalog() {
		if vulkanOnly && m.ID != largeModels[vulkanModelCode].id {
			continue
		}
		s := &modelSlot{clusterModel: clusterModel{ID: m.ID, State: "idle"}, revision: m.Revision}
		for _, f := range m.Files {
			s.Bytes += f.Size
		}
		s.FilesPresent = store.FilesPresent(m.ID)
		data, err := readSettings(c.permission(m.ID))
		s.Enabled = err == nil && string(data) == c.marker(s)
		c.slots[m.ID] = s
	}
	return c
}
func (c *clusterCache) view() []clusterModel {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	var list []clusterModel
	for _, entry := range pinned {
		if s := c.slots[entry.ID]; s != nil {
			list = append(list, s.clusterModel)
		}
	}
	return list
}
func (c *clusterCache) allowed(id string) bool {
	if c == nil {
		return false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for key, s := range c.slots {
		if s.Enabled && (id == "" || key == id) {
			return true
		}
	}
	return false
}

// Idle workers may only retain weights while the checkpoint is still ready.
// A new use must also reopen and verify its files.
func (c *clusterCache) readyForReuse(id string) bool {
	if c == nil {
		return false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	s := c.slots[id]
	return s != nil && s.Enabled && s.State == "ready"
}

// Downloads are tied to the initiating lease or local desktop operation.
// A cancelled or failed attempt needs a local retry, avoiding a network loop.
func (c *clusterCache) startLocked(ctx context.Context, s *modelSlot, source string) {
	ctx, s.cancel = context.WithCancel(ctx)
	s.State, s.Done, s.path, s.FilesPresent = "preparing", 0, "", false
	c.changed()
	go func() {
		progress := func(done, total int64) {
			c.mu.Lock()
			defer c.mu.Unlock()
			if ctx.Err() == nil && s.Enabled && done >= 0 && done <= total && total == s.Bytes {
				old := s.Done
				s.Done = done
				if old/(8*MiB) != done/(8*MiB) {
					c.changed()
				}
			}
		}
		var path string
		var err error
		if source == "" {
			path, err = c.store.Prepare(ctx, s.ID, true, progress)
		} else if store, ok := c.store.(interface {
			Import(context.Context, string, string, func(int64, int64)) (string, error)
		}); ok {
			path, err = store.Import(ctx, s.ID, source, progress)
		} else {
			err = errUnavailable
		}
		c.mu.Lock()
		defer c.mu.Unlock()
		if ctx.Err() != nil || err != nil || !s.Enabled || path == "" {
			s.State, s.path, s.Done, s.FilesPresent = "failed", "", 0, false
		} else {
			s.State, s.path, s.Done, s.FilesPresent = "ready", path, s.Bytes, true
		}
		s.cancel()
		s.cancel = nil
		c.changed()
	}()
}

// The path is never part of a network response.
func (c *clusterCache) prepare(ctx context.Context, id string) (byte, string) {
	if c == nil {
		return 0, ""
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	s := c.slots[id]
	if s == nil || !s.Enabled || ctx.Err() != nil {
		return 0, ""
	}
	switch s.State {
	case "idle":
		c.startLocked(ctx, s, "")
		return 1, ""
	case "preparing":
		return 1, ""
	case "ready":
		return 2, s.path
	}
	return 0, ""
}
func (c *clusterCache) verified(ctx context.Context, id string) (string, error) {
	return c.verifyInstalled(ctx, id, false)
}

// After restart an enabled model starts idle. A trusted public order may
// verify the installed checkpoint directly, without initiating a download.
func (c *clusterCache) verifiedWhole(ctx context.Context) (string, error) {
	return c.verifyInstalled(ctx, qwenModel, true)
}

func (c *clusterCache) verifyInstalled(ctx context.Context, id string, allowIdle bool) (string, error) {
	if c == nil {
		return "", errWorkload
	}
	c.mu.Lock()
	s := c.slots[id]
	if s == nil || !s.Enabled || (s.State != "ready" && !(allowIdle && s.State == "idle")) {
		c.mu.Unlock()
		return "", errWorkload
	}
	state, expected := s.State, s.path
	c.mu.Unlock()
	dir, err := c.store.Prepare(ctx, id, false, nil)
	c.mu.Lock()
	defer c.mu.Unlock()
	// Background preparation and a first request may both have seen the
	// same idle revision. Accept a matching verified result only while
	// the original model and its permission are still present.
	if ctx.Err() == nil && err == nil && s.Enabled && c.slots[id] == s &&
		state == "idle" && s.State == "ready" && dir != "" && dir == s.path {
		return dir, nil
	}
	if ctx.Err() != nil || !s.Enabled || s.State != state || s.path != expected {
		return "", errUnavailable
	}
	if err != nil || dir == "" || (state == "ready" && dir != expected) {
		if state == "ready" || s.FilesPresent {
			s.FilesPresent = false
			if state == "ready" {
				s.State, s.path, s.Done = "failed", "", 0
			}
			c.changed()
		}
		return "", errUnavailable
	}
	if state == "idle" {
		s.State, s.path, s.Done, s.FilesPresent = "ready", dir, s.Bytes, true
		c.changed()
	}
	return dir, nil
}

func (c *clusterCache) change(cmd command) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	s := c.slots[cmd.CatalogID]
	if s == nil || s.State == "removing" {
		return false
	}
	switch cmd.Op {
	case "setClusterModel", "enableAndPrepare":
		if cmd.ModelEnabled == nil {
			return false
		}
		enable := *cmd.ModelEnabled
		if enable && c.vulkanOnly && !cmd.Gpu {
			return false
		}
		if cmd.Op == "enableAndPrepare" && (!enable || s.Enabled || s.cancel != nil) {
			return false
		}
		if enable {
			if !replacePrivate(c.permission(s.ID), []byte(c.marker(s))) {
				return false
			}
		} else {
			if s.cancel != nil {
				s.cancel()
			}
			s.Enabled = false
			if err := os.Remove(c.permission(s.ID)); err != nil && !os.IsNotExist(err) {
				return false
			}
		}
		s.Enabled = enable
		if cmd.Op == "enableAndPrepare" {
			c.startLocked(context.Background(), s, "")
		}
	case "importClusterModel":
		if !s.Enabled || s.cancel != nil || !filepath.IsAbs(cmd.ImportFolder) {
			return false
		}
		c.startLocked(context.Background(), s, cmd.ImportFolder)
	case "prepareClusterModel":
		if !s.Enabled || s.cancel != nil {
			return false
		}
		c.startLocked(context.Background(), s, "")
	case "cancelClusterModel":
		if s.cancel == nil {
			return false
		}
		s.cancel()
	case "removeClusterModel":
		if s.Enabled || s.cancel != nil {
			return false
		}
		s.State, s.Done, s.path, s.FilesPresent = "removing", 0, "", false
		go func() {
			err := c.store.Remove(s.ID)
			c.mu.Lock()
			defer c.mu.Unlock()
			s.State = "idle"
			if err != nil {
				s.State = "failed"
			}
			c.changed()
		}()
	default:
		return false
	}
	return true
}
func (a *agent) changeCatalogLocked(cmd command) {
	if a.caller != "desktop" || a.catalog == nil || cmd.Fingerprint != a.me.fingerprint {
		return
	}
	disabling := cmd.Op == "setClusterModel" && cmd.ModelEnabled != nil && !*cmd.ModelEnabled
	if !disabling && cmd.Op != "cancelClusterModel" && !a.settingsReadyLocked() {
		return
	}
	if a.catalog.vulkanOnly && cmd.ModelEnabled != nil && *cmd.ModelEnabled && (a.vulkanStatus != "ready" || !validVulkanHelper(a.vulkan)) {
		a.notice = "DeepSeek requires a supported AMD GPU and a successful Vulkan check."
		return
	}
	ok := a.catalog.change(cmd)
	a.prepareRoutedLocked()
	a.notice = ""
	if disabling || cmd.Op == "cancelClusterModel" {
		a.cancelGenerationLocked()
		if a.in != nil && a.in.Workload == "catalog" {
			a.endLocked(a.in, "Cluster model access stopped.")
		}
		a.closeSDKLocked()
	}
	if !ok {
		a.notice = "Could not save this model operation. Check local storage and permissions before restarting."
	}
}
