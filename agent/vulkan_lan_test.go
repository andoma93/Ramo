package main

import (
	"bufio"
	"context"
	"fmt"
	"net"
	"net/netip"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/andoma93/Ramo/agent/modelstore"
)

// The provider accepts only the client IPv4 address of this admin channel.
// Public test identities are exchanged out of band before opening a listener.
func TestWarmLANProvider(t *testing.T) {
	if runtime.GOOS != "linux" || os.Getenv("RAMO_TEST_LAN") != "provider" {
		t.Skip("opt in to a temporary LAN benchmark")
	}
	root, dir := os.Getenv("RAMO_TEST_CLUSTER_ROOT"), os.Getenv("RAMO_TEST_VULKAN_DIR")
	tuple := strings.Fields(os.Getenv("SSH_CONNECTION"))
	if !filepath.IsAbs(root) || !filepath.IsAbs(dir) || len(tuple) != 4 {
		t.Fatal("missing local model, helper or SSH connection")
	}
	client, e1 := netip.ParseAddr(tuple[0])
	host, e2 := netip.ParseAddr(tuple[2])
	if e1 != nil || e2 != nil || !host.Is4() || !host.IsPrivate() || !client.Is4() || !client.IsPrivate() || host == client {
		t.Fatal("expected a direct private IPv4 link")
	}
	m := largeModels[vulkanModelCode]
	files := offlineCatalogStore{modelstore.New(root)}
	start := time.Now()
	if _, err := files.Prepare(t.Context(), m.id, false, nil); err != nil {
		t.Fatal("model verification failed")
	}
	t.Logf("Offline verification %.2fs", time.Since(start).Seconds())
	var q4 *modelstore.Store
	if dir := os.Getenv("RAMO_DEEPSEEK_Q4_DIR"); dir != "" {
		start := time.Now()
		q4 = modelstore.New(dir)
		f, err := q4.OpenRoutedQ4(t.Context())
		if err != nil {
			t.Fatal("Q4 verification failed")
		}
		f.Close()
		t.Logf("Offline Q4 verification %.2fs", time.Since(start).Seconds())
	}
	owner := policyOwner(t)
	fmt.Println("PROVIDER", owner.fingerprint)
	input := bufio.NewScanner(os.Stdin)
	if !input.Scan() || !validID(input.Text(), 64) {
		t.Fatal("expected the requester's test identity")
	}
	pin := input.Text()
	db := owner.peers()
	db[pin] = false
	owner.access[pin] = trustedRule()
	if !owner.save(db) {
		t.Fatal("failed to set isolated trust")
	}
	b := settingsDesktop(owner)
	b.catalog = newDesktopCache(b.me, b.changed, true)
	b.catalog.store = files
	b.initVulkan(filepath.Join(dir, "ramo-agent"))
	if waitFor(t, b, func(v screen) bool { return v.Vulkan != "checking" }).Vulkan != "ready" {
		t.Fatal("GPU unavailable")
	}
	if q4 != nil && !probeVulkan(t.Context(), b.vulkan, true) {
		t.Fatal("GPU failed the packed Q4 check")
	}
	b.mu.Lock()
	b.q4 = q4
	b.mu.Unlock()
	b.cluster = loadClusters(b.me)
	b.cluster.Managed = false
	b.cluster.NodeName = "Vulkan"
	b.limit = largeBudgetMiB
	enable := catalogToggle(owner, m.id, true)
	enable.Gpu = true
	b.action(enable)
	if _, err := b.catalog.verifyInstalled(t.Context(), m.id, true); err != nil {
		t.Fatal("model unavailable")
	}
	b.mu.Lock()
	b.offer = true
	b.enabled["test"] = true
	b.mu.Unlock()
	defer b.action(command{Op: "reset"})
	ln, err := net.ListenTCP("tcp4", net.TCPAddrFromAddrPort(netip.AddrPortFrom(host, 0)))
	if err != nil {
		t.Fatal("cannot start temporary listener")
	}
	defer ln.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Minute)
	defer cancel()
	go func() {
		for {
			c, e := ln.AcceptTCP()
			if e != nil {
				return
			}
			if c.RemoteAddr().(*net.TCPAddr).AddrPort().Addr() != client {
				c.Close()
				continue
			}
			go b.serve(ctx, c, "test")
		}
	}()
	fmt.Println("ROUTE", client, ln.Addr(), b.run)
	done := make(chan struct{})
	go func() {
		defer close(done)
		for input.Scan() {
			if input.Text() == "STOP" {
				return
			}
		}
	}()
	tick := time.NewTicker(100 * time.Millisecond)
	defer tick.Stop()
	var old *modelUse
	var previous *engine
	n := 0
	for {
		select {
		case <-done:
			return
		case <-ctx.Done():
			t.Fatal("benchmark time limit reached")
		case <-tick.C:
			b.mu.Lock()
			s := b.in
			if s != nil && s.modelUses[0] != nil && s.modelUses[0] != old {
				u := s.modelUses[0]
				if !s.Automatic || !s.Trusted || s.Fingerprint != pin || !s.vulkan || u.reused != (u.engine == previous) {
					b.mu.Unlock()
					t.Fatal("invalid grant or process identity")
				}
				n++
				fmt.Printf("GRANT %d reused=%t\n", n, u.reused)
				old, previous = u, u.engine
			}
			b.mu.Unlock()
		}
	}
}
