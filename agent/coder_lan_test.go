package main

import (
	"bufio"
	"context"
	"fmt"
	"net"
	"net/http/httptest"
	"net/netip"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
)

// Use temporary Ramo identities and access files even when a desktop agent
// is running. The actual engine, checkpoint and admission checks stay intact.
func coderLANDesktop(t *testing.T, owner *identity, pin string, scope context.Context, address netip.Addr, provide bool) *agent {
	t.Helper()
	a := settingsDesktop(owner)
	a.cluster, a.coder = loadClusters(a.me), desktopCoder()
	if a.coder == nil || a.coder.provider != provide {
		t.Fatal("install the Qwen Coder runtime and checkpoint first")
	}
	t.Cleanup(a.coder.engine.close)
	clusterTrust(t, a, pin)
	a.cluster.Managed = false
	a.coder.access = filepath.Join(t.TempDir(), "access")
	approval := "client-v1\n"
	if provide {
		approval = "provide-v1 " + pin + "\n"
	}
	if os.WriteFile(a.coder.access, []byte(approval), 0600) != nil {
		t.Fatal("could not write temporary model access")
	}
	a.links["test"] = &network{ctx: scope, listening: address.String()}
	a.browse, a.offer, a.enabled["test"] = !provide, provide, true
	return a
}

// Preserve the desktop's pressure, revocation and authenticated route checks
// while using the selected direct route instead of multicast discovery.
func waitCoderLAN(t *testing.T, ctx context.Context, a *agent, input *bufio.Scanner) {
	t.Helper()
	done := make(chan struct{})
	go func() {
		defer close(done)
		for input.Scan() {
			if input.Text() == "STOP" {
				return
			}
		}
	}()
	tick := time.NewTicker(time.Second)
	defer tick.Stop()
	for {
		select {
		case <-done:
			return
		case <-ctx.Done():
			t.Fatal("benchmark time limit reached")
		case <-tick.C:
			available := hardware.AvailableMiB()
			a.mu.Lock()
			a.hardware.AvailableMiB = available
			a.applyPressureLocked(available)
			a.checkCoderLocked()
			a.refreshClusterLocked()
			a.mu.Unlock()
		}
	}
}

// Exchange disposable public pins out of band. Accept a TCP connection only
// from the admin channel's direct private IPv4 address, then require Ramo TLS.
func TestCoderLANProvider(t *testing.T) {
	if runtime.GOOS != "linux" || os.Getenv("RAMO_TEST_LAN") != "provider" {
		t.Skip("opt in to a temporary LAN benchmark")
	}
	tuple := strings.Fields(os.Getenv("SSH_CONNECTION"))
	if len(tuple) != 4 {
		t.Fatal("missing SSH connection")
	}
	client, e1 := netip.ParseAddr(tuple[0])
	host, e2 := netip.ParseAddr(tuple[2])
	if e1 != nil || e2 != nil || !host.Is4() || !host.IsPrivate() || !client.Is4() || !client.IsPrivate() || host == client {
		t.Fatal("expected a direct private IPv4 link")
	}
	owner := policyOwner(t)
	fmt.Println("PROVIDER", owner.fingerprint)
	input := bufio.NewScanner(os.Stdin)
	if !input.Scan() || !validID(input.Text(), 64) {
		t.Fatal("expected the requester's test identity")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 95*time.Minute)
	defer cancel()
	a := coderLANDesktop(t, owner, input.Text(), ctx, host, true)
	a.limit = 2048
	a.cluster.NodeName = "Vulkan"
	if !a.coderAvailableLocked(input.Text()) {
		t.Fatal("check GPU capacity, free memory and model access")
	}
	ln, err := net.ListenTCP("tcp4", net.TCPAddrFromAddrPort(netip.AddrPortFrom(host, 0)))
	if err != nil {
		t.Fatal("cannot start temporary listener")
	}
	defer ln.Close()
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
			select {
			case a.slots <- struct{}{}:
				go func() { defer func() { <-a.slots }(); a.serve(ctx, c, "test") }()
			default:
				c.Close()
			}
		}
	}()
	fmt.Println("ROUTE", client, ln.Addr(), a.run)
	waitCoderLAN(t, ctx, a, input)
}

// Exercise the regular OpenCode HTTP handler for both placements. The client
// sends X-Ramo-Local-Only: 1 to restrict a request to the same Mac engine.
func TestCoderLANClient(t *testing.T) {
	if runtime.GOOS != "darwin" || os.Getenv("RAMO_TEST_LAN") != "client" {
		t.Skip("opt in to a temporary LAN benchmark")
	}
	helper := os.Getenv("RAMO_TEST_EXPERT")
	if !validExpertHelper(helper) {
		t.Fatal("missing Ramo expert helper")
	}
	owner := policyOwner(t)
	fmt.Println("CLIENT", owner.fingerprint)
	var pin, source, target, run string
	input := bufio.NewScanner(os.Stdin)
	if !input.Scan() {
		t.Fatal("missing provider route")
	}
	if n, e := fmt.Sscan(input.Text(), &pin, &source, &target, &run); e != nil || n != 4 || !validID(pin, 64) || !validID(run, 32) {
		t.Fatal("invalid provider identity")
	}
	src, e1 := netip.ParseAddr(source)
	dst, e2 := netip.ParseAddrPort(target)
	if e1 != nil || e2 != nil || !src.Is4() || !src.IsPrivate() || !dst.Addr().Is4() || !dst.Addr().IsPrivate() || dst.Port() == 0 || dst.Addr() == src {
		t.Fatal("expected a direct private IPv4 link")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 89*time.Minute)
	defer cancel()
	a := coderLANDesktop(t, owner, pin, ctx, src, false)
	a.expert = helper
	a.cluster.ActiveID = randomID()
	a.cluster.Groups = []clusterGroup{{ID: a.cluster.ActiveID, Name: "test", Members: []string{pin}}}
	r := route{ctx, "test", 0, src, dst, run}
	a.candidates[run] = &candidate{peerView: peerView{Id: run, Compatible: true, AppVersion: appVersion},
		routes: map[route]time.Time{r: time.Now().Add(90 * time.Minute)}, last: time.Now()}
	server := httptest.NewUnstartedServer(nil)
	host := server.Listener.Addr().String()
	if !strings.HasPrefix(host, "127.0.0.1:") {
		t.Fatal("requires IPv4 loopback")
	}
	a.openCode = &openCodeBridge{owner: a, listener: server.Listener, server: server.Config}
	on := true
	a.setOpenCodeLocked(command{OpenCodeEnabled: &on, Fingerprint: a.me.fingerprint})
	if !a.openCodeReadyLocked() {
		t.Fatal("temporary OpenCode approval failed")
	}
	waitFor(t, a, func(screen) bool {
		a.mu.Lock()
		defer a.mu.Unlock()
		a.refreshClusterLocked()
		node := a.cluster.online[pin]
		return node.coder && node.OS == "Linux" && a.validRouteLocked(node)
	})
	server.Config.BaseContext = func(net.Listener) context.Context { return ctx }
	server.Config.Handler = openCodeHandler{host, a.openCode}
	server.Config.ReadHeaderTimeout = 5 * time.Second
	server.Config.ReadTimeout = 15 * time.Second
	server.Start()
	defer server.Close()
	fmt.Println("BRIDGE", host)
	waitCoderLAN(t, ctx, a, input)
	cancel() // Stop pending HTTP jobs before waiting for the listener to close.
}
