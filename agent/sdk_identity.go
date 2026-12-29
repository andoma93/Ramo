package main

import (
	"context"
	"errors"
	"io"
	"maps"
	"net"
	"os"
	"path/filepath"
	"time"
)

// The desktop keeps custody of the computer key. Each local connection gets a
// separate outbound-only SDK engine inside this process, never the desktop
// command stream, credentials, saved permissions or another caller's leases.
type sdkBridge struct {
	owner    *agent
	catalog  *clusterCache
	listener net.Listener
	lock     *os.File
	stop     context.CancelFunc
	links    map[string]string
	pins     map[string]bool
}

func (a *agent) sdkAllowed() bool {
	if a.me.path == "" || a.caller != "desktop" {
		return false
	}
	raw, err := readSettings(a.me.path + ".sdk")
	return err == nil && string(raw) == "sdk-computer-v1 "+a.me.fingerprint
}

func (a *agent) setSDKLocked(c command) {
	if a.caller != "desktop" || a.me.path == "" || c.SDKEnabled == nil || c.Fingerprint != a.me.fingerprint {
		return
	}
	file := a.me.path + ".sdk"
	if !*c.SDKEnabled {
		a.closeSDKLocked()
		a.sdkEnabled = false
		if err := os.Remove(file); err != nil && !errors.Is(err, os.ErrNotExist) {
			a.notice = "SDK stopped. Disabling it could not be saved and it may restart when you reopen Ramo."
			return
		}
		a.notice = "SDK access disabled. Device trust is unchanged."
		return
	}
	if !a.settingsReadyLocked() || !replacePrivate(file, []byte("sdk-computer-v1 "+a.me.fingerprint)) || !a.sdkAllowed() {
		a.notice = "Could not enable the SDK. Check saved pairing decisions and local storage."
		return
	}
	a.sdkEnabled = true
	a.notice = "SDK & benchmarks enabled for paired providers on selected networks while browsing."
}

func (a *agent) closeSDKLocked() {
	if b := a.bridge; b != nil {
		a.bridge = nil
		b.stop()
		b.listener.Close()
		b.lock.Close()
	}
}

// Called on desktop changes and heartbeats. A new scope always gets fresh
// connections. Stopping discovery, losing a link, blocking or forgetting a
// peer, a safety reset and quitting all invalidate outstanding clients.
func (a *agent) syncSDKLocked() {
	if a.caller != "desktop" || !a.sdkEnabled {
		return
	}
	if !a.sdkAllowed() {
		a.sdkEnabled = false
		a.closeSDKLocked()
		return
	}
	if !a.browse || len(a.enabled) == 0 || !a.settingsReadyLocked() {
		a.closeSDKLocked()
		return
	}
	links := make(map[string]string)
	for name := range a.enabled {
		n := a.links[name]
		if n == nil {
			a.closeSDKLocked()
			return
		}
		links[name] = n.networkKey(a.me.fingerprint)
	}
	pins := a.sdkPinsLocked()
	if b := a.bridge; b != nil && maps.Equal(b.links, links) && maps.Equal(b.pins, pins) {
		return
	}
	a.closeSDKLocked()
	b, err := openSDKBridge(filepath.Dir(a.me.path))
	if err != nil {
		a.notice = "SDK paused. Check private app storage and close any other copy of Ramo."
		return
	}
	ctx, stop := context.WithCancel(context.Background())
	b.stop, b.links, b.pins = stop, links, pins
	b.catalog, b.owner = a.catalog, a
	a.bridge = b
	device := identity{cert: a.me.cert, fingerprint: a.me.fingerprint}
	go func() {
		b.serve(ctx, &device, a.worker, a.run)
		a.mu.Lock()
		defer a.mu.Unlock()
		if a.bridge == b {
			a.closeSDKLocked()
			a.changed()
		}
	}()
}

func openSDKBridge(dir string) (*sdkBridge, error) {
	path, err := sdkEndpoint(dir, true)
	if err != nil {
		return nil, err
	}
	// Only the desktop holding this lock can retire a socket left by a crash.
	lock, err := lockDecisions(path + ".lock")
	if err != nil {
		return nil, err
	}
	if info, err := os.Lstat(path); err == nil && info.Mode()&os.ModeSocket != 0 {
		if err := os.Remove(path); err != nil {
			lock.Close()
			return nil, err
		}
	}
	l, err := net.Listen("unix", path)
	if err != nil {
		lock.Close()
		return nil, err
	}
	return &sdkBridge{listener: l, lock: lock}, nil
}

func sdkEndpoint(dir string, create bool) (string, error) {
	path := filepath.Join(dir, "ipc")
	if !privateSDKDirectory(path, create) {
		return "", errIdentity
	}
	return filepath.Join(path, "sdk-v1"), nil
}

// Count accepted clients across bridge replacements. The same lock gates
// prepareRemoteRestart, so no client can slip into the restart window.
func (b *sdkBridge) admit() bool {
	a := b.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.bridge != b || a.remoteRestartReadyLocked() {
		return false
	}
	a.sdkUsers++
	return true
}
func (b *sdkBridge) release() {
	a := b.owner
	a.mu.Lock()
	a.sdkUsers--
	a.mu.Unlock()
}

func (b *sdkBridge) serve(ctx context.Context, d *identity, worker, run string) {
	slots := make(chan struct{}, 8)
	for {
		c, err := b.listener.Accept()
		if err != nil {
			return
		}
		select {
		case slots <- struct{}{}:
		default:
			c.Close()
			continue
		}
		if !b.admit() {
			<-slots
			c.Close()
			continue
		}
		go func() {
			defer b.release()
			defer func() { <-slots }()
			defer c.Close()
			cancel := context.AfterFunc(ctx, func() { c.Close() })
			defer cancel()
			if ctx.Err() != nil {
				return
			}
			child := b.outbound(d, worker, run)
			child.runSDKContext(ctx, c, c)
		}()
	}
}

// The SDK subprocess relays an isolated stream under the current OS account.
// No network port, credential-store access, or alternative identity on error.
func relaySDK(dir string, input io.Reader, output io.Writer) error {
	path, err := sdkEndpoint(dir, false)
	if err != nil {
		return err
	}
	c, err := net.DialTimeout("unix", path, 3*time.Second)
	if err != nil {
		return err
	}
	defer c.Close()
	go func() {
		io.Copy(c, input)
		c.Close()
	}()
	_, err = io.Copy(output, c)
	if errors.Is(err, net.ErrClosed) {
		return nil
	}
	return err
}

func (a *agent) sdkLinkAllowed(name string, n *network) bool {
	return a.sdkLinks == nil || (n != nil && a.sdkLinks[name] == n.networkKey(a.me.fingerprint))
}

// A caller shares the desktop certificate and discovery alias but has no
// persistent storage path. It must ignore the local desktop's announcements.
func (b *sdkBridge) outbound(d *identity, worker, run string) *agent {
	child := newAgent(&identity{cert: d.cert, fingerprint: d.fingerprint}, worker)
	child.catalog, child.sdkSource = b.catalog, b
	child.run, child.caller = run, "sdk"
	child.sdkLinks, child.known = b.links, b.pins
	return child
}

// A named group scopes every new SDK connection, including benchmarks.
// Changing groups closes open bridges before the new scope takes effect.
func (a *agent) sdkPinsLocked() map[string]bool {
	pins := maps.Clone(a.known)
	if a.cluster != nil && (a.cluster.invalid || a.cluster.ActiveID != "") {
		for pin := range pins {
			if !a.inClusterLocked(pin) || a.me.access[pin] != trustedRule() {
				delete(pins, pin)
			}
		}
	}
	return pins
}
