package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"runtime"
	"slices"
	"strings"
	"time"
)

const maxNetworkFile = 64 << 10
const startupGrace = 5 * time.Second

// Only the desktop can save network choices. Never persist an active
// listener, discovered peer, grant, or any of the addresses used to connect.
type networkPreferences struct {
	Version   int      `json:"version"`
	Owner     string   `json:"owner"`
	Browse    bool     `json:"browse"`
	Offer     bool     `json:"offer"`
	Limit     int      `json:"limit"`
	Links     []string `json:"links"`
	Automatic bool     `json:"automatic,omitempty"`
	until     time.Time
}

// A change detector, not proof of network identity. The same adapter may
// encounter the same private subnet on another LAN. Keep TLS checks separate.
func (n *network) networkKey(owner string) string {
	var subnets []string
	for _, p := range n.prefixes {
		if p.Addr().IsPrivate() {
			subnets = append(subnets, p.Masked().String())
		}
	}
	slices.Sort(subnets)
	// Link-local host addresses and DHCP leases can change between launches.
	context := strings.Join(slices.Compact(subnets), ",")
	data := owner + "\x00" + n.iface.Name + "\x00" + n.iface.HardwareAddr.String() + "\x00" + context
	return fmt.Sprintf("%X", sha256.Sum256([]byte(data)))
}

func (a *agent) settingsReadyLocked() bool {
	return a.caller == "desktop" && a.me.path != "" && a.known != nil &&
		a.accessError == "" && len(a.pendingAccess) == 0 && a.me.current()
}

func (a *agent) saveSettingsLocked() {
	if a.caller != "desktop" || a.me.path == "" {
		return
	}
	path := a.me.path + ".networks"
	if !a.settingsReadyLocked() {
		// A stale desktop may turn sharing off, never save a new offer.
		a.retireSettingsLocked(path)
		return
	}
	p := networkPreferences{Version: 1, Owner: a.me.fingerprint, Browse: a.browse,
		Offer: a.offer, Limit: a.limit, Links: []string{}}
	for id := range a.enabled {
		p.Links = append(p.Links, a.links[id].networkKey(p.Owner))
	}
	slices.Sort(p.Links)
	raw, err := json.Marshal(p)
	if err == nil && len(raw) <= maxNetworkFile && replacePrivate(path, raw) {
		return
	}
	a.retireSettingsLocked(path)
}

// An explicit stop must retire the previous selection even if a new settings
// file cannot be saved. Do not remove anything else at the expected path.
func (a *agent) retireSettingsLocked(path string) {
	const warning = "Network settings could not be saved. "
	// A retired selection is not a new installation. A local marker prevents
	// a failed Stop all from enabling first-run browsing on the next launch.
	if f, err := os.OpenFile(path+".manual", os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600); err == nil {
		f.Close()
	}
	info, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) || err == nil && info.Mode().IsRegular() && os.Remove(path) == nil {
		a.notice = warning + "Select your links again after restart."
		return
	}
	a.notice = warning + "Earlier choices may return after restart."
}

func readSettings(path string) ([]byte, error) {
	info, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if runtime.GOOS != "windows" && info.Mode().Perm()&0077 != 0 {
		return nil, errIdentity
	}
	return privateFile(path, maxNetworkFile)
}

func (p networkPreferences) valid(owner string, raw []byte) bool {
	if p.Version != 1 || p.Owner != owner || p.Limit < 1 || p.Limit > maxGrantMiB ||
		p.Links == nil || len(p.Links) == 0 && (p.Offer || p.Browse) || p.Automatic && (!p.Browse || p.Offer) {
		return false
	}
	for i, key := range p.Links {
		if !validID(key, 64) || i > 0 && key <= p.Links[i-1] {
			return false
		}
	}
	// As for saved grants, reject missing, duplicate or null fields.
	canonical, err := json.Marshal(p)
	return err == nil && bytes.Equal(canonical, raw)
}

// Seed only a new desktop's selection. Do not silently add an adapter to a
// previous decision or start an existing SDK permission on a different LAN.
// A competing desktop's explicit settings always take precedence.
func (a *agent) initialNetworksLocked(path string) bool {
	if a.pressureSamples > 0 || a.in != nil || len(a.out) > 0 || a.connecting != nil ||
		len(a.enabled) != 0 || a.sdkEnabled || a.openCodeEnabled || !a.settingsReadyLocked() {
		return false
	}
	if _, err := os.Lstat(path + ".manual"); !errors.Is(err, os.ErrNotExist) {
		return false
	}
	p := networkPreferences{Version: 1, Owner: a.me.fingerprint, Limit: a.limit, Browse: true, Automatic: true}
	for _, link := range a.links {
		if link.auto {
			p.Links = append(p.Links, link.networkKey(p.Owner))
		}
	}
	if len(p.Links) == 0 {
		return false
	}
	slices.Sort(p.Links)
	raw, err := json.Marshal(p)
	if err != nil || len(raw) > maxNetworkFile {
		return false
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return false
	}
	if _, err = f.Write(raw); err == nil {
		err = f.Sync()
	}
	closed := f.Close()
	return err == nil && closed == nil
}

func (a *agent) restoreSettingsLocked() {
	if !a.settingsReadyLocked() {
		return
	}
	path := a.me.path + ".networks"
	raw, err := readSettings(path)
	if errors.Is(err, os.ErrNotExist) {
		if !a.initialNetworksLocked(path) {
			return
		}
		raw, err = readSettings(path)
	}
	var p networkPreferences
	if err != nil || strictJSON(raw, &p) != nil || !p.valid(a.me.fingerprint, raw) {
		a.notice = "Could not read saved network settings. Select your links again."
		return
	}
	p.until = time.Now().Add(startupGrace)
	a.restoring = &p
	a.resumeNetworksLocked()
}

func (p networkPreferences) selection(links map[string]*network) command {
	c := command{Limit: p.Limit}
	for id, n := range links {
		if p.Automatic && !n.auto {
			continue
		}
		if _, ok := slices.BinarySearch(p.Links, n.networkKey(p.Owner)); ok {
			c.Links = append(c.Links, id)
		}
	}
	if len(c.Links) > 0 {
		slices.Sort(c.Links)
		c.Browse, c.Offer = p.Browse, p.Offer
	}
	return c
}

// Reconcile only the initial selection. Any reset or explicit configuration
// cancels this grace period. Never reopen a lost link or replace a session.
func (a *agent) resumeNetworksLocked() {
	p := a.restoring
	if p == nil {
		return
	}
	a.restoring = nil
	if a.in != nil || len(a.out) > 0 || a.connecting != nil || len(a.enabled) > 0 || !a.settingsReadyLocked() {
		return
	}
	a.limit = p.Limit
	a.applyRiskLocked()
	// Older desktops allowed a saved selection with both roles disabled.
	// Keep those links disconnected until the user selects them again.
	if len(p.Links) == 0 || (a.managedRisk() && !p.Browse && !p.Offer) {
		return
	}
	if a.pressureSamples > 0 || time.Since(p.until) > 2*time.Second {
		a.notice = "Network restore paused for safety. Select your links again."
		return
	}
	selected := p.selection(a.links)
	skipped := len(selected.Links) != len(p.Links)
	if skipped && time.Now().Before(p.until) {
		a.notice = "Waiting for saved network links…"
		a.restoring = p
		return
	}
	// Another desktop could have stopped sharing during the startup delay.
	raw, err := readSettings(a.me.path + ".networks")
	if err != nil || !p.valid(a.me.fingerprint, raw) {
		a.notice = "Network settings changed during startup. Select your links again."
		return
	}
	a.notice = ""
	if len(selected.Links) > 0 {
		a.configureManagedLocked(selected)
	}
	if skipped {
		a.notice = strings.TrimSpace(a.notice + " Changed or unavailable links were skipped. Review your network selection.")
	}
}
