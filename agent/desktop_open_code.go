package main

import (
	"errors"
	"os"
)

// Only explicit approval in the desktop app can enable local HTTP clients.
// Restore is bound to the identity that granted access, independent of SDK.
func (a *agent) openCodeAllowed() bool {
	if a.caller != "desktop" || a.me.path == "" || !validExpertHelper(a.expert) {
		return false
	}
	b, err := readSettings(a.me.path + ".opencode")
	return err == nil && string(b) == "opencode-local-v1 "+a.me.fingerprint
}

func (a *agent) setOpenCodeLocked(c command) {
	if a.caller != "desktop" || a.me.path == "" || c.OpenCodeEnabled == nil || a.me.fingerprint != c.Fingerprint {
		return
	}
	path := a.me.path + ".opencode"
	if !*c.OpenCodeEnabled {
		a.openCodeEnabled = false
		a.stopOpenCodeLocked()
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			a.notice = "OpenCode stopped. Disabling access could not be saved."
			return
		}
		a.notice = "OpenCode access disabled."
		return
	}
	if !a.settingsReadyLocked() || !validExpertHelper(a.expert) || !replacePrivate(path, []byte("opencode-local-v1 "+a.me.fingerprint)) || !a.openCodeAllowed() {
		a.notice = "Check your saved permissions and use the full Ramo app on Apple silicon."
		return
	}
	a.openCodeEnabled = true
	a.notice = "OpenCode access enabled while browsing."
}
