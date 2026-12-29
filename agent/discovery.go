package main

import (
	"regexp"
	"strings"
)

const appVersion = "0.33.0"

// Bound every field from DNS-SD before it reaches the desktop or SDK. Only
// the protocol number affects eligibility. TLS still checks the actual peer.
var (
	validProtocol = regexp.MustCompile(`^[1-9][0-9]{0,4}$`)
	validRelease  = regexp.MustCompile(`^[0-9]{1,5}(\.[0-9]{1,5})?$`)
	validApp      = regexp.MustCompile(`^[0-9]{1,5}\.[0-9]{1,5}\.[0-9]{1,5}$`)
)

func coarseRelease(raw string) string {
	parts := strings.SplitN(raw, ".", 3)
	version := strings.Join(parts[:min(2, len(parts))], ".")
	if !validRelease.MatchString(version) {
		return ""
	}
	return version
}

func discoveryText(run string) []string {
	system, release := systemRelease()
	txt := []string{"v=" + protocolVersion, "run=" + run, "app=" + appVersion, "os=" + system}
	if version := coarseRelease(release); version != "" {
		txt = append(txt, "osv="+version)
	}
	return txt
}

func discoveryPeer(text []string) (peerView, bool) {
	fields := make(map[string]string, 5)
	for _, entry := range text {
		key, value, _ := strings.Cut(entry, "=")
		key = strings.ToLower(key)
		switch key {
		case "run", "v", "app", "os", "osv":
			// Duplicate keys are ambiguous, including spelling variants.
			if _, duplicate := fields[key]; duplicate {
				value = ""
			}
			fields[key] = value
		}
	}
	run, version := fields["run"], fields["v"]
	if !validID(run, 32) || !validProtocol.MatchString(version) {
		return peerView{}, false
	}
	peer := peerView{Id: run, Name: alias(run), ProtocolVersion: version, Compatible: version == protocolVersion}
	if validApp.MatchString(fields["app"]) {
		peer.AppVersion = fields["app"]
	}
	switch fields["os"] {
	case "macOS", "Linux", "Windows":
		peer.OS = fields["os"]
		if validRelease.MatchString(fields["osv"]) {
			peer.OSVersion = fields["osv"]
		}
	}
	return peer, true
}
