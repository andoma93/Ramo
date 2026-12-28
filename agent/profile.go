package main

import (
	"context"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
)

// Keep the TLS schema separate from the local inventory. CPU/GPU names,
// available memory and other activity never enter discovery or profile replies.
// The optional capacity request has a separate consent check and schema.
type peerHardware struct {
	OS       string `json:"os"`
	Arch     string `json:"arch"`
	Threads  int    `json:"threads"`
	TotalMiB int    `json:"totalMiB"`
}

func sharedProfile(h hardware.Profile) peerHardware {
	return peerHardware{OS: h.OS, Arch: h.Arch, Threads: h.Threads, TotalMiB: h.TotalMiB / 1024 * 1024}
}

func (h *peerHardware) valid() bool {
	if h == nil || h.Threads <= 0 || h.Threads > 65536 || h.TotalMiB < 0 || h.TotalMiB > 1<<30 || h.TotalMiB%1024 != 0 {
		return false
	}
	switch h.OS {
	case "darwin", "linux", "windows":
	default:
		return false
	}
	switch h.Arch {
	case "amd64", "arm64", "386", "arm", "riscv64", "ppc64le", "s390x", "loong64":
		return true
	}
	return false
}

// A separate optional request keeps the v3 grant handshake unchanged. An
// older peer closes this socket without affecting the control or data stream.
func (a *agent) fetchProfile(s *session) {
	ctx, cancel := context.WithTimeout(s.ctx, 3*time.Second)
	defer cancel()
	r := s.routes[0]
	c, _, e := a.connect(ctx, r, s.Fingerprint)
	if e != nil {
		return
	}
	defer c.Close()
	stop := context.AfterFunc(ctx, func() { c.NetConn().Close() })
	defer stop()
	if send(c, packet{Op: "profile", Id: s.wire, Run: r.run}) != nil {
		return
	}
	p, e := receive(c)
	if e != nil || p.Op != "profile" || !p.Hardware.valid() {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.live(s) && ctx.Err() == nil {
		s.Hardware = p.Hardware
		a.changed()
	}
}
