package main

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"time"
)

// Sent over authenticated TLS only. This deliberately excludes total memory,
// host activity, saved groups, addresses and any model paths.
type clusterAdvert struct {
	Name   string `json:"name"`
	OS     string `json:"os"`
	MiB    int    `json:"mib"`
	GPU    bool   `json:"gpu"`
	Models byte   `json:"models"`
	Ready  byte   `json:"ready"`
}
type clusterRoute struct {
	coderSlots             int
	continuous, q4, longQ4 bool
	coder                  bool
	clusterAdvert
	pin, peer     string
	legacy        bool
	agents        bool
	paired        bool
	observed      time.Time
	latency       time.Duration // authenticated status exchange, without TLS setup
	agentFinished bool          // A successful agent reply superseded this busy observation.
}

func (p clusterAdvert) valid() bool {
	return validLabel(p.Name) && (p.OS == "Linux" || p.OS == "macOS" || p.OS == "Windows") && p.MiB >= 0 && p.MiB <= maxGrantMiB && p.Models&^byte(24) == 0 && p.Ready&^p.Models == 0 && (p.Models == 0 || p.GPU)
}

// The long profile is additive and requires the original Q4 transport.
func (device *clusterRoute) readAgentCapabilities(answer packet) {
	device.coderSlots = activeCoder.advertisedSlots(answer, device.OS)
	device.coder = device.coderSlots > 0
	device.agents = answer.Id == agentCapability
	device.paired = device.agents && answer.Revision == agentPairCapability
	device.continuous = device.agents && device.OS == "Linux" && (answer.Revision == continuousCapability || answer.Revision == q4Capability)
	device.q4 = device.continuous && answer.Revision == q4Capability
	device.longQ4 = device.q4 && answer.Workload == longQ4Capability
}

func (a *agent) nodeResponseLocked(p packet, pin string) *packet {
	if p != (packet{Op: "nodeStatus", Run: a.run}) || a.cluster == nil || a.cluster.invalid || !a.offer || !a.trustsLocked(pin) {
		return nil
	}
	osName, _ := systemRelease()
	info := &clusterAdvert{Name: a.cluster.NodeName, OS: osName, MiB: a.riskLimitLocked(), GPU: validExpertHelper(a.expert) || a.vulkanReadyLocked()}
	if a.stopGeneration != nil || a.team.busy() || a.in != nil || a.pressureSamples != 0 || a.remoteRestartReadyLocked() {
		info.MiB = 0
	}
	if a.catalog != nil && info.GPU {
		for _, slot := range a.catalog.view() {
			if !slot.Enabled || slot.State == "failed" || slot.State == "removing" {
				continue
			}
			for code, m := range largeModels {
				if slot.ID == m.id {
					info.Models |= 1 << code
					if slot.State == "ready" || slot.FilesPresent {
						info.Ready |= 1 << code
					}
				}
			}
		}
	}
	out := &packet{Op: "nodeStatusReply", Run: a.run, Node: info}
	// Older strict decoders recognize Caller but ignore it on this reply.
	// Coder has an independent approval and no large-model bit.
	if a.coderAvailableLocked(pin) {
		out.Caller = coderCapability
		if width := a.coder.engine.width(); width >= 4 {
			out.Caller = coderFourCapability
			// Old requesters still see four lanes. Adaptive on the 9B
			// status reply offers two additional lanes for long bursts.
			out.Adaptive = coderModel == coder35Model && width == 6
		}
	}
	if info.Ready != 0 {
		out.Id = agentCapability
		if a.vulkanReadyLocked() && info.Ready&(1<<vulkanModelCode) != 0 {
			out.Revision = continuousCapability
			if a.q4 != nil {
				// Keep the original capability for mixed-precision clients.
				// Strict older decoders already know the Workload field.
				out.Revision, out.Workload = q4Capability, longQ4Capability
			}
		} else if info.MiB >= agentPairBudgetMiB && a.dualMetalLocked() {
			out.Revision = agentPairCapability
		}
	}
	return out
}
func modernNode(app string) bool {
	var major, minor, patch int
	n, _ := fmt.Sscanf(app, "%d.%d.%d", &major, &minor, &patch)
	return n == 3 && (major > 0 || minor >= 38)
}
func (a *agent) validRouteLocked(r clusterRoute) bool {
	return r.peer != "" && time.Since(r.observed) < 15*time.Second && len(a.routesLocked(command{Peer: r.peer})) > 0
}
func (a *agent) refreshClusterLocked() {
	s := a.cluster
	if s == nil || s.invalid || !a.browse || !a.settingsReadyLocked() || s.probing >= 3 {
		return
	}
	trusted := map[string]bool{}
	for pin, r := range a.me.access {
		if r == trustedRule() {
			if blocked, ok := a.known[pin]; ok && !blocked {
				trusted[pin] = false
			}
		}
	}
	if len(trusted) == 0 {
		return
	}
	for id := range s.next {
		if a.candidates[id] == nil {
			delete(s.next, id)
		}
	}
	for id, p := range a.candidates {
		if s.probing >= 3 {
			break
		}
		if p == nil || !p.Compatible || time.Now().Before(s.next[id]) {
			continue
		}
		routes := a.routesLocked(command{Peer: id})
		if len(routes) == 0 {
			continue
		}
		s.next[id] = time.Now().Add(10 * time.Second)
		s.probing++
		// The SDK handshake verifies the server against exactly this allowlist
		// before presenting our certificate, including on an unverified listing.
		probe := &agent{me: &identity{cert: a.me.cert, fingerprint: a.me.fingerprint}, known: trusted, sdkLinks: map[string]string{}}
		go a.inspectNode(probe, p, p.peerView, routes)
	}
}
func (a *agent) inspectNode(probe *agent, source *candidate, p peerView, routes []route) {
	var found clusterRoute
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel()
	for _, r := range routes {
		if ctx.Err() != nil {
			break
		}
		c, pin, err := probe.connect(ctx, r, "")
		if err != nil {
			continue
		}
		stop := context.AfterFunc(ctx, func() { c.NetConn().Close() })
		legacy := !modernNode(p.AppVersion)
		ask := packet{Op: "nodeStatus", Run: p.Id}
		if legacy {
			ask = packet{Op: "identify", Run: p.Id, Id: trustCapability, Revision: callerCapability}
		}
		before := time.Now()
		e := send(c, ask)
		answer, err := receive(c)
		lag := time.Since(before)
		stop()
		c.NetConn().Close()
		if e != nil || err != nil || answer.Run != p.Id || ctx.Err() != nil || r.scope.Err() != nil {
			continue
		}
		device := clusterRoute{pin: pin, peer: p.Id, legacy: legacy, observed: time.Now(), latency: lag}
		if legacy {
			if answer.Op != "identity" || !answer.Trusted || answer.Id != trustCapability || answer.Revision != callerCapability {
				continue
			}
			device.Name, device.OS = "Ramo "+pin[:6], p.OS
		} else {
			if answer.Op != "nodeStatusReply" || answer.Node == nil || !answer.Node.valid() {
				continue
			}
			device.clusterAdvert = *answer.Node
			device.readAgentCapabilities(answer)
		}
		found = device
		break
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	s := a.cluster
	s.probing--
	if a.candidates[p.Id] != source || !a.browse || s.invalid {
		return
	}
	if found.pin == "" {
		for pin, prev := range s.online {
			if prev.peer == p.Id {
				prev.peer = ""
				s.online[pin] = prev
			}
		}
	} else if a.trustsLocked(found.pin) {
		if !found.legacy {
			a.rememberNameLocked(found.pin, found.Name)
		} else if name := s.Names[found.pin]; name != "" {
			found.Name = name
		}
		s.online[found.pin] = found
		s.next[p.Id] = time.Now().Add(4 * time.Second)
	}
	a.changed()
}
func (a *agent) clusterTargetsLocked(model byte) []clusterRoute {
	return a.targetsLocked(model, nil)
}

func (a *agent) targetsLocked(model byte, reserved map[string]time.Time) []clusterRoute {
	s := a.cluster
	if s == nil || s.invalid || !a.browse || !a.settingsReadyLocked() {
		return nil
	}
	var result []clusterRoute
	for pin, r := range s.online {
		if pin != r.pin || !a.inClusterLocked(pin) || !a.trustsLocked(pin) || !a.validRouteLocked(r) {
			continue
		}
		if slices.ContainsFunc(a.out, func(l *session) bool { return l.Fingerprint == pin }) {
			continue
		}
		if model != 0 {
			if r.legacy {
				if r.OS != "macOS" && !(r.OS == "Linux" && model == vulkanModelCode) {
					continue
				}
			} else if !r.GPU || r.Models&(1<<model) == 0 {
				continue
			} else if r.MiB < largeBudgetMiB {
				released, ok := reserved[pin]
				ownWork := ok && (released.IsZero() || !r.observed.After(released))
				if r.MiB != 0 || !(ownWork || reserved != nil && r.agentFinished) {
					continue
				}
			}
		} else if r.MiB == 0 && !r.legacy {
			continue
		}
		result = append(result, r)
	}
	slices.SortFunc(result, func(l, r clusterRoute) int {
		if l.legacy != r.legacy {
			if l.legacy {
				return 1
			}
			return -1
		}
		if model != 0 && l.Ready&(1<<model) != r.Ready&(1<<model) {
			return int(r.Ready&(1<<model)) - int(l.Ready&(1<<model))
		}
		if l.MiB != r.MiB {
			return r.MiB - l.MiB
		}
		return strings.Compare(l.pin, r.pin)
	})
	return result
}

// Plan the complete request before opening any sessions. Old providers
// report no capacity, so use one only when there is no measured fit.
type borrowPart struct {
	target clusterRoute
	mib    int
}

func planBorrow(nodes []clusterRoute, need, slots int) []borrowPart {
	if need <= 0 || need > 8*maxGrantMiB || slots <= 0 {
		return nil
	}
	var result []borrowPart
	for _, n := range nodes {
		if len(result) == slots {
			break
		}
		amount := min(need, n.MiB)
		if n.legacy {
			amount = min(need, maxGrantMiB)
		}
		if amount <= 0 {
			continue
		}
		result = append(result, borrowPart{n, amount})
		need -= amount
		if need == 0 {
			return result
		}
	}
	return nil
}
func (a *agent) borrowClusterLocked(c command) {
	if c.ClusterID != a.cluster.ActiveID || a.connecting != nil || a.stopGeneration != nil || a.team.busy() {
		a.notice = "Check your selected cluster and current sessions."
		return
	}
	if c.Mib == 0 {
		c.Mib = 1
	}
	plan := planBorrow(a.clusterTargetsLocked(0), c.Mib, 8-len(a.out))
	if len(plan) == 0 {
		a.notice = "Not enough available memory in the selected cluster."
		return
	}
	var pending []*session
	batch := randomID()
	for _, part := range plan {
		routes := a.routesLocked(command{Peer: part.target.peer})
		if len(routes) == 0 {
			for _, p := range pending {
				p.cancel()
			}
			a.notice = "A cluster member disconnected. Try again."
			return
		}
		s := a.newSession(part.target.pin, routes[0].link, part.mib, 600)
		s.wire, s.routes, s.Peer, s.Caller = randomID(), routes, part.target.peer, "desktop"
		s.wireCaller, s.wireTrust, s.Reconnect, s.RequestedUnlimited = true, true, true, true
		s.clusterBorrow, s.batch, s.State, s.Workload = true, batch, "waiting", ""
		pending = append(pending, s)
	}
	a.out = append(a.out, pending...)
	a.notice = ""
	for _, s := range pending {
		go a.request(s)
	}
}
