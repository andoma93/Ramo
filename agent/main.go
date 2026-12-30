// Only the desktop can send control commands over its inherited pipes.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"maps"
	"math"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
	"github.com/andoma93/Ramo/agent/modelstore"
	"github.com/andoma93/Ramo/agent/scheduler"
)

const MiB = 1 << 20
const reviewTime = 60 * time.Second

type agent struct {
	coder                *coderNode
	q4Loading            *modelstore.Store
	q4Cancel             context.CancelFunc
	q4                   *modelstore.Store
	vulkanSlot           chan struct{}
	idle                 []*idleModel
	team                 *agentTeam
	placements           placementHistory
	cluster              *clusterState
	openCode             *openCodeBridge
	openCodeEnabled      bool
	generation           *clusterGeneration
	stopGeneration       context.CancelFunc
	remoteUpdateCapable  bool
	remoteUpdatesEnabled bool
	remoteUpdate         *remoteUpdate
	nextRemoteUpdate     time.Time
	sdkUsers             int
	sdkSource            *sdkBridge

	diagnosticsEnabled bool

	catalog         *clusterCache
	hardware        hardware.Profile
	pressureSamples int
	sdkEnabled      bool
	bridge          *sdkBridge
	caller          string
	sdkLinks        map[string]string // Non-nil only inside an outbound, desktop-authorized SDK session.
	restorable      bool
	restoring       *networkPreferences
	configID        int
	accessError     string
	pendingAccess   map[string]string // Unsaved revocations, blocks and forget decisions only.
	mu              sync.Mutex
	run             string
	me              *identity
	known           map[string]bool
	links           map[string]*network
	enabled         map[string]bool
	candidates      map[string]*candidate
	slots           chan struct{}
	browse, offer   bool
	limit           int
	notice, worker  string
	vulkan          string // Fixed sibling of the Linux desktop agent, empty on all other platforms.
	vulkanStatus    string
	expert          string // Fixed nested app in the desktop bundle. Empty for SDK processes.
	in              *session
	out             []*session
	ended           map[string]string
	order           []string
	connecting      context.CancelFunc
	updates         chan struct{}
	lastPrompt      time.Time
	lastRSSSample   time.Time
}
type session struct {
	answer          <-chan []byte // one submission per authenticated catalog lease
	clusterBorrow   bool
	batch           string
	promptLinks     *promptLinks // Negotiated only for generation on a trusted catalog lease.
	whole           bool
	wholeSent       bool
	wholePending    byte // Requester is waiting for this public group.
	wholeFailure    byte // Provider sets this just before cancelling the grant.
	wholeMismatchAt wholePosition
	catalogApproved bool
	vulkan          bool // Provider only. Immutable for the entire lease.
	profileSent     bool
	timing          cpuTiming
	sessionView
	ctx         context.Context
	cancel      context.CancelFunc
	deadline    time.Time
	leaseEnd    time.Time // Requester starts its clock when it accepts the final offer.
	wireTrust   bool      // Peer supports the optional v3 trust negotiation.
	wireCaller  bool
	wire        string // Local notification IDs are independent of peer-chosen IDs.
	controlLink string // The data channel may later choose another link.
	routes      []route
	send        chan packet
	worker      *worker
	attempts    int
	attached    bool
	accepted    bool
	nextBlock   uint64
	data        net.Conn
	compute     *engine
	pairCompute *engine // Only the second helper of an admitted pair.
	modelUses   [2]*modelUse
	pairWorkers *sync.WaitGroup
	pairRelease chan struct{}
	pairClosing bool
	remember    *accessRule // Commit only after the accepted worker is ready.
	scoped      bool        // Keep all provider-side connections on the reviewed link.
	bank        expertBank
	uploadCheck time.Time
}

func newAgent(me *identity, path string) *agent {
	// Each agent reads a fresh copy of the local pairing decisions.
	local := *me
	me = &local
	profile := hardware.Detect()
	initial := budgetFor(profile.TotalMiB, profile.AvailableMiB, false)
	a := &agent{hardware: profile, me: me, run: randomID(), known: me.peers(), links: inventory(), limit: min(1024, max(1, initial.RecommendedMiB)),
		worker: path, ended: make(map[string]string), updates: make(chan struct{}, 1), slots: make(chan struct{}, 16)}
	a.resetLocked("")
	if a.known == nil {
		a.notice = "Cannot read local pairing decisions. Sharing is disabled."
	}
	return a
}
func (a *agent) changed() {
	select {
	case a.updates <- struct{}{}:
	default:
	}
}
func (a *agent) newSession(pin, link string, mib, seconds int) *session {
	ctx, cancel := context.WithCancel(context.Background())
	_, known := a.known[pin]
	return &session{sessionView: sessionView{Id: randomID(), Fingerprint: pin, Known: known, Route: link, Mib: mib, Seconds: seconds},
		ctx: ctx, cancel: cancel, controlLink: link, deadline: time.Now().Add(reviewTime), send: make(chan packet, 4)}
}
func (a *agent) live(s *session) bool {
	return s != nil && (s == a.in || slices.Contains(a.out, s)) && s.ctx.Err() == nil &&
		((s.Unlimited && s.deadline.IsZero()) || time.Now().Before(s.deadline))
}
func (a *agent) endLocked(s *session, reason string) {
	if s == nil || (s != a.in && !slices.Contains(a.out, s)) {
		return
	}
	if s == a.in {
		if s.pairWorkers != nil {
			a.stopAgentPairLocked(s, reason)
			return
		}
		if s.whole && s.wholeSent {
			reason = "Public benchmark order completed. Memory released."
		}
		a.in = nil
	} else {
		index := slices.Index(a.out, s)
		a.out = slices.Delete(a.out, index, index+1)
	}
	s.cancel()
	if s.batch != "" {
		for _, part := range slices.Clone(a.out) {
			if part.batch == s.batch {
				part.batch = ""
				a.endLocked(part, reason)
			}
		}
	}
	if len(a.order) >= 32 {
		delete(a.ended, a.order[0])
		a.order = a.order[1:]
	}
	a.ended[s.Id] = reason
	a.order = append(a.order, s.Id)
	a.notice = reason
	a.changed()
}
func (a *agent) end(s *session, reason string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.endLocked(s, reason)
}

func (a *agent) rememberLocked(s *session) {
	if s == a.in && s.Caller == "temporary" {
		return
	}
	if a.sdkLinks != nil {
		return // Only the desktop can update the computer's pairings.
	}
	if (s.Known && s.remember == nil) || a.accessError != "" {
		return
	}
	next := *a.me
	db := maps.Clone(a.known)
	db[s.Fingerprint] = false
	if s.remember != nil {
		next.access = maps.Clone(a.me.access)
		next.access[s.Fingerprint] = *s.remember
		s.remember = nil
	}
	if !next.save(db) {
		a.disableAccessLocked("Decision not saved. Automatic approvals paused. Check storage before quitting. Earlier permissions may return after restart.")
		return
	}
	a.useDecisionsLocked(&next, db)
	s.Known = true
}
func (a *agent) snapshot() screen {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.applyRiskLocked()
	v := screen{Cluster: a.clusterViewLocked(), CallerPersistent: a.sdkLinks != nil, Budget: a.currentBudgetLocked(), Hardware: a.hardware, Connecting: a.connecting != nil, Alias: alias(a.run), Fingerprint: a.me.fingerprint, Persistent: a.me.path != "", Browse: a.browse, Offer: a.offer, Limit: a.limit,
		Links: []linkView{}, Peers: []peerView{}, Known: []person{}, Notice: a.notice}
	v.Hardware.AvailableMiB = v.Budget.AvailableMiB
	v.ConfigID = a.configID
	if a.caller == "desktop" {
		v.ClusterModels = a.catalog.view()
		v.Vulkan = a.vulkanStatus
		v.OpenCode = a.openCodeViewLocked()
		if a.generation != nil {
			g := *a.generation
			if g.openCodeJob != nil {
				g.Text = ""
				g.openCodeJob = nil
			}
			v.Generation = &g
		}
	}
	v.SDKComputer = a.sdkLinks != nil
	v.SupportsReconnect = v.SDKComputer
	if a.caller == "desktop" && a.me.path != "" {
		if a.remoteUpdateCapable {
			a.checkRemoteUpdateLocked()
			enabled := a.remoteUpdatesEnabled
			v.RemoteUpdatesEnabled = &enabled
			if u := a.remoteUpdate; u != nil {
				view := u.remoteUpdateView
				v.RemoteUpdate = &view
			}
		}
		diagnostics := a.diagnosticsEnabled
		v.DiagnosticsEnabled = &diagnostics
		enabled := a.sdkEnabled
		v.SDKEnabled, v.SDKActive = &enabled, a.bridge != nil
	}
	v.AccessError, v.RetryAccess = a.accessError, len(a.pendingAccess) > 0
	if v.AccessError != "" {
		if strings.HasPrefix(a.notice, "Network settings could not be saved.") {
			v.AccessError += " " + a.notice
		}
		v.Notice = v.AccessError
	}
	for id, n := range a.links {
		if !a.sdkLinkAllowed(id, n) {
			continue
		}
		v.Links = append(v.Links, linkView{id, n.title(), a.enabled[id], n.displayAddress(), n.port, n.auto})
	}
	if a.sdkLinks == nil {
		for k, b := range a.known {
			p := person{Fingerprint: k, Blocked: b}
			if rule, ok := a.me.access[k]; ok && !b {
				p.Access = &rule.accessView
			}
			v.Known = append(v.Known, p)
		}
	}
	for id, p := range a.candidates {
		if time.Since(p.last) > 33*time.Second {
			delete(a.candidates, id)
			continue
		}
		item := p.peerView
		if v.Cluster != nil {
			for _, node := range v.Cluster.Nodes {
				if node.Online && node.Peer == id {
					item.Name = node.Name
					break
				}
			}
		}
		item.Links = []string{}
		for r, t := range p.routes {
			if time.Now().After(t) {
				delete(p.routes, r)
				continue
			}
			if !slices.Contains(item.Links, r.link) {
				item.Links = append(item.Links, r.link)
			}
		}
		slices.Sort(item.Links)
		item.Available = len(item.Links) > 0
		v.Peers = append(v.Peers, item)
	}
	slices.SortFunc(v.Links, func(x, y linkView) int { return strings.Compare(x.Id, y.Id) })
	slices.SortFunc(v.Peers, func(x, y peerView) int { return strings.Compare(x.Id, y.Id) })
	slices.SortFunc(v.Known, func(x, y person) int { return strings.Compare(x.Fingerprint, y.Fingerprint) })
	view := func(s *session) *sessionView {
		if s == nil {
			return nil
		}
		u := s.sessionView
		u.ClusterBorrow = s.clusterBorrow
		u.WholeJob = s.whole
		if u.State != "active" && u.State != "testing" && u.State != "offer" {
			u.Unlimited = false
		}
		// In an offer, Unlimited describes the proposed lease. The
		// decision itself always has a bounded review window.
		if !u.Unlimited || u.State == "offer" {
			u.Remaining = max(0, int(math.Ceil(time.Until(s.deadline).Seconds())))
		}
		return &u
	}
	v.Incoming = view(a.in)
	v.Outgoings = make([]sessionView, 0, len(a.out))
	for _, s := range a.out {
		v.Outgoings = append(v.Outgoings, *view(s))
	}
	if len(v.Outgoings) > 0 {
		v.Outgoing = &v.Outgoings[0]
	}
	v.Ended = maps.Clone(a.ended)
	return v
}
func (a *agent) tick() {
	available := hardware.AvailableMiB()
	a.mu.Lock()
	a.hardware.AvailableMiB = available
	defer a.mu.Unlock()
	a.applyPressureLocked(available)
	a.checkCoderLocked()
	a.checkIdleLocked(available)
	if a.diagnosticsEnabled && !a.diagnosticsAllowed() {
		a.diagnosticsEnabled = false
	}
	if s := a.in; s != nil && s.whole {
		switch {
		case !a.wholeAllowedLocked(s):
			a.endLocked(s, "Public benchmark access ended.")
		case a.pressureSamples != 0:
			a.endLocked(s, wholeFailureNotice(s.bank.wholeOrder, int(s.bank.wholePhase), errWholeCapacity))
		}
	}
	if a.in != nil && (a.in.Automatic || a.in.Trusted) && !a.me.current() {
		a.disableAccessLocked("Saved decisions changed. Automatic access stopped. Reopen Ramo to review.")
	}
	a.refreshLocked()
	a.resumeNetworksLocked()
	a.refreshClusterLocked()
	a.checkRemoteUpdateLocked()
	a.syncSDKLocked()
	a.syncOpenCodeLocked()
	for _, s := range append([]*session{a.in}, a.out...) {
		if s != nil && !a.live(s) {
			a.endLocked(s, "Time expired. Request again.")
		}
	}
	a.changed()
}

func validTerms(mib, seconds int) bool {
	return mib >= 1 && mib <= maxGrantMiB && seconds >= 1 && seconds <= 600
}
func (a *agent) action(c command) {
	a.mu.Lock()
	defer a.mu.Unlock()
	defer a.changed()
	defer a.syncSDKLocked()
	defer a.syncOpenCodeLocked()
	defer a.checkRemoteUpdateLocked()
	if a.remoteRestartReadyLocked() {
		switch c.Op {
		case "borrowCluster", "generateCluster", "enableAndPrepare", "request", "manual", "prepareClusterModel", "importClusterModel", "removeClusterModel":
			a.notice = "Ramo is preparing to restart. Try again after the update."
			return
		}
	}
	switch c.Op {
	case "setNodeName", "setRisk", "saveCluster", "deleteCluster", "selectCluster", "borrowCluster":
		a.clusterActionLocked(c)
		return
	case "serveCluster":
		// Explicitly selected, provider-only service. Never seed desktop browsing.
		if a.cluster != nil && (a.restorable || a.cluster.Managed && !a.browse) && !a.cluster.invalid && a.settingsReadyLocked() && len(c.Links) == 1 && c.Fingerprint == a.me.fingerprint && a.links[c.Links[0]] != nil {
			a.restorable = false
			a.cluster.Managed = true
			a.applyRiskLocked()
			a.configureLocked(command{Op: "configure", Links: c.Links, Offer: true, Limit: max(1, a.riskLimitLocked())})
		}
		return
	case "setCoder":
		a.setCoderLocked(c)
		return
	case "setOpenCode":
		a.setOpenCodeLocked(c)
		return
	case "setRemoteUpdates":
		a.setRemoteUpdatesLocked(c)
		return
	case "beginRemoteUpdate", "prepareRemoteRestart", "finishRemoteUpdate":
		a.advanceRemoteUpdateLocked(c)
		return
	case "setDiagnostics":
		a.setDiagnosticsLocked(c)
		return
	case "stopWholeBenchmark":
		a.stopWholeLocked(c)
		return
	case "generateCluster", "stopGeneration", "clearGeneration":
		a.generationLocked(c)
		return
	case "enableAndPrepare", "setClusterModel", "prepareClusterModel", "importClusterModel", "cancelClusterModel", "removeClusterModel":
		a.changeCatalogLocked(c)
		return
	}
	if c.Op == "setSDK" {
		a.setSDKLocked(c)
		return
	}
	if c.Op == "restore" {
		if a.restorable {
			a.restorable = false
			a.restoreManagedLocked()
		}
		return
	}
	if c.Op == "configure" || c.Op == "reset" {
		a.restorable, a.restoring = false, nil
	}
	if (c.Op == "reset" || c.Op == "configure") && c.ConfigID > 0 {
		a.configID = c.ConfigID
	}
	if c.Op == "reset" {
		a.resetLocked("Sharing stopped. Select a trusted link again.")
		if c.SaveSettings {
			a.saveSettingsLocked()
		}
		return
	}
	if a.known == nil {
		if c.Op == "configure" && c.SaveSettings {
			a.saveSettingsLocked()
		}
		return
	}
	switch c.Op {
	case "trust":
		a.trustLocked(c.Fingerprint)
		return
	case "configure":
		a.configureManagedLocked(c)
		if c.SaveSettings {
			a.saveSettingsLocked()
		}
		return
	case "forget", "block", "revokeAccess":
		if !validID(c.Fingerprint, 64) {
			return
		}
		for _, s := range append([]*session{a.in}, a.out...) {
			if s != nil && s.Fingerprint == c.Fingerprint && (s == a.in || s.clusterBorrow || c.Op != "revokeAccess") {
				a.endLocked(s, "Access ended by the owner.")
			}
		}
		a.cancelGenerationLocked()
		a.restrictLocked(c)
		a.removeMemberLocked(c.Fingerprint)
		return
	case "retryAccess":
		a.retryAccessLocked()
		return
	case "request", "manual":
		if mlxWorkload(c.Workload) {
			a.notice = "Use the local SDK to request Qwen3 inference."
			return
		}
		if len(a.out) >= 8 || a.connecting != nil {
			a.notice = "Wait for the connection check or close a provider. The limit is eight."
			return
		}
		if c.Mib == 0 {
			c.Mib = 256
		}
		if c.Seconds == 0 {
			c.Seconds = 600
		}
		if !validTerms(c.Mib, c.Seconds) {
			a.notice = fmt.Sprintf("Choose 1–%d MiB and 1–600 seconds.", maxGrantMiB)
			return
		}
		if !c.permits(c.Workload, c.Adaptive, c.Mib) {
			a.notice = "Unsupported workload or missing model and CPU consent."
			return
		}
		routes := a.routesLocked(c)
		if len(routes) == 0 {
			if p := a.candidates[c.Peer]; c.Op == "request" && p != nil && !p.Compatible {
				a.notice = "Incompatible Ramo protocol. Both computers must use v" + protocolVersion + "."
			} else {
				a.notice = "Select an available private address and port on an enabled local link."
			}
			return
		}
		a.startReviewLocked(routes, c)
		return
	}
	s := a.outgoingLocked(c.Id)
	if a.in != nil && a.in.Id == c.Id {
		s = a.in
	}
	if s == nil || s.Id != c.Id || !a.live(s) {
		a.notice = "This request is no longer available."
		return
	}
	if c.Op == "confirm" || c.Op == "allow" || c.Op == "accept" {
		if !c.permits(s.Workload, s.Adaptive, s.Mib) {
			a.notice = "Check this workload and explicitly approve its permissions."
			return
		}
	}
	switch {
	case c.Op == "close":
		a.purgeIdleLocked()
		a.endLocked(s, "Access ended by the owner.")
	case c.Op == "confirm" && s != a.in && s.State == "verify":
		s.State = "waiting"
		s.deadline = time.Now().Add(reviewTime)
		go a.request(s)
	case c.Op == "allow" && s == a.in && s.State == "pending":
		a.approveLocked(s, c, false)
	case c.Op == "accept" && s != a.in && s.State == "offer":
		s.acceptOfferLocked()
	case c.Op == "schedule" && s != a.in && s.State == "active":
		goal := scheduler.Goal(c.Goal)
		if s.Workload != "moe" || !goal.Valid() || !c.permits(s.Workload, s.Adaptive, s.Mib) {
			a.notice = "Check the CPU and model permissions and scheduling goal."
			return
		}
		s.State = "testing"
		s.Result = ""
		s.Progress = 0
		go a.demoSchedule(s, goal)
	case c.Op == "test" && s != a.in && s.State == "active" && s.batch == "":
		if (s.Workload != "" && s.Workload != "moe") || c.Repetitions < 0 || c.Repetitions > 20 {
			return
		}
		s.State = "testing"
		s.Result = ""
		s.Progress = 0
		if s.Workload == "moe" {
			if c.Repetitions == 0 {
				c.Repetitions = 3
			}
			go a.demoCompute(s, c.Repetitions)
		} else {
			s.nextBlock++
			go a.exercise(s, s.nextBlock)
		}
	}
}

func (a *agent) runDesktop(input io.Reader, output io.Writer) {
	updates := json.NewEncoder(output)
	closed := make(chan struct{})
	go func() {
		defer close(closed)
		scan := bufio.NewScanner(input)
		for scan.Scan() {
			var c command
			if strictJSON(scan.Bytes(), &c) == nil {
				a.action(c)
			}
		}
	}()
	defer a.action(command{Op: "reset"})
	clock := time.NewTicker(time.Second)
	defer clock.Stop()
	a.changed()
	for {
		select {
		case <-closed:
			return
		case <-clock.C:
			a.sampleWorkerRSS()
			a.tick()
		case <-a.updates:
			if updates.Encode(a.snapshot()) != nil {
				return
			}
		}
	}
}
func main() {
	log.SetOutput(io.Discard)
	path, err := os.Executable()
	if err != nil {
		os.Exit(1)
	}
	name := "ramo-worker"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	workerPath := filepath.Join(filepath.Dir(path), name)
	if len(os.Args) > 1 {
		switch os.Args[1] {
		case "--benchmark-qwen":
			os.Exit(wholeCommand(path, os.Args[2:], os.Stdout, os.Stderr))
		case "--sdk":
			if len(os.Args) != 2 {
				os.Exit(2)
			}
			a := newAgent(loadRecord(generate()), workerPath)
			a.caller = "temporary"
			a.runSDK(os.Stdin, os.Stdout)
		case "--sdk-computer":
			if len(os.Args) != 2 {
				os.Exit(2)
			}
			dir, err := os.UserConfigDir()
			if err != nil || relaySDK(filepath.Join(dir, "Ramo"), os.Stdin, os.Stdout) != nil {
				os.Exit(3)
			}
		case "--inference-worker":
			os.Exit(childMain(os.Args[2:]))
		default:
			os.Exit(2)
		}
		return
	}
	a := newAgent(device(), workerPath)
	a.restorable = true
	a.caller = "desktop"
	if a.me.path == "" {
		a.caller = "temporary"
	}
	a.catalog = newDesktopCache(a.me, a.changed, runtime.GOOS == "linux")
	a.cluster = loadClusters(a.me)
	a.sdkEnabled = a.sdkAllowed()
	a.diagnosticsEnabled = a.diagnosticsAllowed()
	a.remoteUpdateCapable = runtime.GOOS == "darwin"
	a.remoteUpdatesEnabled = a.remoteUpdatesAllowed()
	a.expert = bundledExpert(path)
	a.openCodeEnabled = a.openCodeAllowed()
	a.initVulkan(path)
	a.coder = desktopCoder()
	if a.coder != nil {
		defer a.coder.engine.close()
	}
	if a.expert != "" && a.vulkan == "" {
		a.prepareRoutedLocked()
	}
	a.runDesktop(os.Stdin, os.Stdout)
}

func (a *agent) outgoingLocked(id string) *session {
	for _, s := range a.out {
		if id == s.Id {
			return s
		}
	}
	return nil
}
