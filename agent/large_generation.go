package main

import (
	"context"
	"encoding/binary"
	"fmt"
	"strings"
	"time"
	"unicode/utf8"
)

// Desktop-only state. Keep the question out of snapshots, logs, discovery
// and SDK replies. The answer exists only until cleared, replaced or quit.
type clusterGeneration struct {
	// Private routing state for the child session. The optional second
	// prompt socket has its own interface-scoped cancellation.
	controlLink, dataLink string
	startedPrompt         bool
	openCodeJob           *openCodeJob
	Model                 string `json:"model"`
	Status                string `json:"status"`
	Details               string `json:"details,omitempty"`
	Text                  string `json:"text"`
	Tokens                int    `json:"tokens"`
	Running               bool   `json:"running"`
}

func (a *agent) cancelGenerationLocked() {
	if a.stopGeneration != nil {
		a.stopGeneration()
	}
}

func (a *agent) generationLocked(c command) {
	if a.caller != "desktop" {
		return
	}
	if c.Op == "stopGeneration" {
		a.cancelGenerationLocked()
		return
	}
	if a.stopGeneration != nil {
		return
	}
	if c.Op == "clearGeneration" {
		a.generation = nil
		return
	}
	if c.Fingerprint != a.me.fingerprint || c.Op != "generateCluster" {
		return
	}
	var m largeModel
	for _, item := range largeModels {
		if item.id == c.CatalogID {
			m = item
		}
	}
	if m.code == 0 {
		return
	}
	g := &clusterGeneration{Model: m.id, openCodeJob: c.openCodeJob}
	previous := a.generation
	a.generation = g
	if len(c.Prompt) > 8192 || c.openCodeJob == nil && len(c.Prompt) > 4096 || strings.TrimSpace(c.Prompt) == "" || !utf8.ValidString(c.Prompt) {
		g.Status = "Enter a short question."
		return
	}
	if !a.settingsReadyLocked() || !a.catalog.allowed(m.id) || !validExpertHelper(a.expert) {
		g.Status = "Enable this model in the full Ramo app on Apple silicon."
		return
	}
	// Freeze routes and a separate TLS allowlist for each attempt. A later
	// discovery update cannot redirect the prompt to another trusted device.
	type attempt struct {
		bridge *sdkBridge
		routes []route
		name   string
	}
	var targets []attempt
	add := func(routes []route, pins map[string]bool, name string) {
		if len(routes) == 0 || len(pins) == 0 {
			return
		}
		b := &sdkBridge{owner: a, catalog: a.catalog, links: map[string]string{}, pins: pins}
		for _, r := range routes {
			b.links[r.link] = a.links[r.link].networkKey(a.me.fingerprint)
		}
		targets = append(targets, attempt{b, routes, name})
	}
	if a.cluster != nil {
		if c.openCodeJob == nil && c.ClusterID != a.cluster.ActiveID {
			g.Status = "The selected cluster changed. Try again."
			return
		}
		for _, n := range a.clusterTargetsLocked(m.code) {
			if c.openCodeJob == nil && c.Peer != "" && c.Peer != n.peer {
				continue
			}
			add(a.routesLocked(command{Peer: n.peer}), map[string]bool{n.pin: false}, n.Name)
		}
	} else {
		pins := map[string]bool{}
		for pin, blocked := range a.known {
			if !blocked && a.me.access[pin] == trustedRule() {
				pins[pin] = false
			}
		}
		add(a.routesLocked(c), pins, "")
	}
	if len(targets) == 0 {
		g.Status = "No available cluster member. Check mutual trust, the model and free memory."
		return
	}
	device := identity{cert: a.me.cert, fingerprint: a.me.fingerprint}
	worker, run := a.worker, a.run
	ctx, stop := context.WithCancel(context.Background())
	a.stopGeneration = stop
	g.Status, g.Running = "Checking both computers…", true
	go func() {
		defer stop()
		status := "Stopped"
		for _, target := range targets {
			if ctx.Err() != nil {
				break
			}
			child := target.bridge.outbound(&device, worker, run)
			a.mu.Lock()
			g.controlLink, g.dataLink, g.Details = "", "", target.name
			a.mu.Unlock()
			status = a.runGeneration(ctx, child, g, m, target.routes, c.Prompt)
			// A partial prompt or answer must never be replayed automatically.
			if g.startedPrompt {
				break
			}
		}
		a.mu.Lock()
		defer a.mu.Unlock()
		if ctx.Err() != nil {
			status = "Stopped"
		}
		g.Status, g.Running = status, false
		a.stopGeneration = nil
		g.openCodeJob.publish(g)
		if g.openCodeJob != nil {
			a.generation = previous
		}
		a.changed()
	}()
}

func (a *agent) displayGeneration(g *clusterGeneration, status string, text string, n int) {
	a.mu.Lock()
	defer a.mu.Unlock()
	g.Status, g.Text, g.Tokens = status, text, n
	g.openCodeJob.publish(g)
	a.changed()
}

func (child *agent) largeSession(ctx context.Context, routes []route) (*session, string) {
	request := command{Op: "request", Id: randomID(), Mib: largeBudgetMiB, Seconds: 600, Workload: "catalog", Cpu: true, Gpu: true, Model: true, Unlimited: true, Reconnect: true}
	requestID := request.Id
	child.mu.Lock()
	child.startReviewLocked(routes, request)
	child.mu.Unlock()
	timeout := time.NewTimer(reviewTime)
	defer timeout.Stop()
	for {
		select {
		case <-ctx.Done():
			return nil, "Stopped"
		case <-timeout.C:
			return nil, "No response from the other computer."
		case <-child.updates:
		}
		child.mu.Lock()
		if child.connecting != nil {
			child.mu.Unlock()
			continue
		}
		if len(child.out) != 1 {
			child.mu.Unlock()
			return nil, "Check mutual trust and at least 2 GiB of available cluster capacity."
		}
		s := child.out[0]
		state, valid := s.State, child.live(s) && s.Reconnect && s.RequestID == requestID && s.Mib == largeBudgetMiB
		request.Op, request.Id = "confirm", s.Id
		if state == "active" {
			valid = valid && s.Trusted && s.Unlimited
		}
		child.mu.Unlock()
		if !valid || state == "offer" {
			return nil, "Both computers must trust each other and allow this model."
		}
		if state == "verify" {
			child.action(request)
		}
		if state == "active" {
			return s, ""
		}
	}
}

// Allocate the larger share of streamed layers to the Mac with more RAM
// for cached files. Never infer a grant from advertised capacity. Each host
// separately checks live headroom, pressure, permission and process footprint.
func largeBoundary(layers byte, local, peer int) byte {
	if local <= 0 || peer <= 0 {
		return layers * 2 / 3
	}
	n := int64(layers)
	split := (n*int64(local) + (int64(local)+int64(peer))/2) / (int64(local) + int64(peer))
	return byte(max(n/4, min(n*3/4, split)))
}

// Phase 0 can negotiate the fixed Vulkan split only on a mutually
// trusted channel. Older requesters reject the new status before sending
// an activation. Ordinary Apple silicon readiness stays unchanged.
func (m largeModel) validPreparation(status byte) bool {
	return status == 1 || status == 2 || status == vulkanReadyStatus && m.code == vulkanModelCode
}

func (a *agent) runGeneration(ctx context.Context, child *agent, g *clusterGeneration, m largeModel, routes []route, prompt string) string {
	started := time.Now()
	reset := func() { child.action(command{Op: "reset"}) }
	detach := context.AfterFunc(ctx, reset)
	defer func() { detach(); reset() }()
	// Prepare only after reciprocal trust was checked on the actual TLS route.
	s, problem := child.largeSession(ctx, routes)
	if s == nil {
		return problem
	}
	g.openCodeJob.setPeer(s.Fingerprint)
	var vulkan bool
	a.displayGeneration(g, "Preparing verified files on both computers…", "", 0)
	for {
		if ctx.Err() != nil || s.ctx.Err() != nil {
			return "Connection ended during preparation."
		}
		if !a.generationAllowed(s.Fingerprint, m.id) {
			return "Model access or trust changed."
		}
		reply, err := child.expertCall(s, m.header(0, 0, 0))
		if err != nil || len(reply) != 2 || !m.validPreparation(reply[1]) {
			return "Check both model permissions. Linux needs DeepSeek BF16 and Ramo 0.37 or later on both computers."
		}
		// The first successful expert call has pinned both channels. A
		// later change to an unrelated interface need not abort this job.
		child.mu.Lock()
		control, data := s.controlLink, s.Route
		child.mu.Unlock()
		a.mu.Lock()
		g.controlLink, g.dataLink = control, data
		a.mu.Unlock()
		status, _ := a.catalog.prepare(s.ctx, m.id)
		if status == 0 {
			return "Check model storage on this Mac and retry preparation."
		}
		if status == 2 && reply[1] != 1 {
			vulkan = reply[1] == vulkanReadyStatus
			break
		}
		select {
		case <-s.ctx.Done():
			return "Connection ended during preparation."
		case <-time.After(time.Second):
		}
	}
	store, ok := a.catalog.store.(largeStore)
	if !ok {
		return "Local model store unavailable."
	}
	f, err := store.OpenVerified(s.ctx, m.id, "tokenizer.json")
	if err != nil {
		return "Verify the model again on this Mac."
	}
	codec, err := newLargeTokenizer(m.code, f)
	f.Close()
	if err != nil {
		return "The tokenizer could not be verified."
	}
	ids, err := codec.encodeGeneration(prompt, g.openCodeJob)
	if err != nil || len(ids) == 0 || len(ids) > maxPrompt {
		return "Use a shorter question without special model markers. Maximum 448 tokens including chat formatting."
	}
	child.mu.Lock()
	network := s.Route
	peer := 0
	if s.Hardware != nil {
		peer = s.Hardware.TotalMiB
	}
	child.mu.Unlock()
	split := largeBoundary(m.layers, a.hardware.TotalMiB, peer)
	if vulkan {
		split = vulkanSplit
		network += " · Vulkan"
	}
	a.displayGeneration(g, fmt.Sprintf("Starting %d layers here and %d on the other computer…", split, m.layers-split), "", 0)
	if _, err := child.expertCall(s, m.header(1, split, uint16(len(ids)-1))); err != nil {
		return "The other computer could not load its layers. Check its model and available memory."
	}
	prefix, err := a.openLarge(s.ctx, m, 0, split, 0)
	if err != nil {
		return "Could not load local layers. Check the model and leave at least 2 GiB above the Mac’s reserve."
	}
	defer func() { prefix.cancel(); <-prefix.done }()
	// While the remote GPU finishes prompt row i, the local GPU computes
	// row i+1. The unbuffered channel bounds speculative work to one row.
	// Generation must wait for the preceding token on the suffix.
	prefill, stopPrefill := context.WithCancel(s.ctx)
	defer stopPrefill()
	if ctx.Err() != nil || !a.generationAllowed(s.Fingerprint, m.id) {
		return "Stopped"
	}
	a.mu.Lock()
	g.startedPrompt = true
	a.mu.Unlock()
	rows := prefix.largePrompt(prefill, ids, m.vocabulary)
	var first, last time.Time
	defer func() {
		a.mu.Lock()
		defer a.mu.Unlock()
		if g.Details != "" {
			g.Details += " · "
		}
		g.Details += fmt.Sprintf("%d layers here · %d remote · %s", split, m.layers-split, network)
		if !first.IsZero() {
			g.Details += fmt.Sprintf(" · first token %.2f s", first.Sub(started).Seconds())
			if g.Tokens > 1 && last.After(first) {
				g.Details += fmt.Sprintf(" · %.2f tokens/s after first", float64(g.Tokens-1)/last.Sub(first).Seconds())
			}
		}
	}()
	answerLimit := maxAnswer
	if job := g.openCodeJob; job != nil && job.limit > 0 {
		answerLimit = min(maxAnswer, job.limit)
	}
	tokens := make([]uint32, 0, answerLimit)
	paired, otherLink, err := child.pairedPrompt(ctx, s, m, split, len(ids), rows,
		func() bool { return a.generationAllowed(s.Fingerprint, m.id) },
		func(n int) {
			a.displayGeneration(g, fmt.Sprintf("Reading question · %d of %d · two links", n, len(ids)), "", 0)
		})
	if err != nil {
		return "Prompt transfer stopped. Check both network connections and model access."
	}
	if paired > 0 {
		network += " + " + otherLink + " for prompt"
	}
	for i := paired; i < len(ids)+answerLimit-1; i++ {
		if ctx.Err() != nil || s.ctx.Err() != nil || !a.generationAllowed(s.Fingerprint, m.id) {
			return "Connection or model access ended."
		}
		var hidden []byte
		if i < len(ids) {
			a.displayGeneration(g, fmt.Sprintf("Reading question · %d of %d", i+1, len(ids)), "", 0)
			hidden = <-rows
		} else {
			hidden, err = prefix.largeStep(binary.LittleEndian.AppendUint32(nil, tokens[len(tokens)-1]), stageRowBytes+1)
		}
		if ctx.Err() != nil || s.ctx.Err() != nil {
			return "Connection or model access ended."
		}
		if err != nil || len(hidden) != stageRowBytes+1 {
			return "Local model stopped. Check available memory."
		}
		if ctx.Err() != nil || !a.generationAllowed(s.Fingerprint, m.id) {
			return "Stopped"
		}
		reply, err := child.expertCall(s, append(m.header(2, split, uint16(i)), hidden[1:]...))
		if err != nil {
			return "The other computer stopped. Check the network and available memory."
		}
		next := binary.LittleEndian.Uint32(reply[1:])
		if i+1 < len(ids) {
			if next != ^uint32(0) {
				return "Unexpected prompt response from the other computer."
			}
			continue
		}
		if next >= m.vocabulary {
			return "The other computer returned an invalid token."
		}
		if codec.stop(next) {
			if len(tokens) == 0 {
				return "The model ended the answer without text."
			}
			return "Complete"
		}
		if next >= uint32(len(codec.pieces)) || codec.pieces[next] == "" {
			return "The other computer returned an unsupported token."
		}
		last = time.Now()
		if first.IsZero() {
			first = last
		}
		tokens = append(tokens, next)
		a.displayGeneration(g, "Writing…", codec.decode(tokens), len(tokens))
	}
	return fmt.Sprintf("Reached the %d-token reply limit.", answerLimit)
}

func (a *agent) generationAllowed(pin, model string) bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.browse && a.trustsLocked(pin) && a.inClusterLocked(pin) && a.catalog.allowed(model)
}

func (e *engine) largePrompt(ctx context.Context, ids []uint32, vocabulary uint32) <-chan []byte {
	rows := make(chan []byte)
	go func() {
		defer close(rows)
		for _, id := range ids {
			if id >= vocabulary || ctx.Err() != nil {
				return
			}
			row, err := e.largeStep(binary.LittleEndian.AppendUint32(nil, id), stageRowBytes+1)
			if err != nil {
				return
			}
			select {
			case rows <- row:
			case <-ctx.Done():
				return
			}
		}
	}()
	return rows
}
