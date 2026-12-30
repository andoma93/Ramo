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
	local                 bool
	requested             time.Time
	openCodeJob           *openCodeJob
	Model                 string `json:"model"`
	Status                string `json:"status"`
	Details               string `json:"details,omitempty"`
	Text                  string `json:"text"`
	Tokens                int    `json:"tokens"`
	Running               bool   `json:"running"`
}

func (a *agent) cancelGenerationLocked() {
	a.purgeIdleLocked()
	if a.team != nil {
		a.team.cancelLocked()
	}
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
	if a.stopGeneration != nil || a.team.busy() {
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
	g := &clusterGeneration{requested: time.Now(), Model: m.id, openCodeJob: c.openCodeJob}
	previous := a.generation
	a.generation = g
	if len(c.Prompt) > 8192 || c.openCodeJob == nil && len(c.Prompt) > 4096 || strings.TrimSpace(c.Prompt) == "" || !utf8.ValidString(c.Prompt) {
		g.Status = "Enter a short question."
		return
	}
	if a.in != nil {
		g.Status = "Wait for the current sharing session to finish."
		return
	}
	if !a.settingsReadyLocked() || !a.catalog.allowed(m.id) || !validExpertHelper(a.expert) {
		g.Status = "Enable this model in the full Ramo app on Apple silicon."
		return
	}
	a.evictCoderLocked()
	// Freeze routes and a separate TLS allowlist for each attempt. A later
	// discovery update cannot redirect the prompt to another trusted device.
	var targets []generationAttempt
	automatic := c.openCodeJob != nil || c.Peer == ""
	clustered := a.cluster != nil
	local := automatic && a.localModelLocked(m.id)
	add := func(routes []route, pins map[string]bool, node clusterRoute) {
		if len(routes) == 0 || len(pins) == 0 {
			return
		}
		b := &sdkBridge{owner: a, catalog: a.catalog, links: map[string]string{}, pins: pins}
		for _, r := range routes {
			b.links[r.link] = a.links[r.link].networkKey(a.me.fingerprint)
		}
		targets = append(targets, generationAttempt{bridge: b, routes: routes, node: node})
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
			add(a.routesLocked(command{Peer: n.peer}), map[string]bool{n.pin: false}, n)
		}
	} else {
		pins := map[string]bool{}
		for pin, blocked := range a.known {
			if !blocked && a.me.access[pin] == trustedRule() {
				pins[pin] = false
			}
		}
		add(a.routesLocked(c), pins, clusterRoute{})
	}
	if len(targets) == 0 && !local {
		g.Status = "No available cluster member. Check mutual trust, the model and free memory."
		return
	}
	device := identity{cert: a.me.cert, fingerprint: a.me.fingerprint}
	worker, run := a.worker, a.run
	ctx, stop := context.WithCancel(context.Background())
	a.stopGeneration = stop
	g.Status, g.Running = "Checking available memory and models…", true
	go func() {
		defer stop()
		status := "Leave 4 GiB above the Mac’s reserve or connect a cluster member."
		input := &generationInput{prompt: c.Prompt}
		if local {
			if _, err := a.catalog.verifyInstalled(ctx, m.id, true); err == nil {
				if problem := a.loadInput(ctx, g, m, input); problem != "" {
					status, targets = problem, nil
				} else {
					if a.localHeadroom(m) {
						targets = append(targets, generationAttempt{local: true})
					}
				}
			} else {
				status = "Check model storage on this Mac and retry preparation."
			}
		}
		if clustered && automatic {
			targets = a.generationPlan(targets, m, len(input.ids), g.limit())
		}
		for i, target := range targets {
			if ctx.Err() != nil {
				break
			}
			a.mu.Lock()
			g.local = target.local
			g.controlLink, g.dataLink, g.Details = "", "", target.node.Name
			a.mu.Unlock()
			g.openCodeJob.setPeer("")
			key := placementKey{m.code, target.node.peer}
			var cost generationCost
			start := time.Now()
			if target.local {
				status = a.runLocal(ctx, g, m, input, start, &cost)
			} else {
				child := target.bridge.outbound(&device, worker, run)
				fallback := false
				for _, next := range targets[i+1:] {
					fallback = fallback || next.local
				}
				status = a.runGeneration(ctx, child, g, m, target, fallback, input, start, &cost)
			}
			if ctx.Err() == nil && (key.peer != "" || target.local) {
				if cost.prefill > 0 {
					a.observePlacement(key, cost)
				} else {
					a.observePlacement(key, generationCost{failed: true})
				}
			}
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
	return child.modelSession(ctx, routes, largeBudgetMiB)
}

func (child *agent) modelSession(ctx context.Context, routes []route, mib int) (*session, string) {
	if mib != largeBudgetMiB && mib != agentPairBudgetMiB {
		return nil, "Invalid model reservation."
	}
	request := command{Op: "request", Id: randomID(), Mib: mib, Seconds: 600, Workload: "catalog", Cpu: true, Gpu: true, Model: true, Unlimited: true, Reconnect: true}
	requestID := request.Id
	child.mu.Lock()
	if ctx.Err() != nil {
		child.mu.Unlock()
		return nil, "Stopped"
	}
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
		state, valid := s.State, child.live(s) && s.Reconnect && s.RequestID == requestID && s.Mib == mib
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

type generationInput struct {
	prompt string
	ids    []uint32
	codec  *largeTokenizer
}

func (g *clusterGeneration) limit() int {
	if job := g.openCodeJob; job != nil && job.limit > 0 {
		return min(maxAnswer, job.limit)
	}
	return maxAnswer
}

func (a *agent) loadInput(ctx context.Context, g *clusterGeneration, m largeModel, input *generationInput) string {
	if input.codec != nil {
		return ""
	}
	store, ok := a.catalog.store.(largeStore)
	if !ok {
		return "Local model store unavailable."
	}
	f, err := store.OpenVerified(ctx, m.id, "tokenizer.json")
	if err != nil {
		return "Verify the model again on this Mac."
	}
	codec, err := newLargeTokenizer(m.code, f)
	f.Close()
	if err != nil {
		return "The tokenizer could not be verified."
	}
	ids, err := codec.encodeGeneration(input.prompt, g.openCodeJob)
	if err != nil || len(ids) == 0 || len(ids) > maxPrompt {
		return "Use a shorter question without special model markers. Maximum 448 tokens including chat formatting."
	}
	input.codec, input.ids, input.prompt = codec, ids, ""
	return ""
}

func (a *agent) runLocal(ctx context.Context, g *clusterGeneration, m largeModel, input *generationInput, started time.Time, cost *generationCost) string {
	if !a.generationAllowed("", m.id) || !a.localHeadroom(m) {
		return "Check model access and free memory on this Mac."
	}
	split := m.localBoundary()
	a.displayGeneration(g, "Starting on this Mac…", "", 0)
	prefix, err := a.openLarge(ctx, m, 0, split, 0, nil)
	if err != nil {
		return "The local model could not start. Check model access and free memory."
	}
	stages := []*modelUse{prefix}
	defer func() { a.finishLocal(cost.prefill > 0, stages...) }()
	suffix, err := a.openLarge(ctx, m, split, m.layers, uint16(len(input.ids)-1), nil)
	if err != nil {
		return "The local model could not start its second stage. Check free memory."
	}
	stages = append(stages, suffix)
	return a.driveGeneration(ctx, g, m, input, split, prefix.engine, suffix.engine, nil, nil, "", started, cost)
}

func (a *agent) runGeneration(ctx context.Context, child *agent, g *clusterGeneration, m largeModel, target generationAttempt, fallback bool, input *generationInput, started time.Time, cost *generationCost) string {
	reset := func() { child.action(command{Op: "reset"}) }
	detach := context.AfterFunc(ctx, reset)
	defer func() { detach(); reset() }()
	// Prepare only after reciprocal trust was checked on the actual TLS route.
	s, problem := child.largeSession(ctx, target.routes)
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
		metrics := append([]linkMetric(nil), s.Metrics...)
		child.mu.Unlock()
		a.mu.Lock()
		g.controlLink, g.dataLink = control, data
		a.mu.Unlock()
		if fallback && (reply[1] == 1 || a.preferLocal(m, len(input.ids), g.limit(), target, metrics)) {
			return "This Mac is ready sooner."
		}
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
	if problem := a.loadInput(s.ctx, g, m, input); problem != "" {
		return problem
	}
	ids := input.ids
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
	prefix, err := a.openLarge(s.ctx, m, 0, split, 0, nil)
	if err != nil {
		return "Could not load local layers. Check the model and leave at least 2 GiB above the Mac’s reserve."
	}
	defer func() { a.finishLocal(ctx.Err() == nil && cost.prefill > 0, prefix) }()
	return a.driveGeneration(ctx, g, m, input, split, prefix.engine, nil, child, s, network, started, cost)
}

// Keep one ordered decode path for local and distributed inference. The
// suffix can process a prompt row while the prefix computes the next one.
func (a *agent) driveGeneration(ctx context.Context, g *clusterGeneration, m largeModel, input *generationInput, split byte, prefix, suffix *engine, child *agent, s *session, network string, started time.Time, cost *generationCost) string {
	ids, codec := input.ids, input.codec
	run, pin := ctx, ""
	if s != nil {
		run, pin = s.ctx, s.Fingerprint
	}
	allowed := func() bool { return ctx.Err() == nil && run.Err() == nil && a.generationAllowed(pin, m.id) }
	prefill, stopPrefill := context.WithCancel(run)
	defer stopPrefill()
	if !allowed() {
		return "Stopped"
	}
	a.mu.Lock()
	g.startedPrompt = true
	a.mu.Unlock()
	ready := time.Now()
	rows := prefix.largePrompt(prefill, ids, m.vocabulary)
	var first, last time.Time
	defer func() {
		a.mu.Lock()
		defer a.mu.Unlock()
		if g.Details != "" {
			g.Details += " · "
		}
		if s == nil {
			g.Details += fmt.Sprintf("This Mac · %d + %d layers", split, m.layers-split)
		} else {
			g.Details += fmt.Sprintf("%d layers here · %d remote · %s", split, m.layers-split, network)
		}
		if !first.IsZero() {
			g.Details += fmt.Sprintf(" · first token %.2f s", first.Sub(g.requested).Seconds())
			if g.Tokens > 1 && last.After(first) {
				g.Details += fmt.Sprintf(" · %.2f tokens/s after first", float64(g.Tokens-1)/last.Sub(first).Seconds())
			}
		}
	}()
	answerLimit := g.limit()
	tokens := make([]uint32, 0, answerLimit)
	complete := func(status string) string {
		cost.setup = ready.Sub(started)
		cost.prefill = max(time.Nanosecond, first.Sub(ready)/time.Duration(len(ids)))
		if len(tokens) > 1 {
			cost.decode = last.Sub(first) / time.Duration(len(tokens)-1)
		}
		return status
	}
	var err error
	paired := 0
	if s != nil {
		var otherLink string
		paired, otherLink, err = child.pairedPrompt(ctx, s, m, split, len(ids), rows, allowed, func(n int) {
			a.displayGeneration(g, fmt.Sprintf("Reading question · %d of %d · two links", n, len(ids)), "", 0)
		})
		if paired > 0 {
			network += " + " + otherLink + " for prompt"
		} else if err == nil {
			paired, err = child.singlePrompt(ctx, s, m, split, len(ids), rows, allowed, func(n int) {
				a.displayGeneration(g, fmt.Sprintf("Reading question · %d of %d", n, len(ids)), "", 0)
			})
		}
		if err != nil {
			return "Prompt transfer stopped. Check the network and model access."
		}
	}
	for i := paired; i < len(ids)+answerLimit-1; i++ {
		if !allowed() {
			return "Connection or model access ended."
		}
		var hidden []byte
		if i < len(ids) {
			a.displayGeneration(g, fmt.Sprintf("Reading question · %d of %d", i+1, len(ids)), "", 0)
			hidden = <-rows
		} else {
			hidden, err = prefix.largeStep(binary.LittleEndian.AppendUint32(nil, tokens[len(tokens)-1]), stageRowBytes+1)
		}
		if ctx.Err() != nil || run.Err() != nil {
			return "Connection or model access ended."
		}
		if err != nil || len(hidden) != stageRowBytes+1 {
			return "Local model stopped. Check available memory."
		}
		if !allowed() {
			return "Stopped"
		}
		var reply []byte
		if s == nil {
			reply, err = suffix.largeStep(hidden[1:], 5)
		} else {
			reply, err = child.expertCall(s, append(m.header(2, split, uint16(i)), hidden[1:]...))
		}
		if err != nil || len(reply) != 5 || reply[0] != 1 {
			if s == nil {
				return "Local model stopped. Check available memory."
			}
			return "The other computer stopped. Check the network and available memory."
		}
		if !allowed() {
			return "Stopped"
		}
		next := binary.LittleEndian.Uint32(reply[1:])
		if i+1 < len(ids) {
			if next != ^uint32(0) {
				return "Unexpected prompt response from the model."
			}
			continue
		}
		if next >= m.vocabulary {
			return "The model returned an invalid token."
		}
		if codec.stop(next) {
			if len(tokens) == 0 {
				return "The model ended the answer without text."
			}
			status := complete("Complete")
			// A stop token also required one full decode step. This gives
			// short answers a usable estimate without counting EOS as text.
			if len(tokens) == 1 {
				cost.decode = time.Since(first)
			}
			return status
		}
		if next >= uint32(len(codec.pieces)) || codec.pieces[next] == "" {
			return "The model returned an unsupported token."
		}
		last = time.Now()
		if first.IsZero() {
			first = last
		}
		tokens = append(tokens, next)
		a.displayGeneration(g, "Writing…", codec.decode(tokens), len(tokens))
	}
	return complete(fmt.Sprintf("Reached the %d-token reply limit.", answerLimit))
}

func (a *agent) generationAllowed(pin, model string) bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	if pin == "" {
		return a.cluster != nil && !a.cluster.invalid && a.browse && a.settingsReadyLocked() && a.catalog.allowed(model)
	}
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
