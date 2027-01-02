package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
)

const coderInstruction = "Complete the task in full."

// A large output ceiling alone does not mean the user wants a program.
// Limit extra implementation guidance to explicit code-writing requests.
// For other requests, leave the output format up to the user.
var coderImplementation = regexp.MustCompile(`(?i)\b(implement|refactor|implementa|rifattorizza)\b|\b(write|create|generate|rewrite|scrivi|crea|genera|riscrivi)\b[^.!?\n]{0,80}\b(code|function|method|class|script|program|module|query|codice|funzione|metodo|classe|programma|modulo)\b`)

var coderPython = regexp.MustCompile(`(?i)\bpython(?:3)?\b`)
var coderSorting = regexp.MustCompile(`(?i)\b(sort|sorted|sorting|unsorted|reorder|reordered|reordering|ordina|ordinare|ordinato|ordinati|riordina)\b`)
var coderOriginalOrder = regexp.MustCompile(`(?i)\b((original|initial|source)( input)? (order|positions?|index|indices)|(ordine|posizion[ei]|indic[ei]) (original[ei]|inizial[ei]))\b`)

func coderGenerationTurns(turns []openCodeTurn, limit int) []openCodeTurn {
	return coderGenerationFor(coderModel, turns, limit)
}

// Keep the full token budget for the implementation on the 9B profile.
// Only add the code-only instruction when the user requested that format
// and explicitly ruled out imports. Never rewrite a follow-up conversation.
const coder35Python = "Write a correct and concise Python solution. Follow the requested return types and ordering exactly. Use exactly one short one-line docstring with complexity if requested. No other comments, examples, imports or explanation. Return only code."
const coder35CompactFunction = "Write correct, compact Python. Treat the specification literally, especially invalid inputs, updates and tie-breaking. Use explicit loops and familiar built-ins. Where requested include a single-line docstring with the algorithm and time complexity. Return the function only. No imports, tests or comments."
const coder35LongFunction = "Write a correct and concise Python solution. Follow the requested return types and ordering exactly. Verify each step, including ties, invalid inputs and repeated values. Use exactly one short one-line docstring with complexity if requested. No other comments, examples, imports or explanation. Return only code."

var coderOnlyCode = regexp.MustCompile(`(?i)\b((only (output |return |write )?|(output|return|write) (only |just ))(the )?(python )?(function|code)|(function|code) only)\b`)
var coderNoImports = regexp.MustCompile(`(?i)\b(no|without) (any )?imports\b`)
var coderSingleFunction = regexp.MustCompile(`(?i)\b(?:a|one|single|the) (?:python(?:3)? )?function\b`)

func coder35Guidance(request string, limit int) string {
	if coderSingleFunction.MatchString(request) {
		if limit >= 384 {
			return coder35LongFunction
		}
		if coderBand(limit) == 1 {
			return coder35CompactFunction
		}
	}
	return coder35Python
}

func coderGenerationFor(model string, turns []openCodeTurn, limit int) []openCodeTurn {
	if model == coder35Model && len(turns) == 2 && limit >= 128 {
		request := turns[1].Text
		if coderPython.MatchString(request) && coderImplementation.MatchString(request) &&
			coderOnlyCode.MatchString(request) && coderNoImports.MatchString(request) {
			return []openCodeTurn{{"system", coder35Guidance(request, limit)}, turns[1]}
		}
	}
	if limit < 256 || len(turns) < 2 {
		return turns
	}
	request := turns[len(turns)-1].Text
	implementation := coderImplementation.MatchString(request)
	python := implementation && coderPython.MatchString(request)
	if limit < 384 && !python {
		return turns
	}
	out := append([]openCodeTurn(nil), turns...)
	if implementation {
		out[0].Text = "Complete the task in full. Write clean, correct code using plain loops and built-ins. Preserve original input and carefully handle ordering, ties, duplicates and boundaries. Use a short docstring with complexity if requested. No extra commentary."
		// Avoid losing the input position when a Python implementation
		// processes rows in a different order. A reference to input order
		// alone can describe a separate field unrelated to the sort.
		if limit >= 384 && python && coderSorting.MatchString(request) && coderOriginalOrder.MatchString(request) {
			out[0].Text += " Use enumerate to keep track of indices and an output list initialized with None when needed. Use a set to deduplicate values when requested."
		}
	} else {
		out[0].Text = "Complete the task in full. Follow the user's output instructions exactly. Check your answer before responding. Do not include unrequested code or explanations."
	}
	return out
}

type coderAnswer struct {
	Text             string `json:"text"`
	PromptTokens     int    `json:"prompt_tokens"`
	CompletionTokens int    `json:"completion_tokens"`
	Finish           string `json:"finish"`
}

// Only the dedicated text profile can share a conversation. Both machines
// enforce its shape. Provider and client use the same local instructions.
func validCoderTurns(turns []openCodeTurn) bool {
	if len(turns) < 2 || turns[0] != (openCodeTurn{"system", coderInstruction}) {
		return false
	}
	for _, t := range turns[1:] {
		if t.Role == "system" {
			return false
		}
	}
	_, err := coderMessages(turns, 1)
	return err == nil
}

func coderTranscript(prompt string) ([]openCodeTurn, bool) {
	raw, ok := workerTranscript(strings.TrimPrefix(coderModel, workerPrefix), prompt)
	var turns []openCodeTurn
	if !ok || json.Unmarshal([]byte(raw), &turns) != nil || !validCoderTurns(turns) {
		return nil, false
	}
	return turns, true
}

type coderNode struct {
	engine   *coderEngine
	forecast coderForecast
	quality  coderQuality
	access   string
	provider bool
	running  map[*agentBatch]*coderCall // includes queued requests
	queue    []*coderCall
	occupied map[string]int // empty key for this machine
	cooldown map[string]time.Time
	wake     *time.Timer
}

// A desktop user's opt-in is a separate private file, never a peer command.
// Running an earlier benchmark or placing weights on disk grants no access.
func desktopCoder() *coderNode {
	home, err := os.UserHomeDir()
	if coderModel == "" || err != nil || !filepath.IsAbs(home) {
		return nil
	}
	root := filepath.Join(home, ".ramo-coder")
	slots := 4
	if runtime.GOOS == "linux" && runtime.GOARCH == "amd64" {
		slots = activeCoder.providerSlots(os.Getenv("RAMO_CODER_PARALLEL") == "6", coderVRAM)
	} else if runtime.GOOS != "darwin" || runtime.GOARCH != "arm64" {
		return nil
	}
	server, model := filepath.Join(root, "b13837", "llama-server"), filepath.Join(root, coderFileName)
	if !coderFile(server, true) || !coderFile(model, false) {
		return nil
	}
	node := newCoderNode(newCoderEngine(server, model, slots), filepath.Join(root, activeCoder.access), runtime.GOOS == "linux")
	if !node.provider {
		node.quality = loadCoderQuality(coderModel)
	}
	return node
}

func newCoderNode(e *coderEngine, access string, provider bool) *coderNode {
	return &coderNode{engine: e, access: access, provider: provider, running: map[*agentBatch]*coderCall{}, occupied: map[string]int{}, cooldown: map[string]time.Time{}}
}

func (n *coderNode) permitted(pin string) bool {
	if n == nil || n.provider != (pin != "") {
		return false
	}
	value := "client-v1"
	if pin != "" {
		if !validID(pin, 64) {
			return false
		}
		value = "provide-v1 " + pin
	}
	info, err := os.Lstat(n.access)
	if err != nil || !info.Mode().IsRegular() || info.Mode().Perm()&0077 != 0 || info.Size() != int64(len(value)+1) {
		return false
	}
	b, err := os.ReadFile(n.access)
	return err == nil && string(b) == value+"\n"
}

func (n *coderNode) busy() bool { return n != nil && len(n.running) > 0 }

func (e *coderEngine) warm() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.current == nil || e.current.ctx.Err() != nil {
		return false
	}
	select {
	case <-e.current.ready:
		return e.current.startErr == nil
	default:
		return false
	}
}

// Linux uses dedicated VRAM. Require spare device capacity before loading.
// Reading sysfs proves capacity only. The runtime verifies real GPU offload.
func coderVRAM(required int64) bool {
	for i := 0; i < 16; i++ {
		dir := "/sys/class/drm/card" + strconv.Itoa(i) + "/device/"
		mib := func(name string) int64 {
			b, err := os.ReadFile(dir + name)
			if err != nil {
				return -1
			}
			v, err := strconv.ParseInt(strings.TrimSpace(string(b)), 10, 64)
			if err != nil || v < 0 {
				return -1
			}
			return v / MiB
		}
		total, used := mib("mem_info_vram_total"), mib("mem_info_vram_used")
		if used >= 0 && total-used >= required {
			return true
		}
	}
	return false
}

func (a *agent) coderCapacityLocked(incoming bool) bool {
	n := a.coder
	if n == nil || a.pressureSamples != 0 || hardware.Pressure() {
		return false
	}
	budget := budgetFor(a.hardware.TotalMiB, hardware.AvailableMiB(), false)
	if incoming {
		return !n.engine.paused() && a.riskCapacityLocked(budget) >= 1024 && (n.engine.warm() || n.occupied[""] > 0 || coderVRAM(activeCoder.vram(n.engine.width())))
	}
	if !activeCoder.canReuseMac(budget.MaximumMiB) || metalWorkingSetMiB() < activeCoder.metalMiB {
		return false
	}
	if n.engine.warm() || n.occupied[""] > 0 {
		return true
	}
	return !a.managedRisk() && budget.MaximumMiB >= activeCoder.macMiB || a.managedRisk() && a.riskCapacityLocked(budget) >= activeCoder.macMiB
}

func (a *agent) coderAvailableLocked(pin string) bool {
	return a.coder.permitted(pin) && a.offer && a.trustsLocked(pin) && a.settingsReadyLocked() &&
		a.cluster != nil && !a.cluster.invalid && a.inClusterLocked(pin) && !a.remoteRestartReadyLocked() &&
		a.in == nil && a.stopGeneration == nil && len(a.out) == 0 && a.connecting == nil &&
		(!a.team.busy() || a.coder.busy()) && a.coderCapacityLocked(true)
}

func (a *agent) coderAllowedLocked(c *coderCall) bool {
	if c.batch.ctx.Err() != nil || a.cluster == nil || a.cluster.invalid || a.cluster.ActiveID != c.batch.group || a.pressureSamples != 0 {
		return false
	}
	if c.link != "" {
		return a.offer && a.enabled[c.link] && a.coder.permitted(c.pin) && a.trustsLocked(c.pin) &&
			a.inClusterLocked(c.pin) && a.settingsReadyLocked() && !a.remoteRestartReadyLocked()
	}
	return a.openCode == c.batch.openCodeBridge && a.openCodeReadyLocked() && a.coder.permitted("") &&
		(c.pin == "" || c.batch.group != "" && a.trustsLocked(c.pin) && a.inClusterLocked(c.pin))
}

func (a *agent) checkCoderLocked() {
	if a.coder == nil {
		return
	}
	for b, c := range a.coder.running {
		if !a.coderAllowedLocked(c) {
			a.team.active[b]()
		}
	}
	if a.pressureSamples != 0 || !a.settingsReadyLocked() || !a.coder.provider && !a.coder.permitted("") ||
		a.coder.provider && (!a.offer || !a.coderHasProviderLocked()) {
		a.evictCoderLocked()
	}
	// A predicted completion may be late. Reconsider a held request on
	// the first regular tick after promotion, even on an otherwise idle LAN.
	if q := a.coder.queue; len(q) > 0 && q[0].deferred && time.Since(q[0].queued) >= 2*time.Second {
		a.launchCoderLocked()
	}
}
func (a *agent) coderHasProviderLocked() bool {
	for pin := range a.known {
		if a.coder.permitted(pin) && a.trustsLocked(pin) && a.inClusterLocked(pin) {
			return true
		}
	}
	return false
}

func (a *agent) evictCoderLocked() {
	if a.coder == nil || a.coder.engine == nil {
		return
	}
	e := a.coder.engine
	// Target the current process only. Acquisition joins its exit before
	// starting a replacement, even across a rapid off/on transition.
	e.mu.Lock()
	if r := e.current; r != nil {
		r.stop()
	}
	e.mu.Unlock()
}

// Reserve before the preflight acknowledgement. A peer that has no free
// lane must decline while local fallback is still safe.
func (a *agent) reserveProvidedCoderLocked(scope context.Context, pin, link string) *coderCall {
	n := a.coder
	if !a.coderProviderLocked(scope, link, pin) || !a.coderAvailableLocked(pin) || n.occupied[""] >= n.engine.width() {
		return nil
	}
	a.purgeIdleLocked()
	b := (&openCodeBridge{owner: a}).reserveBatchLocked(scope, 1)
	call := &coderCall{batch: b, pin: pin, link: link}
	n.running[b] = call
	n.occupied[""]++
	return call
}

func (c *coderCall) releaseProvided() {
	a := c.batch.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	a.coder.occupied[""]--
	delete(a.coder.running, c.batch)
	c.batch.closeLocked()
}

// A warm process can expire between scheduling and checkout. Snapshot
// policy under the agent lock and resample physical headroom under the
// engine lock immediately before each cold launch, without nesting locks.
func (c *coderCall) generate(ctx context.Context, turns []openCodeTurn, limit int) (coderAnswer, error) {
	a := c.batch.owner
	a.mu.Lock()
	if !a.coderAllowedLocked(c) {
		a.mu.Unlock()
		return coderAnswer{}, errUnavailable
	}
	total, percent := a.hardware.TotalMiB, 100
	if a.managedRisk() {
		percent = riskPercent(a.cluster.Risk)
	}
	engine := a.coder.engine
	a.mu.Unlock()
	return engine.completeIf(ctx, coderGenerationTurns(turns, limit), limit, func() bool {
		b := budgetFor(total, hardware.AvailableMiB(), hardware.Pressure())
		room := b.MaximumMiB * percent / 100
		if c.link != "" {
			return room >= 1024 && coderVRAM(activeCoder.vram(engine.width()))
		}
		return room >= activeCoder.macMiB && metalWorkingSetMiB() >= activeCoder.metalMiB
	})
}

// Model opt-in never enables HTTP access, edits trust, or installs software.
func (a *agent) setCoderLocked(c command) {
	n := a.coder
	if n == nil || n.provider || a.caller != "desktop" || c.Fingerprint != a.me.fingerprint || c.ModelEnabled == nil || a.me.path == "" {
		return
	}
	if !*c.ModelEnabled {
		if err := os.Remove(n.access); err != nil && !os.IsNotExist(err) {
			a.notice = "Could not save your Qwen Coder setting. Turn off OpenCode to stop access."
			return
		}
		a.checkCoderLocked()
		a.notice = "Qwen Coder is off. Your files stay on this Mac."
		return
	}
	if !a.settingsReadyLocked() || !a.openCodeAllowed() || !a.openCodeEnabled ||
		!replacePrivate(n.access, []byte("client-v1\n")) || !n.permitted("") {
		a.notice = "Enable OpenCode first and check access to the private model folder."
		return
	}
	profile := "ramo-coder"
	if coderModel == coder35Model {
		profile = "ramo-qwen35"
	}
	a.notice = "Select " + profile + " in OpenCode. Independent tasks can use trusted computers in the selected cluster."
}
