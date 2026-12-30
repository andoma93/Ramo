package main

import (
	"context"
	"encoding/binary"
	"errors"
	"regexp"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/andoma93/Ramo/agent/dispatch"
)

// Batches and OpenCode requests share a bounded queue. Track live local
// helpers across checkouts without retaining any task or conversation.
type agentTeam struct {
	streams     map[string]*continuousGrant
	queue       *dispatch.Queue
	preparing   chan struct{}
	active      map[*agentBatch]context.CancelFunc
	outstanding int
	local       int
	metal       map[*modelProcess]bool
	reserved    map[string]time.Time
}
type agentBatch struct {
	*openCodeBridge
	ctx   context.Context
	group string
	size  int
	id    string
	joins map[string]chan peerPartner
}

func (t *agentTeam) busy() bool { return t != nil && len(t.active) > 0 }
func (t *agentTeam) cancelLocked() {
	for _, cancel := range t.active {
		cancel()
	}
}

type agentTask struct {
	ID         string `json:"id"`
	Model      string `json:"model"`
	Prompt     string `json:"prompt"`
	MaxTokens  int    `json:"max_tokens"`
	transcript string
	localOnly  bool
	allowHedge bool
}
type agentResult struct {
	hedgeStarted, hedgeWon bool
	ReadBytes              uint64 `json:"weight_read_bytes,omitempty"`
	ReadWaitMS             int64  `json:"weight_wait_ms,omitempty"`
	RoutedQ4               bool   `json:"routed_q4,omitempty"`
	ID                     string `json:"id"`
	Model                  string `json:"model"`
	Worker                 string `json:"worker"`
	Text                   string `json:"text"`
	PromptTokens           int    `json:"prompt_tokens"`
	CompletionTokens       int    `json:"completion_tokens"`
	WaitMS                 int64  `json:"wait_ms"`
	RunMS                  int64  `json:"run_ms"`
	Attempts               int    `json:"attempts"`
	Slots                  int    `json:"slots"`
	Parallel               bool   `json:"parallel"`
	Calibration            bool   `json:"calibration,omitempty"`
	Reused                 bool   `json:"reused,omitempty"`
	pin                    string
}

var taskID = regexp.MustCompile("^[A-Za-z0-9_-]{1,32}$")
var errInput = errors.New("invalid or oversized task")
var errAgent = errors.New("agent generation stopped")

func agentModel(id string) largeModel {
	if id == mixedDeepSeek || id == q4DeepSeek {
		return largeModels[vulkanModelCode]
	}
	for _, m := range largeModels {
		if m.id == id {
			return m
		}
	}
	return largeModel{}
}

func parseTasks(raw []byte) ([]agentTask, error) {
	var request struct {
		Tasks []agentTask `json:"tasks"`
	}
	if !utf8.Valid(raw) || strictJSON(raw, &request) != nil || len(request.Tasks) < 1 || len(request.Tasks) > 8 {
		return nil, errInput
	}
	seen := map[string]bool{}
	for _, task := range request.Tasks {
		if !taskID.MatchString(task.ID) || seen[task.ID] || agentModel(task.Model).code == 0 || len(task.Prompt) > 4096 || strings.TrimSpace(task.Prompt) == "" || task.MaxTokens < 1 || task.MaxTokens > answerBudget(task.Model) {
			return nil, errInput
		}
		seen[task.ID] = true
	}
	return request.Tasks, nil
}

func (b *openCodeBridge) beginAgents(ctx context.Context, n int) (*agentBatch, error) {
	a := b.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.openCode != b || !a.openCodeReadyLocked() || a.cluster == nil || a.cluster.invalid || a.stopGeneration != nil || a.in != nil || a.connecting != nil || len(a.out) != 0 {
		return nil, dispatch.ErrUnavailable
	}
	if a.coder.busy() {
		return nil, dispatch.ErrUnavailable
	}
	if n < 1 || n > 8 || a.team != nil && a.team.outstanding+n > 16 {
		return nil, dispatch.ErrFull
	}
	a.evictCoderLocked()
	return b.reserveBatchLocked(ctx, n), nil
}
func (b *openCodeBridge) reserveBatchLocked(ctx context.Context, n int) *agentBatch {
	a := b.owner
	if a.team == nil {
		a.team = &agentTeam{queue: dispatch.New(16), preparing: make(chan struct{}, 1), active: make(map[*agentBatch]context.CancelFunc), reserved: make(map[string]time.Time)}
	}
	run, cancel := context.WithTimeout(ctx, 30*time.Minute)
	job := &agentBatch{openCodeBridge: b, ctx: run, group: a.cluster.ActiveID, size: n, id: randomID(), joins: make(map[string]chan peerPartner)}
	a.team.active[job] = cancel
	a.team.outstanding += n
	a.changed()
	return job
}
func (b *agentBatch) close() {
	a := b.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	b.closeLocked()
}
func (b *agentBatch) closeLocked() {
	a := b.owner
	if stop := a.team.active[b]; stop != nil {
		stop()
		delete(a.team.active, b)
		a.team.outstanding -= b.size
		if !a.team.busy() {
			clear(a.team.reserved)
		}
		a.changed()
	}
}
func (b *agentBatch) allowedLocked(m largeModel, pin string) bool {
	a := b.owner
	return b.ctx.Err() == nil && a.openCode == b.openCodeBridge && a.openCodeReadyLocked() && a.cluster != nil && !a.cluster.invalid &&
		b.group == a.cluster.ActiveID && a.catalog.allowed(m.id) &&
		(pin == "" || b.group != "" && a.trustsLocked(pin) && a.inClusterLocked(pin))
}
func (b *agentBatch) allowed(m largeModel, pin string) bool {
	b.owner.mu.Lock()
	defer b.owner.mu.Unlock()
	return b.allowedLocked(m, pin)
}

type preparedTask struct {
	agentTask
	m     largeModel
	input generationInput
}

// Validate every prompt locally before sending any of them to a peer. A batch
// shares only the immutable tokenizer, never a conversation or KV state.
func (b *agentBatch) prepare(tasks []agentTask) ([]preparedTask, error) {
	return b.prepareWithCodecs(tasks, make(map[byte]*largeTokenizer))
}

// The owner of codecs must prepare each member serially. Only immutable
// tokenizers for these model revisions survive until the wave is launched.
func (b *agentBatch) prepareWithCodecs(tasks []agentTask, codecs map[byte]*largeTokenizer) ([]preparedTask, error) {
	a := b.owner
	select {
	case a.team.preparing <- struct{}{}:
		defer func() { <-a.team.preparing }()
	case <-b.ctx.Done():
		return nil, b.ctx.Err()
	}
	out := make([]preparedTask, len(tasks))
	for i, t := range tasks {
		m := agentModel(t.Model)
		if m.code == 0 || !b.allowed(m, "") {
			return nil, dispatch.ErrUnavailable
		}
		codec := codecs[m.code]
		if codec == nil {
			if _, err := a.catalog.verifyInstalled(b.ctx, m.id, true); err != nil {
				return nil, dispatch.ErrUnavailable
			}
			store, ok := a.catalog.store.(largeStore)
			if !ok {
				return nil, dispatch.ErrUnavailable
			}
			f, err := store.OpenVerified(b.ctx, m.id, "tokenizer.json")
			if err != nil {
				return nil, dispatch.ErrUnavailable
			}
			codec, err = newLargeTokenizer(m.code, f)
			f.Close()
			if err != nil {
				return nil, dispatch.ErrUnavailable
			}
			codecs[m.code] = codec
		}
		var ids []uint32
		var err error
		if t.transcript != "" {
			ids, err = codec.encodeGeneration(t.transcript, &openCodeJob{})
		} else {
			text := t.Prompt
			if m.code == 3 {
				text = openCodeNFC(text)
			}
			ids, err = codec.encode(text)
		}
		if err != nil || len(ids) == 0 || len(ids) > maxPrompt {
			return nil, errInput
		}
		t.Prompt, t.transcript = "", ""
		out[i] = preparedTask{t, m, generationInput{ids: ids, codec: codec}}
	}
	return out, nil
}

func (b *agentBatch) workers(t preparedTask) []dispatch.Worker {
	a := b.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	if !b.allowedLocked(t.m, "") {
		return nil
	}
	var choices []dispatch.Worker
	if a.localModelLocked(t.m.id) && a.pressureSamples == 0 && (t.Model != q4DeepSeek || a.q4 != nil) {
		slots := 1
		if a.metalPairModeLocked(t.m, false, localAgentMode(t.Model)) {
			slots = 2
		}
		choices = append(choices, dispatch.Worker{ID: "local", Model: t.Model, Slots: slots, TrackStart: true})
	}
	if t.localOnly || b.group == "" {
		return choices
	}
	for _, r := range a.targetsLocked(t.m.code, a.team.reserved) {
		if r.agents && r.Ready&(1<<t.m.code) != 0 {
			w := dispatch.Worker{ID: r.pin, Model: t.Model, Setup: r.latency, Slots: 1, Group: b.id, TrackStart: true}
			if t.Model == mixedDeepSeek && !r.q4 || t.Model == q4DeepSeek && !r.longQ4 {
				continue
			}
			if r.continuous && t.m.code == vulkanModelCode {
				w.Group, w.Slots, w.Continuous = b.group, 2, true
			}
			released, seen := a.team.reserved[r.pin]
			if b.size > 1 && r.acceptsPair() && (!seen || !released.IsZero()) {
				w.Slots = 2
			}
			choices = append(choices, w)
		}
	}
	return choices
}
func (b *agentBatch) attach(m largeModel, pin string, paired bool) (*agent, []route, string) {
	a := b.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	if !b.allowedLocked(m, pin) {
		return nil, nil, ""
	}
	for _, r := range a.targetsLocked(m.code, a.team.reserved) {
		if r.pin != pin || !r.agents || r.Ready&(1<<m.code) == 0 || paired && !r.acceptsPair() {
			continue
		}
		routes := a.routesLocked(command{Peer: r.peer})
		bridge := &sdkBridge{owner: a, catalog: a.catalog, links: map[string]string{}, pins: map[string]bool{pin: false}}
		for _, link := range routes {
			bridge.links[link.link] = a.links[link.link].networkKey(a.me.fingerprint)
		}
		a.team.reserved[r.pin] = time.Time{}
		a.changed()
		return bridge.outbound(a.me, a.worker, a.run), routes, r.Name
	}
	return nil, nil, ""
}

// A status sample taken during our own lease may report zero free memory.
// Keep the worker in the queue until the next sample. Every new connection
// still requires a fresh grant and the provider's live capacity check.
func (b *agentBatch) release(pin string) {
	a := b.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	a.team.reserved[pin] = time.Now()
	a.changed()
}

func (t preparedTask) tokenBytes(dst []byte) []byte {
	for _, id := range t.input.ids {
		dst = binary.LittleEndian.AppendUint32(dst, id)
	}
	return dst
}

func (b *agentBatch) run(ctx context.Context, t preparedTask) (agentResult, error) {
	return b.runOn(ctx, t, taskPreference{})
}

type taskPreference struct {
	worker string
	until  time.Time
	queued chan struct{}
	serial bool
}

func (p *taskPreference) registered() {
	if p.queued != nil {
		close(p.queued)
		p.queued = nil
	}
}

func (b *agentBatch) runOn(ctx context.Context, t preparedTask, pref taskPreference) (agentResult, error) {
	defer pref.registered() // Cancellation or a full queue can skip discovery.
	a := b.owner
	result := agentResult{ID: t.ID, Model: t.Model, PromptTokens: len(t.input.ids)}
	request := dispatch.Request{Model: t.Model, Input: len(t.input.ids), Output: t.MaxTokens}
	workers := func() []dispatch.Worker {
		pref.registered()
		live := b.workers(t)
		if pref.worker != "" && time.Now().Before(pref.until) {
			for _, w := range live {
				if w.ID != pref.worker {
					continue
				}
				if pref.serial {
					// A plan that fit one local slot remains viable if a
					// second slot opens. The queue checks live capacity at
					// every admission. Dropping this preference can give a
					// slow peer an extra task just as the Mac gets faster.
					if w.ID != "local" && !w.Continuous {
						break
					}
				} else if (w.ID == "local" || w.Continuous) && !a.team.queue.PairStillFits(w, request) {
					break
				}
				return []dispatch.Worker{w}
			}
		}
		pref.worker = ""
		return live
	}
	placement, err := a.team.queue.Do(ctx, request, workers, func(ctx context.Context, w dispatch.Worker) (dispatch.Sample, error) {
		pref.worker = "" // Admission failures must be free to retry elsewhere.
		started := time.Now()
		var empty dispatch.Sample
		if w.ID == "local" {
			if err := b.acquireLocal(t.m, w); err != nil {
				return empty, err
			}
			defer b.releaseLocal()
			mode := localAgentMode(t.Model)
			result.RoutedQ4 = mode == localQ4
			e, err := a.openLargeMode(ctx, t.m, 0, t.m.layers, uint16(len(t.input.ids)-1), nil, mode)
			if err != nil {
				if w.Slots == 2 {
					return empty, dispatch.ErrSerial
				}
				return empty, dispatch.Retry(dispatch.ErrUnavailable)
			}
			result.Reused = e.reused
			if !e.reused {
				a.trackAgent(e.modelProcess)
			}
			result.Worker = "This Mac"
			dispatch.Begin(ctx)
			row := generateAgent(ctx, t.m, t.tokenBytes(nil), t.MaxTokens, func() bool {
				return b.allowed(t.m, "")
			}, e.largeStep)
			sample, err := unpackAgent(t, row, time.Since(started), &result)
			a.finishLocal(err == nil && b.allowed(t.m, ""), e)
			return sample, err
		}
		reply := b.peerTask(ctx, w, t)
		if reply.err != nil {
			return empty, reply.err
		}
		result.Worker, result.pin = reply.label, w.ID
		result.hedgeStarted, result.hedgeWon = reply.hedgeStarted, reply.hedgeWon
		// Price the complete peer run without charging local copy teardown
		// to peer startup. The client still measures the whole wait.
		elapsed := time.Since(started) - reply.localCleanup
		if reply.pairedTotal < 0 || reply.pairedTotal > elapsed {
			return empty, errProtocol
		}
		sample, err := unpackAgent(t, reply.data, elapsed, &result)
		if w.Continuous && err == nil {
			dispatch.RecordReads(ctx, reply.reads[0], reply.reads[1])
			result.ReadBytes = reply.reads[0].Bytes + reply.reads[1].Bytes
			result.ReadWaitMS = (reply.reads[0].Wait + reply.reads[1].Wait).Milliseconds()
			result.RoutedQ4 = t.Model == mixedDeepSeek || t.Model == q4DeepSeek
		}
		if reply.hedgeWon {
			// A local result does not measure a complete peer run.
			return dispatch.Sample{}, err
		}
		if reply.pairedTotal > 0 {
			sample.Setup = elapsed - reply.pairedTotal
		}
		return sample, err
	})
	if err != nil || !b.allowed(t.m, result.pin) {
		if err == nil {
			err = errAgent
		}
		return agentResult{}, err
	}
	if !result.hedgeWon && (placement.Worker == "local" || result.ReadBytes > 0) {
		a.team.queue.RecordReply(placement, t.MaxTokens, result.CompletionTokens)
	}
	result.Slots, result.Parallel = placement.Slots, placement.Parallel
	result.Calibration = placement.Calibration
	result.WaitMS, result.RunMS, result.Attempts = placement.Wait.Milliseconds(), placement.Run.Milliseconds(), placement.Attempts
	return result, nil
}

func unpackAgent(t preparedTask, data []byte, elapsed time.Duration, result *agentResult) (dispatch.Sample, error) {
	var sample dispatch.Sample
	count := answerCount(data)
	if count < 1 || count > t.MaxTokens || count > answerBudget(t.Model) || (len(data) == longReplySize && t.Model != q4DeepSeek) {
		return sample, errProtocol
	}
	first, total := time.Duration(binary.BigEndian.Uint64(data[2:])), time.Duration(binary.BigEndian.Uint64(data[10:]))
	if first <= 0 || total < first || total > elapsed {
		return sample, errProtocol
	}
	ids := make([]uint32, count)
	for i := range ids {
		id := binary.LittleEndian.Uint32(data[18+i*4:])
		codec := t.input.codec
		if id >= t.m.vocabulary || id >= uint32(len(codec.pieces)) || codec.stop(id) || codec.pieces[id] == "" {
			return sample, errProtocol
		}
		ids[i] = id
	}
	result.Text, result.CompletionTokens = t.input.codec.decode(ids), len(ids)
	sample.Setup = elapsed - total
	sample.Prefill = first / time.Duration(len(t.input.ids))
	steps := len(ids) - 1
	if len(ids) < t.MaxTokens {
		steps++ // The stop token was computed but is not part of the text.
	}
	if steps > 0 {
		sample.Decode = (total - first) / time.Duration(steps)
	}
	return sample, nil
}

func (b *agentBatch) execute(tasks []agentTask) ([]agentResult, error) {
	jobs, err := b.prepare(tasks)
	if err != nil {
		return nil, err
	}
	return b.runPrepared(jobs)
}

// Use the same ordering for HTTP batches and independent OpenCode
// requests. The launcher owns each job's cancellation and result lifetime.
func (b *agentBatch) launchPrepared(jobs []preparedTask, launch func(int, taskPreference)) {
	var plan dispatch.BatchPlan
	if len(jobs) > 1 {
		requests := make([]dispatch.Request, len(jobs))
		for i, job := range jobs {
			if job.localOnly != jobs[0].localOnly {
				break
			}
			requests[i] = dispatch.Request{Model: job.Model, Input: len(job.input.ids), Output: job.MaxTokens}
		}
		plan = b.owner.team.queue.PlanBatch(requests, b.workers(jobs[0]))
	}
	for pos := range jobs {
		i := pos
		var pref taskPreference
		if len(plan.Order) > 0 {
			i = plan.Order[pos]
			worker := plan.Workers[i]
			serial := worker == "local" && plan.FitsSingleLocal(i) || worker != "local" && plan.SerialPeer
			pref = taskPreference{worker, plan.Until, make(chan struct{}), serial}
		}
		launch(i, pref)
		// Match the planned FIFO order. Only wait for
		// registration, never for model loading or inference.
		if pref.queued != nil {
			<-pref.queued
		}
	}
}

func (b *agentBatch) runPrepared(jobs []preparedTask) ([]agentResult, error) {
	ctx, cancel := context.WithCancelCause(b.ctx)
	defer cancel(nil)
	var wg sync.WaitGroup
	results := make([]agentResult, len(jobs))
	b.launchPrepared(jobs, func(i int, pref taskPreference) {
		wg.Go(func() {
			result, err := b.runOn(ctx, jobs[i], pref)
			if err != nil {
				cancel(err)
				return
			}
			results[i] = result
		})
	})
	wg.Wait()
	if ctx.Err() != nil {
		return nil, context.Cause(ctx)
	}
	for _, r := range results {
		if !b.allowed(agentModel(r.Model), r.pin) {
			return nil, errAgent
		}
	}
	return results, nil
}
