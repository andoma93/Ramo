package main

import (
	"context"
	"encoding/json"
	"strings"
	"time"
)

const workerPrefix = "worker-"
const workerInstruction = "Answer briefly."

// The dedicated text-only profile has no tools and does not need machine
// metadata. Accept only the known OpenCode 1.18.35 preamble. Never search
// for tags in user messages, infer paths from them or drop other instructions.
func workerTranscript(model, prompt string) (string, bool) {
	var turns []openCodeTurn
	if json.Unmarshal([]byte(prompt), &turns) != nil || len(turns) < 2 || turns[0].Role != "system" {
		return "", false
	}
	instruction := workerInstruction
	if model == q4DeepSeek || workerPrefix+model == coderModel {
		instruction = "Complete the task in full."
	}
	if turns[0].Text != instruction {
		lines := strings.Split(turns[0].Text, "\n")
		id := workerPrefix + model
		if len(lines) != 10 || lines[0] != instruction ||
			lines[1] != "You are powered by the model named "+id+". The exact model ID is ramo/"+id ||
			lines[2] != "Here is some useful information about the environment you are running in:" ||
			lines[3] != "<env>" || lines[9] != "</env>" {
			return "", false
		}
		for i, key := range []string{"Working directory", "Workspace root folder", "Is directory a git repo", "Platform", "Today's date"} {
			if !strings.HasPrefix(lines[4+i], "  "+key+": ") {
				return "", false
			}
		}
		turns[0].Text = instruction
	}
	for _, turn := range turns[1:] {
		if turn.Role == "system" {
			return "", false
		}
	}
	raw, err := json.Marshal(turns)
	return string(raw), err == nil
}

type workerScope struct{ group, model string }
type workerWave struct{ calls []*workerCall }
type workerCall struct {
	batch *agentBatch
	task  agentTask
	job   *openCodeJob
	done  chan struct{}
}

// Collect only scheduling information across nearby requests. Each request
// retains its own context, live admission, output and cancellation.
func (b *openCodeBridge) startWorker(ctx context.Context, model, prompt string, j *openCodeJob) (func(), int, string) {
	m := agentModel(model)
	if m.code == 0 {
		return nil, 404, "Choose a supported worker model."
	}
	transcript, ok := workerTranscript(model, prompt)
	if !ok {
		return nil, 400, "Use the dedicated ramo-worker profile without extra system instructions."
	}
	run, cancel := context.WithCancel(ctx)
	batch, err := b.beginAgents(run, 1)
	if err != nil {
		cancel()
		code, msg := agentProblem(err)
		return nil, code, msg
	}
	if !batch.allowed(m, "") {
		cancel()
		batch.close()
		return nil, 404, "Enable this model in Ramo first."
	}
	j.allowed = func() bool {
		if pin := j.peer.Load(); pin != nil {
			return batch.allowed(m, *pin)
		}
		return batch.allowed(m, "")
	}
	call := &workerCall{batch: batch, task: agentTask{Model: model, transcript: transcript, MaxTokens: j.limit, allowHedge: model == q4DeepSeek && j.limit >= 128}, job: j, done: make(chan struct{})}
	key := workerScope{batch.group, model}
	b.owner.mu.Lock()
	if b.waves == nil {
		b.waves = make(map[workerScope]*workerWave)
	}
	wave := b.waves[key]
	if wave == nil {
		wave = &workerWave{}
		b.waves[key] = wave
		time.AfterFunc(100*time.Millisecond, func() { b.launchWorkers(key, wave) })
	}
	wave.calls = append(wave.calls, call)
	if len(wave.calls) == 8 {
		delete(b.waves, key)
	}
	b.owner.mu.Unlock()
	return func() { cancel(); <-call.done; batch.close() }, 0, ""
}

func (c *workerCall) complete(r agentResult, err error) {
	defer close(c.done)
	if err != nil {
		_, msg := agentProblem(err)
		c.job.publish(&clusterGeneration{Status: msg})
		return
	}
	c.job.setPeer(r.pin)
	c.job.hedgeStarted, c.job.hedgeWon = r.hedgeStarted, r.hedgeWon
	c.job.weightReadBytes, c.job.weightWaitMS, c.job.routedQ4 = r.ReadBytes, r.ReadWaitMS, r.RoutedQ4
	c.job.promptTokens = r.PromptTokens
	if c.job.observeWorker != nil {
		c.job.observeWorker(r)
	}
	c.job.publish(&clusterGeneration{Text: r.Text, Tokens: r.CompletionTokens, Status: "Complete"})
}

func (b *openCodeBridge) launchWorkers(key workerScope, wave *workerWave) {
	b.owner.mu.Lock()
	if b.waves[key] == wave {
		delete(b.waves, key)
	}
	b.owner.mu.Unlock()
	var jobs []preparedTask
	var calls []*workerCall
	codecs := make(map[byte]*largeTokenizer)
	for _, c := range wave.calls {
		items, err := c.batch.prepareWithCodecs([]agentTask{c.task}, codecs)
		c.task.transcript = ""
		if err != nil {
			c.complete(agentResult{}, err)
			continue
		}
		t := items[0]
		jobs = append(jobs, t)
		calls = append(calls, c)
	}
	if len(jobs) == 0 {
		return
	}
	calls[0].batch.launchPrepared(jobs, func(i int, pref taskPreference) {
		c, t := calls[i], jobs[i]
		go func() { c.complete(c.batch.runOn(c.batch.ctx, t, pref)) }()
	})
}
