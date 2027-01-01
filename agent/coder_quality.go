package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"
)

// Keep placement preferences separate from elapsed-time predictions. All
// live state is local to the current process, model and selected cluster.
type coderQuality struct {
	group string
	live  map[string]*coderQualityDevice
	peer  string // optional, explicitly identified single-provider calibration
	solo  bool
	bias  [3]int // signed percentage, positive when the peer lost
}

type coderQualityDevice struct {
	run   string
	bands [3]coderQualityBand
}

type coderQualityBand struct {
	last                            time.Time
	limit, samples, inputs, clipped int
}

func (q *coderQuality) refresh(group string, peers []clusterRoute, now time.Time) {
	q.solo = group != "" && len(peers) == 1 && q.peer != "" && peers[0].pin == q.peer
	if q.group != group {
		q.group, q.live = group, nil
	}
	for pin, d := range q.live {
		current := pin == ""
		for _, p := range peers {
			if p.pin == pin && p.peer == d.run {
				current = true
				break
			}
		}
		recent := false
		for _, b := range d.bands {
			recent = recent || b.samples > 0 && now.Sub(b.last) <= 3*time.Minute
		}
		if !current || !recent {
			delete(q.live, pin)
		}
	}
}

// Truncation is observable online. A stop token alone says nothing about
// correctness. Keep only decaying counts, never input or generated text.
func (q *coderQuality) record(now time.Time, pin, run string, limit int, answer coderAnswer) {
	if limit < 64 || !validCoderReply(answer, limit) {
		return
	}
	if q.live == nil {
		q.live = make(map[string]*coderQualityDevice)
	}
	d := q.live[pin]
	if d == nil || d.run != run {
		d = &coderQualityDevice{run: run}
		q.live[pin] = d
	}
	b := &d.bands[coderBand(limit)]
	if limit != b.limit || now.Sub(b.last) > 3*time.Minute {
		*b = coderQualityBand{limit: limit}
	}
	if b.samples == 16 {
		b.samples, b.inputs, b.clipped = b.samples/2, b.inputs/2, b.clipped/2
	}
	b.last = now
	b.samples++
	b.inputs += answer.PromptTokens
	if answer.Finish == "length" {
		b.clipped++
	}
}

func (q *coderQuality) adjust(now time.Time, limit int, target clusterRoute, predicted time.Duration) time.Duration {
	if predicted <= 0 || predicted > coderTimeout {
		return predicted
	}
	band := coderBand(limit)
	// Use a matched correctness result in preference to the weaker live
	// signal. Restrict its effect to the exact measured token ceiling.
	if q.solo && limit == 128<<band && q.bias[band] != 0 && (target.pin == "" || target.pin == q.peer) {
		penalty := q.bias[band]
		if target.pin == "" {
			penalty = -penalty
		}
		return predicted + predicted*time.Duration(max(0, penalty))/100
	}
	d := q.live[target.pin]
	if d == nil || d.run != target.peer {
		return predicted
	}
	ready := func(b coderQualityBand) bool {
		return b.limit == limit && b.samples >= 8 && now.Sub(b.last) <= 3*time.Minute
	}
	b := d.bands[band]
	if !ready(b) {
		return predicted
	}
	excess := 0
	for _, peer := range q.live {
		p := peer.bands[band]
		if !ready(p) {
			continue
		}
		// Avoid comparing a group of short questions with long histories.
		x, y := b.inputs*p.samples, p.inputs*b.samples
		if max(x, y)*2 <= min(x, y)*3 {
			excess = max(excess, 100*b.clipped/b.samples-100*p.clipped/p.samples)
		}
	}
	if excess < 40 {
		return predicted
	}
	return predicted + predicted*time.Duration(excess)/200
}

// Native reports deliberately omit device IDs. Setting both variables is
// the operator's assertion that every remote job ran on this one provider.
// No peer can submit ratings. Never read a report on the scheduling path.
func loadCoderQuality(model string) coderQuality {
	path := os.Getenv("RAMO_CODER_QUALITY")
	pin := strings.ToUpper(strings.ReplaceAll(os.Getenv("RAMO_CODER_QUALITY_PEER"), " ", ""))
	if !filepath.IsAbs(path) || !validID(pin, 64) {
		return coderQuality{}
	}
	if info, err := os.Lstat(path); err != nil || runtime.GOOS != "windows" && info.Mode().Perm()&0022 != 0 {
		return coderQuality{}
	}
	raw, err := privateFile(path, 1<<20)
	if err != nil {
		return coderQuality{}
	}
	return coderQuality{peer: pin, bias: coderQualityBias(model, raw)}
}

type coderGrade struct {
	Task, Group, Placement, Finish, Status, Review string
	Cap, Cases, Passed                             int
	Input                                          int   `json:"prompt_tokens"`
	Output                                         int   `json:"completion_tokens"`
	Code                                           *bool `json:"code_only"`
	Documented, Solved                             *bool
}

func (g coderGrade) valid() bool {
	switch g.Status {
	case "pass", "incorrect", "truncated", "format", "syntax", "signature", "unsupported",
		"runtime", "resource_limit", "return_type", "result_too_large", "answer_too_large":
	default:
		return false
	}
	return g.Task != "" && g.Cap == 128<<coderBand(g.Cap) &&
		g.Input > 0 && g.Input <= coderMaxPrompt && g.Output > 0 && g.Output <= g.Cap &&
		g.Review == "" && g.Cases == 7 && g.Passed >= 0 && g.Passed <= g.Cases &&
		(g.Status == "pass") == (g.Passed == g.Cases) &&
		(g.Finish == "stop" && g.Status != "truncated" ||
			g.Finish == "length" && g.Output == g.Cap && g.Status == "truncated") &&
		g.Code != nil && g.Documented != nil && g.Solved != nil &&
		*g.Solved == (g.Status == "pass" && *g.Code && (g.Cap == 128 || *g.Documented))
}

// Count each exercise once, even when it appears in sixteen timed orders.
// Ignore local-vs-local attempts and require consistent evidence in both
// directions of the paired experiment. The live tracker retains no task IDs.
func coderQualityBias(model string, raw []byte) [3]int {
	var report struct {
		Model   string
		Review  bool              `json:"review_requested"`
		Digests map[string]string `json:"prompt_digests"`
		Rows    []struct {
			Cycle    int
			First    string
			Timed    bool `json:"timing_verified"`
			Matching bool `json:"matching_prompt_tokens"`
			Mixed    bool `json:"mixed_in_flight"`
			Details  struct{ Local, Cluster []coderGrade }
		}
	}
	var none [3]int
	if json.Unmarshal(raw, &report) != nil || model == "" || report.Model != model || report.Review ||
		len(report.Rows) < 6 || len(report.Rows) > 16 || len(report.Rows)%2 != 0 {
		return none
	}
	count := len(report.Rows[0].Details.Local)
	if count < 4 || count > 12 || count != 4*len(report.Digests) {
		return none
	}
	type vote struct {
		orders, local, remote int
	}
	votes := make([]vote, count)
	var orders [8]int
	var localWin, remoteWin [3]bool
	for _, row := range report.Rows {
		before, after := row.Details.Local, row.Details.Cluster
		if !row.Timed || !row.Matching || !row.Mixed || row.Cycle < 1 || row.Cycle > len(report.Rows)/2 ||
			len(before) != count || len(after) != count || row.First != "local" && row.First != "cluster" {
			return none
		}
		order := 1
		if row.First == "cluster" {
			order = 2
		}
		if orders[row.Cycle-1]&order != 0 {
			return none
		}
		orders[row.Cycle-1] |= order
		seen := map[string]bool{}
		groups := map[string]int{}
		remote := 0
		for i, a := range before {
			b, first := after[i], report.Rows[0].Details.Local[i]
			group := a.Group
			if group == "" {
				group = strconv.Itoa(a.Cap)
			}
			groups[group]++
			if !a.valid() || !b.valid() || a.Placement != "local" || seen[a.Task] ||
				groups[group] > 4 || !validID(strings.ToUpper(report.Digests[group]), 64) ||
				a.Task != b.Task || a.Group != b.Group || a.Cap != b.Cap || a.Input != b.Input ||
				a.Task != first.Task || a.Group != first.Group || a.Cap != first.Cap || a.Input != first.Input {
				return none
			}
			seen[a.Task] = true
			if b.Placement == "local" {
				continue
			}
			if b.Placement != "remote" {
				return none
			}
			remote++
			v := &votes[i]
			v.orders |= order
			if *a.Solved && !*b.Solved {
				v.local |= order
				localWin[coderBand(a.Cap)] = true
			}
			if *b.Solved && !*a.Solved {
				v.remote |= order
				remoteWin[coderBand(a.Cap)] = true
			}
		}
		if remote == 0 || remote == count {
			return none
		}
	}
	var tasks, local, remote, bias [3]int
	for i, v := range votes {
		if v.orders != 3 {
			continue
		}
		band := coderBand(report.Rows[0].Details.Local[i].Cap)
		tasks[band]++
		if v.local == 3 && v.remote == 0 {
			local[band]++
		}
		if v.remote == 3 && v.local == 0 {
			remote[band]++
		}
	}
	for i := range bias {
		if tasks[i] >= 4 && max(local[i], remote[i]) >= 3 && localWin[i] != remoteWin[i] {
			bias[i] = (local[i] - remote[i]) * 50 / tasks[i]
		}
	}
	return bias
}
