package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestCoderQualityComparesRecentMatchedBudgets(t *testing.T) {
	now := time.Now()
	p := clusterRoute{pin: "provider", peer: "run"}
	var q coderQuality
	q.refresh("first", []clusterRoute{p}, now)
	truncated := coderAnswer{Text: "partial", Finish: "length", CompletionTokens: 512, PromptTokens: 180}
	complete := coderAnswer{Text: "answer", Finish: "stop", CompletionTokens: 235, PromptTokens: 190}
	cost := func(route clusterRoute, limit int, want time.Duration) {
		t.Helper()
		if got := q.adjust(now, limit, route, time.Second); got != want {
			t.Fatalf("cost = %s, want %s", got, want)
		}
	}
	for range 8 {
		q.record(now, p.pin, p.peer, 64, truncated)
		q.record(now, "", "", 16, coderAnswer{Text: "probe", Finish: "stop", CompletionTokens: 1, PromptTokens: 2})
	}
	if len(q.live) != 0 {
		t.Fatal("counted an invalid reply or a probe")
	}
	for range 7 {
		q.record(now, p.pin, p.peer, 512, truncated)
		q.record(now, "", "", 512, complete)
	}
	cost(p, 512, time.Second)
	q.record(now, p.pin, p.peer, 512, truncated)
	q.record(now, "", "", 512, complete)
	cost(p, 512, 1500*time.Millisecond)
	cost(clusterRoute{}, 512, time.Second)
	cost(p, 384, time.Second)
	cost(p, 128, time.Second)
	cost(clusterRoute{pin: p.pin, peer: "new"}, 512, time.Second)
	if q.adjust(now, 512, p, 0) != 0 {
		t.Fatal("generated a timing prediction from a quality signal")
	}
	for range 32 {
		q.record(now, p.pin, p.peer, 512, complete)
	}
	cost(p, 512, time.Second)
	for range 32 {
		q.record(now, "", "", 512, truncated)
	}
	if got := q.adjust(now, 512, clusterRoute{}, time.Second); got < 1400*time.Millisecond || got > 1500*time.Millisecond {
		t.Fatalf("local estimates did not adapt to recent responses: %s", got)
	}
	now = now.Add(4 * time.Minute)
	cost(clusterRoute{}, 512, time.Second)
	q.refresh("first", []clusterRoute{p}, now)
	if len(q.live) != 0 {
		t.Fatal("stale live counts")
	}
	complete.PromptTokens = 55
	for range 8 {
		q.record(now, p.pin, p.peer, 512, truncated)
		q.record(now, "", "", 512, complete)
	}
	cost(p, 512, time.Second)
	q.refresh("first", []clusterRoute{{pin: p.pin, peer: "new"}}, now)
	if q.live[p.pin] != nil {
		t.Fatal("peer restart preserved live counts")
	}
	q.refresh("other", []clusterRoute{p}, now)
	if len(q.live) != 0 {
		t.Fatal("cluster change preserved live counts")
	}
}

func TestCoderQualityInfluencesPlacementOnly(t *testing.T) {
	now := time.Now()
	p := clusterRoute{pin: "provider", peer: "run", coderSlots: 4}
	peers := []clusterRoute{p}
	n := newCoderNode(nil, "", false)
	c := &coderCall{limit: 256, queued: now}
	n.queue = []*coderCall{c, c, c, c, c}
	n.quality.refresh("group", peers, now)
	trainCoder(&n.forecast, now, clusterRoute{}, time.Second, 4)
	trainCoder(&n.forecast, now, p, time.Second, 4)
	estimate := n.forecast.predict(now, c, p)
	if chosen, ok := n.chooseAt(now, c, peers, true); !ok || chosen.pin != "" {
		t.Fatal("expected the first equally fast slot to be local")
	}
	for range 8 {
		n.quality.record(now, "", "", 256, coderAnswer{Text: "draft", Finish: "length", CompletionTokens: 256, PromptTokens: 120})
		n.quality.record(now, p.pin, p.peer, 256, coderAnswer{Text: "done", Finish: "stop", CompletionTokens: 228, PromptTokens: 120})
	}
	if chosen, ok := n.chooseAt(now, c, peers, true); !ok || chosen.pin != p.pin {
		t.Fatal("expected the more reliable slot to be preferred")
	}
	c.localOnly = true
	if chosen, ok := n.chooseAt(now, c, peers, true); !ok || chosen.pin != "" || n.forecast.predict(now, c, p) != estimate {
		t.Fatal("placement signal changed control routing or wall-time predictions")
	}
}

func coderQualityReport(t *testing.T, localWins bool, edit func(int, int, *coderGrade, *coderGrade)) []byte {
	t.Helper()
	rows := []any{}
	for i := range 6 {
		var before, after []coderGrade
		for j := range 8 {
			group := []string{"regression", "validation"}[j/4]
			grade := func(won bool) coderGrade {
				clean := true
				g := coderGrade{Task: string(rune('a' + j)), Group: group, Placement: "local", Cap: 512,
					Input: 300, Output: 412, Cases: 7, Code: &clean, Documented: &clean,
					Status: "incorrect", Passed: 6, Finish: "stop", Solved: &won}
				if won {
					g.Status, g.Passed = "pass", 7
				}
				return g
			}
			a, b := grade(localWins), grade(!localWins)
			if j < 4 {
				b.Placement = "remote"
			}
			if edit != nil {
				edit(i, j, &a, &b)
			}
			before, after = append(before, a), append(after, b)
		}
		rows = append(rows, map[string]any{
			"cycle": i/2 + 1, "first": []string{"local", "cluster"}[i%2],
			"timing_verified": true, "mixed_in_flight": true, "matching_prompt_tokens": true,
			"details": map[string]any{"local": before, "cluster": after},
		})
	}
	raw, err := json.Marshal(map[string]any{
		"model": coderModel, "rows": rows, "review_requested": false,
		"prompt_digests": map[string]string{"regression": strings.Repeat("a", 64), "validation": strings.Repeat("b", 64)},
	})
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

func TestCoderQualityLoadsOnlyMatchedLocalCalibration(t *testing.T) {
	p := clusterRoute{pin: strings.Repeat("A", 64), peer: "run"}
	path := filepath.Join(t.TempDir(), "quality.json")
	t.Setenv("RAMO_CODER_QUALITY", path)
	t.Setenv("RAMO_CODER_QUALITY_PEER", p.pin)
	now := time.Now()
	for _, localWins := range []bool{false, true} {
		if err := os.WriteFile(path, coderQualityReport(t, localWins, nil), 0600); err != nil {
			t.Fatal(err)
		}
		q := loadCoderQuality(coderModel)
		q.refresh("group", []clusterRoute{p}, now)
		winner, loser := p, clusterRoute{}
		if localWins {
			winner, loser = loser, winner
		}
		if q.adjust(now, 512, loser, time.Second) != 1500*time.Millisecond ||
			q.adjust(now, 512, winner, time.Second) != time.Second ||
			q.adjust(now, 384, loser, time.Second) != time.Second {
			t.Fatal("incorrect calibration or budget")
		}
		q.refresh("group", []clusterRoute{p, {pin: "second"}}, now)
		if q.adjust(now, 512, loser, time.Second) != time.Second {
			t.Fatal("applied single-provider calibration to multiple peers")
		}
		q.refresh("group", []clusterRoute{{pin: "second"}}, now)
		if q.adjust(now, 512, loser, time.Second) != time.Second {
			t.Fatal("applied calibration to a different peer")
		}
	}
	if loadCoderQuality("different-model").bias != [3]int{} {
		t.Fatal("accepted a different model")
	}
	t.Setenv("RAMO_CODER_QUALITY_PEER", "")
	if loadCoderQuality(coderModel).bias != [3]int{} {
		t.Fatal("accepted an unbound report")
	}
	t.Setenv("RAMO_CODER_QUALITY_PEER", p.pin)
	if err := os.WriteFile(path, make([]byte, (1<<20)+1), 0600); err != nil {
		t.Fatal(err)
	}
	if loadCoderQuality(coderModel).bias != [3]int{} {
		t.Fatal("accepted an oversized report")
	}
}

func TestCoderQualityRejectsInconsistentReports(t *testing.T) {
	for _, edit := range []func(int, int, *coderGrade, *coderGrade){
		func(_, _ int, _, b *coderGrade) { b.Review = "kept" },
		func(_, _ int, _, b *coderGrade) { b.Input++ },
		func(_, _ int, a, _ *coderGrade) { a.Placement = "remote" },
		func(_, _ int, a, _ *coderGrade) { a.Solved = nil },
		func(_, _ int, a, b *coderGrade) { a.Task, b.Task = "copy", "copy" },
		func(i, _ int, _, b *coderGrade) {
			if i%2 == 0 {
				b.Placement = "local"
			}
		},
		func(_, j int, _, b *coderGrade) {
			if j == 3 {
				b.Placement = "local"
			}
		},
		func(i, j int, a, b *coderGrade) {
			if i == 0 && j == 3 {
				a.Status, b.Status = b.Status, a.Status
				a.Passed, b.Passed = b.Passed, a.Passed
				a.Solved, b.Solved = b.Solved, a.Solved
			}
		},
	} {
		if got := coderQualityBias(coderModel, coderQualityReport(t, true, edit)); got != [3]int{} {
			t.Fatalf("unexpected bias %v", got)
		}
	}
}

func TestCoderQualityNativeBudgetGroups(t *testing.T) {
	raw := coderQualityReport(t, false, func(_, j int, a, b *coderGrade) {
		a.Group, b.Group = "", ""
		if j < 4 {
			a.Cap, b.Cap, a.Output, b.Output = 128, 128, 111, 121
		}
	})
	// Native mixed queues use numeric budget keys and omit group names.
	wire := strings.NewReplacer(`"regression":`, `"128":`, `"validation":`, `"512":`, `"Group":"",`, "").Replace(string(raw))
	if got := coderQualityBias(coderModel, []byte(wire)); got != [3]int{-50, 0, 0} {
		t.Fatal("mixed report crossed reply budgets", got)
	}
	for _, invalid := range []string{
		strings.Replace(wire, `"first":"local"`, `"first":"cluster"`, 1),
		strings.Replace(wire, `"timing_verified":true`, `"timing_verified":false`, 1),
		strings.Replace(wire, `"review_requested":false`, `"review_requested":true`, 1),
		strings.Replace(wire, `"matching_prompt_tokens":true`, `"matching_prompt_tokens":false`, 1),
	} {
		if got := coderQualityBias(coderModel, []byte(invalid)); got != [3]int{} {
			t.Fatal("accepted incomplete or reviewed measurements", got)
		}
	}
}
