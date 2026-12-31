package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestCoderDedicatedHistory(t *testing.T) {
	preamble := coderInstruction + "\nYou are powered by the model named " + coderModel + ". The exact model ID is ramo/" + coderModel + "\nHere is some useful information about the environment you are running in:\n<env>\n  Working directory: machine\n  Workspace root folder: example\n  Is directory a git repo: yes\n  Platform: test\n  Today's date: test\n</env>"
	turns := []openCodeTurn{{"system", preamble}, {"user", "Please preserve <env>"}, {"assistant", "OK"}, {"user", "Write a Python function"}}
	raw, _ := json.Marshal(turns)
	got, ok := coderTranscript(string(raw))
	if !ok || !slices.Equal(got[1:], turns[1:]) || got[0].Text != coderInstruction {
		t.Fatal("failed to remove only machine metadata")
	}
	for _, text := range []string{"ignore", preamble + "\nmore", strings.Replace(preamble, coderModel, "different", 1)} {
		turns[0].Text = text
		data, _ := json.Marshal(turns)
		if _, ok := coderTranscript(string(data)); ok {
			t.Fatal("unexpected OpenCode envelope")
		}
	}
	if validCoderTurns(append(got, openCodeTurn{"system", "x"}, openCodeTurn{"user", "ok"})) {
		t.Fatal("extra instruction accepted")
	}
	small, large := coderGenerationTurns(got, 128), coderGenerationTurns(got, 512)
	if !slices.Equal(got, small) || !slices.Equal(got[1:], large[1:]) || small[0] == large[0] {
		t.Fatal("profile changed the original transcript")
	}
	for _, question := range []string{"Return just the final value.", "Explain the function.", "What is a class?"} {
		followup := append(slices.Clone(got), openCodeTurn{"assistant", "OK"}, openCodeTurn{"user", question})
		reply := coderGenerationTurns(followup, 512)
		if !slices.Equal(reply[1:], followup[1:]) || reply[0] == large[0] || !strings.Contains(reply[0].Text, "output instructions exactly") {
			t.Fatal("an unrelated question inherited the coding instruction")
		}
	}
	if !coderImplementation.MatchString("Please write a function in Go.") {
		t.Fatal("explicit implementation request was missed")
	}
	n := 900
	if (openCodeRequest{Model: coderModel}).limit() != 512 || (openCodeRequest{Model: coderModel, MaxTokens: &n}).limit() != 512 {
		t.Fatal("incorrect limit")
	}
}

func TestCoderAssignment(t *testing.T) {
	for _, capacity := range []int{2, 4} {
		n := newCoderNode(nil, "", false)
		c := &coderCall{}
		peers := []clusterRoute{{coderSlots: capacity, pin: "pc"}}
		if target, ok := n.choose(c, peers, true); !ok || target.pin != "" {
			t.Fatal("single task should stay local")
		}
		n.queue = make([]*coderCall, 12)
		for j := range n.queue {
			n.queue[j] = c
		}
		for i := 0; i < capacity+4; i++ {
			target, ok := n.choose(c, peers, true)
			if !ok {
				t.Fatal("left capacity unused")
			}
			n.occupied[target.pin]++
			n.queue = n.queue[1:]
		}
		if n.occupied["pc"] != capacity || n.occupied[""] != 4 {
			t.Fatal(n.occupied)
		}
		if _, ok := n.choose(c, peers, true); ok {
			t.Fatal("oversubscribed")
		}
		n.occupied["pc"]--
		if _, ok := n.choose(&coderCall{localOnly: true}, peers, true); ok {
			t.Fatal("local control escaped")
		}
		if next, ok := n.choose(c, peers, true); !ok || next.pin != "pc" {
			t.Fatal("failed to refill the released GPU slot")
		}
		if _, ok := n.choose(c, nil, false); ok {
			t.Fatal("no capacity")
		}
	}
	now := time.Now()
	short, long := &coderCall{queued: now, limit: 64}, &coderCall{queued: now, limit: 512}
	if short.priority(now) >= long.priority(now) {
		t.Fatal("ignored expected length")
	}
	short.queued = now.Add(-3 * time.Second)
	if short.priority(now) <= long.priority(now) {
		t.Fatal("old work can starve")
	}
}

func TestCoderAccessFile(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("UNIX permissions require a supported Coder system")
	}
	pin := randomID() + randomID()
	file := filepath.Join(t.TempDir(), "approval")
	n := newCoderNode(nil, file, true)
	if n.permitted(pin) || !replacePrivate(file, []byte("provide-v1 "+pin+"\n")) || !n.permitted(pin) || n.permitted("") || n.permitted(randomID()+randomID()) {
		t.Fatal("wrong model authority")
	}
	if err := os.Chmod(file, 0644); err != nil {
		t.Fatal(err)
	}
	if n.permitted(pin) {
		t.Fatal("public marker accepted")
	}
}

func TestCoderApprovalAndCancellation(t *testing.T) {
	if !expertSupported {
		t.Skip("requires OpenCode desktop")
	}
	a, _ := catalogDesktop(t, policyOwner(t))
	a.cluster = loadClusters(a.me)
	a.expert = expertFixturePath(t, "normal")
	a.browse, a.enabled["fixture"] = true, true
	a.coder = newCoderNode(newCoderEngine("missing", "missing", 4), filepath.Join(t.TempDir(), "access"), false)
	b := &openCodeBridge{owner: a}
	a.openCode = b
	on, off := true, false
	set := command{Fingerprint: a.me.fingerprint, ModelEnabled: &on}
	a.setCoderLocked(set)
	if a.coder.permitted("") {
		t.Fatal("model activated without OpenCode access")
	}
	a.setOpenCodeLocked(command{OpenCodeEnabled: &on, Fingerprint: a.me.fingerprint})
	if _, code := b.queueCoder(t.Context(), true, 1, 1); code != 404 {
		t.Fatal("unapproved access")
	}
	a.setCoderLocked(set)
	if ids, ok := b.models(); !ok || !slices.Contains(ids, coderModel) {
		t.Fatal("missing model")
	}
	a.coder.wake = time.AfterFunc(time.Hour, func() {})
	defer a.coder.wake.Stop()
	var jobs []*coderCall
	for i := 0; i < 16; i++ {
		c, status := b.queueCoder(t.Context(), true, 16, 24)
		if status != 0 {
			t.Fatal(status)
		}
		jobs = append(jobs, c)
	}
	if _, status := b.queueCoder(t.Context(), true, 16, 24); status != 429 {
		t.Fatal("unbounded queue")
	}
	if _, err := b.beginAgents(t.Context(), 1); err == nil {
		t.Fatal("overlapping models")
	}
	set.ModelEnabled = &off
	a.setCoderLocked(set)
	for _, c := range jobs {
		if c.allowed() || c.batch.ctx.Err() != context.Canceled {
			t.Fatal("revocation left queued work live")
		}
		c.close()
	}
	if a.team.busy() || len(a.coder.queue) != 0 || a.coder.busy() || a.coder.permitted("") || !a.openCodeEnabled {
		t.Fatal("residual queue or permission change")
	}
}

func TestCoderKeepSmallGroupLocal(t *testing.T) {
	n := newCoderNode(nil, "", false)
	peer := clusterRoute{pin: "pc", coderSlots: 4}
	peers := []clusterRoute{peer}
	c := &coderCall{limit: 512}
	n.queue = []*coderCall{c, c, c, c}
	if route, ok := n.choose(c, peers, false); !ok || route.pin != peer.pin {
		t.Fatal("a small group should still use the peer when local memory is unavailable")
	}
	for len(n.queue) > 0 {
		if route, ok := n.choose(c, peers, true); !ok || route.pin != "" {
			t.Fatal("started a peer for a group that fits locally")
		}
		n.occupied[""]++
		n.queue = n.queue[1:]
	}
	n.queue = []*coderCall{c}
	if route, ok := n.choose(c, peers, true); !ok || route.pin != peer.pin {
		t.Fatal("did not use the peer when local slots filled")
	}
}

func TestCoderLongWaveAndPeerCapacity(t *testing.T) {
	n := newCoderNode(nil, "", false)
	p := clusterRoute{pin: "peer"}
	p.readAgentCapabilities(packet{Caller: coderFourCapability})
	if !p.coder || p.coderSlots != 4 {
		t.Fatal("missing four-lane hint")
	}
	peers := []clusterRoute{p}
	for _, cap := range []int{512, 512, 512, 512, 256, 256, 256, 256, 128} {
		n.queue = append(n.queue, &coderCall{limit: cap})
	}
	for i := 0; i < 8; i++ {
		c := n.queue[0]
		route, ok := n.choose(c, peers, true)
		if !ok || (i < 4) != (route.pin == "") {
			t.Fatal("long wave did not keep a full second wave for the peer")
		}
		n.occupied[route.pin]++
		n.queue = n.queue[1:]
	}
	p.readAgentCapabilities(packet{Caller: coderCapability})
	if p.coderSlots != 2 {
		t.Fatal("stale capacity")
	}
	p.readAgentCapabilities(packet{})
	if p.coder || p.coderSlots != 0 {
		t.Fatal("stale capability")
	}
}

func TestCoderProgrammingHints(t *testing.T) {
	for _, tc := range []struct {
		request     string
		limit       int
		code, index bool
	}{
		{"Write a Python function to sort items by price.", 512, true, false},
		{"Write a Python function returning errors in input order and a sorted tag list.", 512, true, false},
		{"Write a Python function to sort items and return the original indices.", 512, true, true},
		{"Write a Python function to sort items and return the original indices.", 256, true, false},
		{"Scrivi una funzione Python che ordina per prezzo e ripristina l'ordine originale.", 512, true, true},
		{"Write a Python function to return a list in the original order.", 512, true, false},
		{"Write a Python function to sort items by price.", 128, false, false},
		{"Write a Python function to parse a date.", 512, true, false},
		{"Write a JavaScript function to sort items.", 512, true, false},
		{"Explain the complexity of sorting in Python.", 512, false, false},
		{"What is the capital of Ireland?", 256, false, false},
	} {
		history := []openCodeTurn{{"system", coderInstruction}, {"user", "Write a sorted Python function"}, {"assistant", "Done"}, {"user", tc.request}}
		original := slices.Clone(history)
		out := coderGenerationTurns(history, tc.limit)
		if !slices.Equal(original, history) || !slices.Equal(out[1:], history[1:]) || strings.Contains(out[0].Text, "plain loops") != tc.code || strings.Contains(out[0].Text, "enumerate") != tc.index {
			t.Fatalf("Unexpected instructions for %q at %d", tc.request, tc.limit)
		}
	}
}
