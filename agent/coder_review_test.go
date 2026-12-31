package main

import (
	"context"
	"crypto/tls"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"
)

func reviewExample() ([]openCodeTurn, coderAnswer, coderAnswer) {
	turns := []openCodeTurn{{"system", coderInstruction}, {"user", "Write a Python function to double x."}}
	draft := coderAnswer{Text: "def twice(x):\n    \"\"\"Double x.\"\"\"\n    return x", PromptTokens: 20, CompletionTokens: 16, Finish: "stop"}
	fixed := coderAnswer{Text: draft.Text + " * 2", PromptTokens: 120, CompletionTokens: 18, Finish: "stop"}
	return turns, draft, fixed
}

func TestCoderReviewOptIn(t *testing.T) {
	turns, _, _ := reviewExample()
	raw, _ := json.Marshal(turns)
	b := &openCodeBridge{owner: &agent{}}
	for _, v := range [][]string{{""}, {"true"}, {"1, 1"}, {"1", "1"}, {"1"}, nil} {
		r := httptest.NewRequest(http.MethodPost, "/", nil)
		for _, value := range v {
			r.Header.Add("X-Ramo-Review", value)
		}
		if slices.Equal(v, []string{"1"}) {
			r.Header.Add("X-Ramo-Local-Only", "1")
		}
		w := httptest.NewRecorder()
		b.serveCoderChat(w, r, openCodeRequest{Model: coderModel}, string(raw))
		// With no opt-in the regular access check runs.
		if len(v) > 0 && w.Code != 400 || len(v) == 0 && w.Code != 404 {
			t.Errorf("wrong status %v for %v", w.Code, v)
		}
	}
}

func TestCoderReviewEligibility(t *testing.T) {
	turns, draft, _ := reviewExample()
	saved := slices.Clone(turns)
	review := coderReviewTurns(turns, draft, 384)
	if len(review) != 4 || !slices.Equal(turns, saved) || !slices.Equal(review[:2], turns) || review[2].Role != "assistant" || review[2].Text != draft.Text || review[3].Role != "user" || !validCoderTurns(review) {
		t.Fatal("incorrect review context")
	}
	for _, c := range []*coderCall{{limit: 512, localOnly: true}, {limit: 512, pin: "peer"}} {
		answer, receipt := c.peerReview(turns, draft)
		if answer != draft || receipt.status != "skipped" || receipt.tokens != 0 {
			t.Fatal("sent a disallowed review")
		}
	}
	if coderReviewTurns(turns, draft, 383) != nil {
		t.Fatal("short task sent")
	}
	for _, q := range []string{"Explain a Python function.", "Write a JavaScript function.", "Write a Python function." + strings.Repeat("x", 7900)} {
		turns[1].Text = q
		if coderReviewTurns(turns, draft, 512) != nil {
			t.Fatal("ineligible task sent")
		}
	}
	for _, body := range []string{"This is prose.", "def f():\n    return 1\ndef g():\n    return 2", "def f():\n    return '<|im_end|>'"} {
		draft.Text = body
		if coderReviewTurns(saved, draft, 512) != nil {
			t.Fatal("ineligible draft sent")
		}
	}
}

func TestCoderReviewPreservesAmbiguousDraft(t *testing.T) {
	_, draft, fixed := reviewExample()
	for _, body := range []string{
		"KEEP", draft.Text, "the answer is\n" + fixed.Text, "def twice(x):\n    return x * 2",
		"def twice(x):\n    # missing body", "def twice(x):\n    \"\"\"Double x.\"\"\"\n    pass",
		fixed.Text + "\nprint(0)",
		strings.Replace(fixed.Text, "twice", "other", 1),
		strings.Replace(fixed.Text, "(x)", "(x,y)", 1), "```python\n" + fixed.Text,
	} {
		peer := fixed
		peer.Text = body
		if got, changed := coderCorrection(draft, peer, 512); changed || got != draft {
			t.Fatalf("accepted ambiguity %q", body)
		}
	}
	peer := fixed
	peer.Finish, peer.CompletionTokens = "length", 512
	if got, changed := coderCorrection(draft, peer, 512); changed || got != draft {
		t.Fatal("accepted truncation")
	}
	peer = fixed
	peer.Text = "```python\n" + peer.Text + "\n```"
	if got, changed := coderCorrection(draft, peer, 512); !changed || got.PromptTokens != draft.PromptTokens || got.Text != peer.Text || got.CompletionTokens != peer.CompletionTokens {
		t.Fatal("lost answer accounting")
	}
}

func TestCoderReviewReservesDeliveryTime(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	c := &coderCall{batch: &agentBatch{ctx: ctx}, limit: 512}
	turns, draft, _ := reviewExample()
	if got, receipt := c.peerReview(turns, draft); got != draft || receipt.status != "skipped" || receipt.elapsed != 0 {
		t.Fatal("late review did not immediately return the draft")
	}
}

func TestCoderPeerReviewPinnedLane(t *testing.T) {
	if !expertSupported {
		t.Skip("requires OpenCode support")
	}
	a, peer := settingsDesktop(policyOwner(t)), policyOwner(t)
	a.cluster, a.expert = loadClusters(a.me), expertFixturePath(t, "normal")
	pin, run := peer.fingerprint, randomID()
	clusterTrust(t, a, pin)
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	addr := listener.Addr().(*net.TCPAddr).AddrPort()
	r := route{scope: t.Context(), link: "fixture", run: run, source: addr.Addr(), target: addr}
	a.links[r.link] = &network{ctx: r.scope}
	a.browse, a.enabled[r.link] = true, true
	a.coder = newCoderNode(nil, a.me.path+".test-access", false)
	if !replacePrivate(a.coder.access, []byte("client-v1\n")) {
		t.Fatal("approval")
	}
	b := &openCodeBridge{owner: a}
	a.openCode = b
	on := true
	a.setOpenCodeLocked(command{OpenCodeEnabled: &on, Fingerprint: a.me.fingerprint})
	a.candidates[run] = &candidate{peerView: peerView{Id: run, Compatible: true}, routes: map[route]time.Time{r: time.Now().Add(time.Minute)}}
	a.cluster.ActiveID = randomID()
	a.cluster.Groups = []clusterGroup{{ID: a.cluster.ActiveID, Members: []string{pin}}}
	ctx, cancel := context.WithTimeout(t.Context(), 4*time.Second)
	defer cancel()
	c := &coderCall{batch: b.reserveBatchLocked(ctx, 1), limit: 512}
	a.coder.running[c.batch] = c
	defer c.close()
	turns, draft, fixed := reviewExample()
	if got, receipt := c.peerReview(turns, draft); got != draft || receipt.status != "skipped" {
		t.Fatal("no eligible peer")
	}
	a.cluster.online[pin] = clusterRoute{pin: pin, peer: run, observed: time.Now(), coder: true, coderSlots: 2, clusterAdvert: clusterAdvert{OS: "Linux"}}
	a.coder.occupied[pin] = 2
	dropped, drop := context.WithCancel(ctx)
	drop()
	if _, ok := c.reviewLane(dropped); ok || c.pin != "" {
		t.Fatal("reserved a cancelled review")
	}
	done := make(chan bool, 1)
	go func() {
		var checked bool
		defer func() { done <- checked }()
		raw, err := listener.Accept()
		if err != nil {
			return
		}
		defer raw.Close()
		conn := tls.Server(raw, peer.config(true, a.me.fingerprint))
		if conn.HandshakeContext(ctx) != nil {
			return
		}
		if hello, err := receive(conn); err != nil || hello != coderHello(run) {
			return
		}
		serveCoderJob(ctx, conn, run, func() bool { return true },
			func(_ context.Context, review []openCodeTurn, limit int) (coderAnswer, error) {
				checked = limit == 512 && slices.Equal(review, coderReviewTurns(turns, draft, 512))
				return fixed, nil
			})
	}()
	result := make(chan coderReviewReceipt, 1)
	go func() {
		got, receipt := c.peerReview(turns, draft)
		if got.Text != fixed.Text || got.PromptTokens != draft.PromptTokens {
			receipt.status = "wrong answer"
		}
		result <- receipt
	}()
	for {
		a.mu.Lock()
		waiting := c.reviewWake != nil
		if waiting {
			if a.coder.occupied[pin] != 2 {
				a.mu.Unlock()
				t.Fatal("oversubscribed")
			}
			a.releaseCoderLocked(&coderCall{pin: pin})
		}
		a.mu.Unlock()
		if waiting {
			break
		}
		if ctx.Err() != nil {
			t.Fatal("never waited for lane")
		}
		time.Sleep(time.Millisecond)
	}
	receipt := <-result
	if receipt.status != "revised" || receipt.tokens != 18 || a.coder.occupied[pin] != 1 || c.reviewWake != nil || c.pin != pin || !c.allowed() {
		t.Fatal("incorrect reservation, result or cleanup", receipt)
	}
	if !<-done {
		t.Fatal("unexpected peer request")
	}
	h := make(http.Header)
	receipt.write(h, draft.CompletionTokens)
	if h.Get("X-Ramo-Review") != "revised" || h.Get("X-Ramo-Review-Tokens") != "18" || h.Get("X-Ramo-Draft-Tokens") != "16" || h.Get("X-Ramo-Review-Ms") == "" {
		t.Fatal("incomplete receipt")
	}
	a.cluster.Groups[0].Members = nil
	if c.allowed() {
		t.Fatal("lost reviewer authorization before delivery")
	}
}
