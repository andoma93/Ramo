package main

import (
	"context"
	"net/http"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"
)

// This is an extra model pass, never an evaluator. Neither host executes the
// draft. The peer sees the conversation and the proposed answer as separate
// turns, with exactly the same permissions and limits as a normal assignment.
const coderReviewInstruction = "The draft may be wrong. Check it against every part of the original request, especially state updates, invalid input, and boundaries. Return a complete corrected Python function with the same signature. Include the requested docstring in one short line. Do not output explanations or tests."

type coderReviewReceipt struct {
	status  string
	tokens  int
	elapsed time.Duration
}

func (r coderReviewReceipt) write(h http.Header, draftTokens int) {
	h.Set("X-Ramo-Review", r.status)
	h.Set("X-Ramo-Review-Ms", strconv.FormatInt(r.elapsed.Milliseconds(), 10))
	h.Set("X-Ramo-Review-Tokens", strconv.Itoa(r.tokens))
	h.Set("X-Ramo-Draft-Tokens", strconv.Itoa(draftTokens))
}

// Restrict changes to one function with an unambiguous single-line signature.
// This format guard cannot establish correctness or safety of generated code.
var coderSignature = regexp.MustCompile(`^def [a-zA-Z_][a-zA-Z_0-9]*\([^()\n]*\)( *-> *[^:]+)?:$`)
var coderReturns = regexp.MustCompile(`(?m)^\s*return\b`)

func coderFunction(text string) (string, string, bool) {
	text = strings.TrimSpace(text)
	if strings.HasPrefix(text, "```") {
		first, rest, ok := strings.Cut(text, "\n")
		if !ok || !slices.Contains([]string{"```", "```python", "```py", "```python3"}, strings.ToLower(strings.TrimSpace(first))) || !strings.HasSuffix(rest, "\n```") {
			return "", "", false
		}
		text = strings.TrimSpace(strings.TrimSuffix(rest, "\n```"))
	}
	signature, body, ok := strings.Cut(text, "\n")
	if !ok || !coderSignature.MatchString(signature) || strings.Contains(text, "```") {
		return "", "", false
	}
	hasStatement := false
	for line := range strings.SplitSeq(body, "\n") {
		if line != "" && line[0] != '\t' && line[0] != ' ' {
			return "", "", false
		}
		if s := strings.TrimSpace(line); s != "" && !strings.HasPrefix(s, "#") {
			hasStatement = true
		}
	}
	return signature, strings.TrimSpace(body), hasStatement
}

func coderReviewTurns(turns []openCodeTurn, draft coderAnswer, limit int) []openCodeTurn {
	if limit < 384 || !validCoderTurns(turns) || !validCoderReply(draft, limit) || draft.Finish != "stop" {
		return nil
	}
	request := turns[len(turns)-1].Text
	if !coderPython.MatchString(request) || !coderImplementation.MatchString(request) {
		return nil
	}
	if _, _, ok := coderFunction(draft.Text); !ok {
		return nil
	}
	review := append(slices.Clone(turns), openCodeTurn{"assistant", draft.Text}, openCodeTurn{"user", coderReviewInstruction})
	if !validCoderTurns(review) {
		return nil
	}
	return review
}

func coderCorrection(draft, peer coderAnswer, limit int) (coderAnswer, bool) {
	if !validCoderReply(peer, limit) || peer.Finish != "stop" {
		return draft, false
	}
	before, oldBody, ok := coderFunction(draft.Text)
	after, newBody, corrected := coderFunction(peer.Text)
	documented := func(s string) bool { return strings.HasPrefix(s, "\"\"\"") || strings.HasPrefix(s, "'''") }
	if !ok || !corrected || before != after || oldBody == newBody || documented(oldBody) && !documented(newBody) ||
		coderReturns.MatchString(oldBody) && !coderReturns.MatchString(newBody) {
		return draft, false
	}
	peer.PromptTokens = draft.PromptTokens
	return peer, true
}

// Reuse the original admission after its primary slot has been released.
// First passes always take free slots first. Waiting reviews hold no slot.
func (c *coderCall) reviewLane(ctx context.Context) (clusterRoute, bool) {
	a := c.batch.owner
	a.mu.Lock()
	defer a.mu.Unlock()
	defer func() { c.reviewWake = nil }()
	for ctx.Err() == nil && a.coderAllowedLocked(c) {
		peers := a.coderTargetsLocked(time.Now())
		if len(peers) == 0 {
			break
		}
		n := a.coder
		if len(n.queue) == 0 {
			for _, p := range peers {
				// Extra adaptive slots are reserved for comparable first passes.
				if n.occupied[p.pin] < min(p.coderSlots, 4) {
					c.pin = p.pin
					n.occupied[p.pin]++
					a.team.reserved[p.pin] = time.Time{}
					a.changed()
					return p, true
				}
			}
		}
		wake := make(chan struct{})
		c.reviewWake = wake
		a.mu.Unlock()
		select {
		case <-ctx.Done():
		case <-wake:
		}
		a.mu.Lock()
	}
	return clusterRoute{}, false
}

func (c *coderCall) peerReview(turns []openCodeTurn, draft coderAnswer) (coderAnswer, coderReviewReceipt) {
	receipt := coderReviewReceipt{status: "skipped"}
	if c.pin != "" || c.localOnly {
		return draft, receipt
	}
	review := coderReviewTurns(turns, draft, c.limit)
	if review == nil {
		return draft, receipt
	}
	start := time.Now()
	// Reserve time to deliver the original draft even if the second worker
	// times out. Both waiting and generation spend the same remaining budget.
	deadline, ok := c.batch.ctx.Deadline()
	if !ok || time.Until(deadline) <= 2*time.Second {
		return draft, receipt
	}
	budget, finish := context.WithDeadline(c.batch.ctx, deadline.Add(-2*time.Second))
	defer finish()
	wait, cancel := context.WithTimeout(budget, 15*time.Second)
	target, ok := c.reviewLane(wait)
	cancel()
	if !ok {
		receipt.elapsed = time.Since(start)
		return draft, receipt
	}
	a := c.batch.owner
	ctx, stop := context.WithTimeout(budget, 90*time.Second)
	peer, _, err := a.remoteCoder(ctx, target, review, c.limit)
	a.mu.Lock()
	accepted := err == nil && ctx.Err() == nil && a.coderAllowedLocked(c)
	stop()
	a.releaseCoderLocked(c)
	// Keep the peer binding through delivery only when using its answer.
	answer := draft
	if accepted {
		receipt.status, receipt.tokens = "kept", peer.CompletionTokens
		if updated, changed := coderCorrection(draft, peer, c.limit); changed {
			receipt.status = "revised"
			answer = updated
		}
	}
	if receipt.status != "revised" {
		c.pin = ""
	}
	a.changed()
	a.mu.Unlock()
	receipt.elapsed = time.Since(start)
	return answer, receipt
}
