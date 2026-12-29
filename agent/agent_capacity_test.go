package main

import (
	"context"
	"encoding/binary"
	"errors"
	"testing"
	"time"

	"github.com/andoma93/Ramo/agent/dispatch"
)

func TestAgentPairHeadroom(t *testing.T) {
	const total, reserve, budget = 24 * 1024, 3072, agentPairBudgetMiB
	for _, risk := range []string{"low", "medium", "medium-high", "high"} {
		percent := riskPercent(risk)
		minimum := reserve + (budget*100+percent-1)/percent
		if !fitsMetalPair(total, minimum, budget, percent, budget, false) ||
			fitsMetalPair(total, minimum-1, budget, percent, budget, false) {
			t.Errorf("incorrect boundary for %s risk", risk)
		}
	}
	for _, test := range []struct {
		name                                       string
		physical, available, metal, percent, limit int
		pressure                                   bool
	}{
		{"no GPU", total, total, 0, 100, budget, false},
		{"small GPU", total, total, budget - 1, 100, budget, false},
		{"pressure", total, total, budget, 100, budget, true},
		{"fixed limit", total, total, budget, 100, budget - 1, false},
		{"no risk", total, total, budget, 0, budget, false},
		{"invalid risk", total, total, budget, 101, budget, false},
		{"no headroom", total, reserve, budget, 100, budget, false},
		{"cannot add VRAM", total, reserve + budget - 1, total, 100, budget, false},
		{"minimum reserve", 8 * 1024, 2048 + budget - 1, budget, 100, budget, false},
		{"overreported free RAM", budget, total, budget, 100, budget, false},
	} {
		if fitsMetalPair(test.physical, test.available, test.metal, test.percent, test.limit, test.pressure) {
			t.Error(test.name)
		}
	}
}

func TestAgentPairStatus(t *testing.T) {
	r := clusterRoute{agents: true, paired: true, clusterAdvert: clusterAdvert{OS: "macOS", GPU: true, MiB: agentPairBudgetMiB}}
	if !r.acceptsPair() {
		t.Fatal("paired Mac unavailable")
	}
	for _, downgrade := range []func(*clusterRoute){
		func(r *clusterRoute) { r.agents = false },
		func(r *clusterRoute) { r.paired = false },
		func(r *clusterRoute) { r.legacy = true },
		func(r *clusterRoute) { r.OS = "Linux" },
		func(r *clusterRoute) { r.GPU = false },
		func(r *clusterRoute) { r.MiB-- },
	} {
		weak := r
		downgrade(&weak)
		if weak.acceptsPair() {
			t.Error("accepted a partial capability")
		}
	}
}

func TestAgentPairRendezvous(t *testing.T) {
	b := &agentBatch{openCodeBridge: &openCodeBridge{owner: &agent{}}, joins: make(map[string]chan peerPartner)}
	w := dispatch.Worker{ID: "peer", Slots: 2, Parallel: true}
	cancelled, cancel := context.WithCancel(t.Context())
	cancel()
	if reply := b.peerTask(cancelled, w, preparedTask{}); !errors.Is(reply.err, context.Canceled) {
		t.Fatal("ignored cancellation")
	}
	if reply := b.peerTask(t.Context(), w, preparedTask{}); !errors.Is(reply.err, dispatch.ErrSerial) {
		t.Fatal("missed join should allow serial admission")
	}
}

func TestAgentPairResults(t *testing.T) {
	answer := peerAnswer{data: make([]byte, agentReplySize*2), label: "Peer"}
	binary.BigEndian.PutUint64(answer.data[10:], uint64(time.Second))
	binary.BigEndian.PutUint64(answer.data[agentReplySize+10:], uint64(3*time.Second))
	first, second := answer.split()
	for i, r := range []peerAnswer{first, second} {
		if r.err != nil || len(r.data) != agentReplySize || cap(r.data) != agentReplySize || r.pairedTotal != 3*time.Second ||
			r.label != answer.label || time.Duration(binary.BigEndian.Uint64(r.data[10:])) != time.Duration(2*i+1)*time.Second {
			t.Fatal("lost worker or timing information")
		}
	}
	for _, failure := range []error{nil, dispatch.ErrSerial, errAgent} {
		first, second := (peerAnswer{err: failure}).split()
		if failure == nil {
			failure = errProtocol
		}
		if first.err != failure || second.err != failure {
			t.Fatal("inconsistent fallback")
		}
	}
}
