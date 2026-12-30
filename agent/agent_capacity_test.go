package main

import (
	"context"
	"encoding/binary"
	"errors"
	"os"
	"testing"
	"testing/synctest"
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

func TestAgentResidentHeadroom(t *testing.T) {
	const total = 24 * 1024
	m := largeModels[4]
	key := modelKey{model: m, end: m.layers, helper: "metal"}
	for _, tc := range []struct {
		name       string
		available  int
		footprints []int
		risk       string
		credit     int
		pair       bool
	}{
		{"cold", 6803, nil, "medium-high", 0, false},
		{"warm pair", 6803, []int{1300, 1200}, "medium-high", 2500, true},
		{"just enough", 6803, []int{1088}, "medium-high", 1088, true},
		{"just short", 6803, []int{1087}, "medium-high", 1087, false},
		{"risk still applies", 6803, []int{1300, 1200}, "low", 2500, false},
		{"reserve plus one helper", 5120, []int{1500, 1300}, "medium-high", 2800, true},
		{"below reserve floor", 5119, []int{1500, 1300}, "medium-high", 0, false},
		{"missing reading", 6803, []int{1200, 0}, "medium-high", 0, false},
		{"oversize", 6803, []int{1200, 2049}, "medium-high", 0, false},
		{"too many helpers", 6803, []int{1100, 1100, 1100}, "medium-high", 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := &agent{expert: key.helper, team: &agentTeam{metal: make(map[*modelProcess]bool)}}
			a.hardware.TotalMiB = total
			sizes := make(map[*os.Process]uint64)
			for _, mib := range tc.footprints {
				p := idleFixture(key)
				p.process = &os.Process{}
				a.team.metal[p] = true
				sizes[p.process] = uint64(mib) * MiB
			}
			credit := a.residentAgentMiBLocked(m, tc.available, func(p *os.Process) uint64 { return sizes[p] })
			if credit != tc.credit {
				t.Fatalf("credited %d MiB, want %d", credit, tc.credit)
			}
			if fitsMetalPair(total, tc.available+credit, agentPairBudgetMiB, riskPercent(tc.risk), maxGrantMiB, false) != tc.pair {
				t.Fatalf("expected pair eligibility %t", tc.pair)
			}
		})
	}
}

func TestAgentResidentIdentity(t *testing.T) {
	m := largeModels[4]
	for _, tc := range []struct {
		name   string
		change func(*modelProcess)
	}{
		{"different model", func(p *modelProcess) { p.key.model = largeModels[3] }},
		{"other helper", func(p *modelProcess) { p.key.helper = "other" }},
		{"remote owner", func(p *modelProcess) { p.key.pin = "peer" }},
		{"prefix", func(p *modelProcess) { p.key.end-- }},
		{"suffix", func(p *modelProcess) { p.key.first++ }},
		{"missing process", func(p *modelProcess) { p.process = nil }},
		{"terminated", func(p *modelProcess) { p.cancel() }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := idleFixture(modelKey{model: m, end: m.layers, helper: "metal"})
			p.process = &os.Process{}
			tc.change(p)
			a := &agent{expert: "metal", team: &agentTeam{metal: map[*modelProcess]bool{p: true}}}
			a.hardware.TotalMiB = 24 * 1024
			credit := a.residentAgentMiBLocked(m, 6803, func(*os.Process) uint64 {
				t.Fatal("queried an ineligible process")
				return 0
			})
			if credit != 0 {
				t.Fatalf("credited %d MiB", credit)
			}
		})
	}
}

func TestAgentResidentLifecycle(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		a := &agent{expert: "metal", team: &agentTeam{}}
		a.hardware.TotalMiB = 24 * 1024
		m := largeModels[4]
		p := idleFixture(modelKey{model: m, end: m.layers, helper: a.expert})
		p.process = &os.Process{}
		defer p.cancel()
		a.trackAgent(p)
		a.mu.Lock()
		idle := a.registerIdleLocked(p)
		credit := a.residentAgentMiBLocked(m, 6803, func(*os.Process) uint64 { return 1300*MiB + MiB - 1 })
		a.evictLocked(idle)
		tracked := a.team.metal[p]
		a.mu.Unlock()
		if credit != 1300 || tracked {
			t.Fatalf("credit %d MiB, tracked after eviction %t", credit, tracked)
		}
		active := idleFixture(p.key)
		a.trackAgent(active)
		active.cancel()
		synctest.Wait()
		if len(a.team.metal) != 0 {
			t.Fatal("exited worker still tracked")
		}
	})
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
