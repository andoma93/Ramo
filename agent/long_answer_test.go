package main

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"strings"
	"testing"
	"time"
)

func TestExplicitLongProfile(t *testing.T) {
	for _, tc := range []struct {
		model string
		max   int
	}{
		{largeModels[4].id, 64}, {mixedDeepSeek, 64}, {q4DeepSeek, 512},
	} {
		for _, n := range []int{0, 1, 64, 65, 128, 255, 256, 512, 513} {
			raw, _ := json.Marshal(map[string]any{"tasks": []agentTask{{ID: "a", Model: tc.model, Prompt: "hi", MaxTokens: n}}})
			_, err := parseTasks(raw)
			if (err == nil) != (n > 0 && n <= tc.max) {
				t.Fatalf("invalid task admission for %s budget %d", tc.model, n)
			}
			r := openCodeRequest{Model: workerPrefix + tc.model, MaxTokens: &n}
			if r.limit() != min(n, tc.max) {
				t.Fatal("wrong OpenCode cap")
			}
			r.MaxCompletion, r.MaxTokens = &n, nil
			if r.limit() != min(n, tc.max) {
				t.Fatal("wrong completion cap")
			}
		}
	}
	for _, system := range []string{"Complete the task in full.", "Answer briefly.", "Arbitrary instructions."} {
		transcript, _ := json.Marshal([]openCodeTurn{{"system", system}, {"user", "Test"}})
		_, ok := workerTranscript(q4DeepSeek, string(transcript))
		if ok != (system == "Complete the task in full.") {
			t.Fatal("worker instruction mismatch")
		}
	}
}

func TestLongLocalAndContinuousCounts(t *testing.T) {
	m := largeModels[4]
	for _, n := range []int{1, 64, 65, 128, 255, 256, 511, 512} {
		codec := &largeTokenizer{code: 4, pieces: []string{"", "x"}}
		job := preparedTask{agentTask: agentTask{Model: q4DeepSeek, MaxTokens: n}, m: m, input: generationInput{ids: []uint32{1}, codec: codec}}
		s := &generationSlot{task: job, ctx: t.Context()}
		for i := 1; i <= n; i++ {
			s.input(batchFrame())
			done, err := s.advance(1, s.start.Add(time.Duration(i)*time.Millisecond), 64, time.Microsecond)
			if err != nil || done != (i == n) {
				t.Fatalf("bad step %d/%d", i, n)
			}
		}
		first := true
		local := generateAgent(t.Context(), m, job.tokenBytes(nil), n, func() bool { return true }, func([]byte, int) ([]byte, error) {
			if first {
				time.Sleep(time.Microsecond)
				first = false
			}
			return []byte{1, 1, 0, 0, 0}, nil
		})
		for _, data := range [][]byte{local, s.row} {
			var result agentResult
			if _, err := unpackAgent(job, data, time.Second, &result); err != nil || result.CompletionTokens != n || result.Text != strings.Repeat("x", n) {
				t.Fatalf("lost tokens for %d", n)
			}
			if n > maxAnswer {
				binary.BigEndian.PutUint16(data, 513)
				if _, err := unpackAgent(job, data, time.Second, &result); err == nil {
					t.Fatal("accepted out-of-bounds reply")
				}
			}
		}
	}
}

func TestLongContinuousBudget(t *testing.T) {
	m := largeModels[4]
	var b expertBank
	for _, mode := range []byte{localQ4, 0, 255} {
		if _, _, err := b.planContinuous(m, m.header(batchInit, mode, 0)); err == nil {
			t.Fatal("accepted local or unknown mode")
		}
	}
	b, _, err := b.planContinuous(m, m.header(batchInit, batchQ4Long, 0))
	if err != nil {
		t.Fatal(err)
	}
	frame := append(m.header(batchStep, 0, 0), batchFrame()...)
	for slot := range 2 {
		row := frame[largeHeader+slot*6:]
		binary.LittleEndian.PutUint16(row, maxPrompt-1)
		binary.LittleEndian.PutUint32(row[2:], 1)
	}
	for i := 0; i < maxPrompt-1+longAnswer; i++ {
		b, _, err = b.planContinuous(m, frame)
		if err != nil {
			t.Fatal("early stop at", i)
		}
		for slot := range 2 {
			binary.LittleEndian.PutUint16(frame[largeHeader+slot*6:], continueSlot)
		}
	}
	if _, _, err = b.planContinuous(m, frame); err == nil {
		t.Fatal("allowed overdraft")
	}
}

func TestLocalQ4CapacityIdentity(t *testing.T) {
	m := largeModels[4]
	key := modelKey{mode: localQ4, model: m, end: m.layers, helper: "test"}
	p := idleFixture(key)
	p.process = &os.Process{}
	a := &agent{expert: "test", team: &agentTeam{metal: map[*modelProcess]bool{p: true}}}
	a.hardware.TotalMiB = 24576
	read := func(*os.Process) uint64 { return 1000 * MiB }
	if a.residentAgentMiBLocked(m, 6200, read) != 0 || a.residentModeMiBLocked(m, localQ4, 6200, read) != 1000 {
		t.Fatal("credited wrong precision")
	}
}

func TestLongQ4RequiresBothCapabilities(t *testing.T) {
	for _, tc := range []struct {
		os, id, revision, workload string
		q4, long                   bool
	}{
		{"Linux", agentCapability, q4Capability, longQ4Capability, true, true},
		{"Linux", agentCapability, q4Capability, "", true, false},
		{"Linux", agentCapability, q4Capability, "unknown", true, false},
		{"Linux", agentCapability, continuousCapability, longQ4Capability, false, false},
		{"Linux", "", q4Capability, longQ4Capability, false, false},
		{"macOS", agentCapability, q4Capability, longQ4Capability, false, false},
	} {
		device := clusterRoute{clusterAdvert: clusterAdvert{OS: tc.os}}
		device.readAgentCapabilities(packet{Id: tc.id, Revision: tc.revision, Workload: tc.workload})
		if device.q4 != tc.q4 || device.longQ4 != tc.long {
			t.Fatalf("unexpected precision capability for %+v", tc)
		}
	}
}

func TestQ4WarmReuseBounds(t *testing.T) {
	const reserve = 3072
	for _, tc := range []struct {
		free int
		used uint64
		ok   bool
	}{
		{reserve, largeBudgetMiB * MiB, true},
		{reserve - 1, largeBudgetMiB * MiB, false},
		{reserve, largeBudgetMiB*MiB + 1, false},
		{reserve + largeBudgetMiB, 0, false},
		{reserve + largeBudgetMiB - 1, MiB - 1, false},
		{reserve + largeBudgetMiB - 1, MiB, true},
	} {
		if fitsQ4Reuse(tc.free, reserve, tc.used) != tc.ok {
			t.Fatalf("invalid warm reuse accounting for %+v", tc)
		}
	}
}

func TestContinuousRejectsInvalidLimits(t *testing.T) {
	for _, job := range []agentTask{
		{Model: q4DeepSeek, MaxTokens: longAnswer + 1},
		{Model: mixedDeepSeek, MaxTokens: maxAnswer + 1},
		{Model: q4DeepSeek, MaxTokens: 0},
	} {
		s := generationSlot{task: preparedTask{agentTask: job}}
		if _, err := s.advance(0, time.Now(), 0, 0); err == nil {
			t.Fatal("unexpected admission")
		}
	}
}
