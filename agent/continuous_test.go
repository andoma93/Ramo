package main

import (
	"context"
	"encoding/binary"
	"testing"
	"time"

	"github.com/andoma93/Ramo/agent/dispatch"
)

func TestContinuousLease(t *testing.T) {
	m := largeModels[vulkanModelCode]
	blank := expertBank{}
	expect := func(bank expertBank, frame []byte, want int) expertBank {
		t.Helper()
		next, n, err := bank.plan("catalog", frame)
		if want == 0 {
			if err != errProtocol || next != bank || n != 0 {
				t.Fatal("invalid transition changed lease")
			}
		} else if err != nil || n != want {
			t.Fatalf("expected %d reply bytes, got %d (%v)", want, n, err)
		}
		return next
	}
	step := func(slot int, skip uint16, token uint32) []byte {
		data := batchFrame()
		binary.LittleEndian.PutUint16(data[slot*6:], skip)
		binary.LittleEndian.PutUint32(data[slot*6+2:], token)
		return append(m.header(batchStep, 0, 0), data...)
	}
	init, finish := m.header(batchInit, batchQ4, 0), m.header(batchFinish, 0, 0)
	expect(blank, m.header(batchInit, 3, 0), 0)
	expect(blank, largeModels[3].header(batchInit, batchBF16, 0), 0)
	expect(blank, step(0, 0, 1), 0)
	expect(blank, finish, 0)
	expect(blank, append(m.header(batchInit, batchQ4, 0), 1), 0)
	for _, mode := range []byte{batchBF16, batchQ4} {
		b := expect(blank, m.header(batchInit, mode, 0), 1)
		if b.continuous.mode != mode || b.size != largeBudgetMiB*MiB {
			t.Fatal("wrong model or reservation")
		}
		for _, frame := range [][]byte{init, finish, m.header(agentInit, 0, 0), m.header(agentCollect, 0, 0), step(0, continueSlot, 0),
			step(0, 0, m.vocabulary), step(0, maxPrompt, 0), step(0, 0, idleToken), step(1, continueSlot, idleToken),
			step(0, 0, 1)[:largeHeader+11], append(step(0, 0, 0), 1)} {
			expect(b, frame, 0)
		}
		pair := step(0, maxPrompt-1, m.vocabulary-1)
		copy(pair[largeHeader+6:], step(1, 0, 0)[largeHeader+6:])
		b = expect(b, pair, stepReply)
		for range maxAnswer - 1 {
			b = expect(b, step(1, continueSlot, 0), stepReply)
		}
		expect(b, step(1, continueSlot, 0), 0)
		for range maxBatchStarts - 2 {
			b = expect(b, step(1, 0, 1), stepReply)
		}
		expect(b, step(1, 0, 1), 0)
		for range largeContext - 2 {
			b = expect(b, step(0, continueSlot, 0), stepReply)
		}
		expect(b, step(0, continueSlot, 0), 0)
		closed := expect(b, finish, 1)
		for _, frame := range [][]byte{init, finish, step(1, continueSlot, 0), m.header(agentInit, 0, 0), m.header(agentCollect, 0, 0)} {
			expect(closed, frame, 0)
		}
	}
}

func TestContinuousTokens(t *testing.T) {
	m := largeModels[4]
	task := preparedTask{agentTask: agentTask{MaxTokens: 3}, m: m, input: generationInput{ids: []uint32{12, 13}, codec: &largeTokenizer{code: 4}}}
	s := &generationSlot{ctx: t.Context(), task: task}
	for i, token := range []uint32{idleToken, 42, 6, 100001} {
		data := batchFrame()
		s.input(data)
		if binary.LittleEndian.Uint32(data[2:]) != []uint32{12, 13, 42, 6}[i] || binary.LittleEndian.Uint16(data) != []uint16{1, continueSlot, continueSlot, continueSlot}[i] {
			t.Fatal("wrong reset or autoregressive input")
		}
		done, err := s.advance(token, s.start.Add(time.Second*time.Duration(i+1)), 512, time.Millisecond)
		if err != nil || done != (i == 3) {
			t.Fatal("incorrect completion")
		}
	}
	if s.row[1] != 2 || binary.LittleEndian.Uint32(s.row[18:]) != 42 || binary.LittleEndian.Uint32(s.row[22:]) != 6 ||
		binary.BigEndian.Uint64(s.row[2:]) != uint64(2*time.Second) || binary.BigEndian.Uint64(s.row[10:]) != uint64(4*time.Second) {
		t.Fatal("timings or stop token handling incorrect")
	}
	for _, r := range s.reads {
		if r != (dispatch.ReadSample{Tokens: 2, Bytes: 1024, Wait: 2 * time.Millisecond}) {
			t.Fatal("incorrect per-phase demand")
		}
	}
	for _, tt := range []struct {
		pos   int
		token uint32
	}{{0, 1}, {1, idleToken}, {1, m.vocabulary}, {1, 100001}} {
		bad := &generationSlot{ctx: t.Context(), task: task, pos: tt.pos}
		if _, err := bad.advance(tt.token, time.Now(), 0, 0); err == nil {
			t.Fatal("accepted invalid token")
		}
	}
}

func TestContinuousCancellation(t *testing.T) {
	ctx, stop := context.WithCancel(t.Context())
	other, cancel := context.WithCancel(t.Context())
	defer cancel()
	g := &continuousGrant{bridge: &openCodeBridge{owner: &agent{}}, ctx: ctx, cancel: stop}
	g.slots = [2]*generationSlot{{ctx: other}, {ctx: other}}
	g.slots[0] = nil
	g.cancelIfEmpty()
	if ctx.Err() != nil {
		t.Fatal("a completed job aborted its sibling")
	}
	cancel()
	g.cancelIfEmpty()
	if ctx.Err() == nil {
		t.Fatal("last cancellation left grant live")
	}
}
