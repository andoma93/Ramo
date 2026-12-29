package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"testing"
	"testing/synctest"
)

func TestAgentProtocol(t *testing.T) {
	reject := func(bank expertBank, frames ...[]byte) {
		t.Helper()
		for i, frame := range frames {
			if next, n, err := bank.plan("catalog", frame); err != errProtocol || n != 0 || next != bank {
				t.Fatalf("invalid frame %d changed the reservation or succeeded", i)
			}
		}
	}
	for code, m := range largeModels {
		blank, other := expertBank{}, largeModels[7-code]
		init, collect := m.header(agentInit, 0, 0), m.header(agentCollect, 0, 0)
		submit := binary.LittleEndian.AppendUint32(m.header(agentSubmit, 1, 1), m.vocabulary-1)
		changed := bytes.Clone(init)
		changed[2] ^= 1
		reject(blank, changed, init[:largeHeader-1], append(bytes.Clone(init), 1), m.header(agentInit, 1, 0),
			m.header(agentInit, 0, maxPrompt), submit, collect)
		for _, work := range []string{"stage", "moe", "qwen", "blocks"} {
			if _, _, err := blank.plan(work, init); err == nil {
				t.Fatalf("independent prompt admitted on %s", work)
			}
		}
		bank, n, err := blank.plan("catalog", init)
		if err != nil || n != 1 || bank != (expertBank{largeCode: code, largeLimit: maxAnswer, size: largeBudgetMiB * MiB}) {
			t.Fatal("incorrect reservation")
		}
		suffix, _, err := blank.planLarge(m.header(1, 1, 0))
		if err != nil {
			t.Fatal(err)
		}
		reject(suffix, init, submit, collect)
		reject(bank, init, collect, m.header(0, 0, 0), m.header(1, 1, 0),
			append(m.header(2, 0, 0), make([]byte, stageRowBytes)...), catalogHeader(t, cachePrepare, shapes[1]),
			submit[:len(submit)-1], append(bytes.Clone(submit), 0), m.header(agentSubmit, 1, 0),
			append(m.header(agentSubmit, 1, 2), make([]byte, 8)...),
			binary.LittleEndian.AppendUint32(m.header(agentSubmit, 0, 1), 0),
			binary.LittleEndian.AppendUint32(m.header(agentSubmit, maxAnswer+1, 1), 0),
			binary.LittleEndian.AppendUint32(other.header(agentSubmit, 1, 1), 0),
			binary.LittleEndian.AppendUint32(m.header(agentSubmit, 1, 1), m.vocabulary))
		running, n, err := bank.planLarge(submit)
		if err != nil || n != 1 || running.largePosition != 1 {
			t.Fatal("valid prompt rejected")
		}
		reject(running, init, submit, other.header(agentCollect, 0, 0), m.header(agentCollect, 1, 0),
			m.header(agentCollect, 0, 1), append(bytes.Clone(collect), 0))
		if next, n, err := running.planLarge(collect); err != nil || n != agentReplySize || next != running {
			t.Fatal("poll must preserve the reservation")
		}
		full, _, err := blank.planLarge(m.header(agentInit, 0, maxPrompt-1))
		if err != nil || full.largeLimit != largeContext-1 {
			t.Fatal("maximum context rejected")
		}
		longest := append(m.header(agentSubmit, maxAnswer, maxPrompt), make([]byte, 4*maxPrompt)...)
		if next, _, err := full.planLarge(longest); err != nil || next.largePosition != maxPrompt {
			t.Fatal("maximum prompt rejected")
		}
		binary.LittleEndian.PutUint32(longest[len(longest)-4:], m.vocabulary)
		reject(full, longest)
	}
}

func TestAgentProtocolCollectOnce(t *testing.T) {
	a, s, m := &agent{}, &session{ctx: t.Context()}, largeModels[4]
	poll := m.header(agentCollect, 0, 0)
	if _, err := a.agentReply(s, m, poll); err != errProtocol {
		t.Fatal("poll without a worker")
	}
	ch := make(chan []byte, 1)
	s.answer = ch
	ready := make([]byte, agentReplySize)
	ready[0], ready[1] = 1, 1
	ch <- ready
	close(ch)
	if got, err := a.agentReply(s, m, poll); err != nil || !bytes.Equal(got, ready) {
		t.Fatal("lost worker reply")
	}
	if _, err := a.agentReply(s, m, poll); err != errUnavailable {
		t.Fatal("replayed worker reply")
	}
}

func TestAgentProtocolHeartbeat(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		a, s, m := &agent{}, &session{ctx: ctx, answer: make(chan []byte)}, largeModels[4]
		poll := m.header(agentCollect, 0, 0)
		heartbeat := make([]byte, agentReplySize)
		heartbeat[0] = 1
		if got, err := a.agentReply(s, m, poll); err != nil || !bytes.Equal(got, heartbeat) {
			t.Fatal("invalid heartbeat for a pending answer")
		}
		cancel()
		if _, err := a.agentReply(s, m, poll); err != errUnavailable {
			t.Fatal("continued polling a canceled session")
		}
	})
}

func TestAgentProtocolGenerate(t *testing.T) {
	allow := func() bool { return true }
	for _, tc := range []struct {
		code        byte
		early, stop uint32
	}{{4, ^uint32(0), 100001}, {3, ^uint32(0), 151645}, {3, ^uint32(0), 151643}} {
		prompt := []byte{7, 0, 0, 0, 9, 0, 0, 0}
		want, output := []uint32{7, 9, 11, 12}, []uint32{tc.early, 11, 12, tc.stop}
		calls := 0
		reply := generateAgent(t.Context(), largeModels[tc.code], prompt, maxAnswer, allow, func(input []byte, n int) ([]byte, error) {
			if calls >= len(want) || n != 5 || len(input) != 4 || binary.LittleEndian.Uint32(input) != want[calls] {
				t.Fatalf("unexpected worker input at step %d", calls)
			}
			calls++
			return binary.LittleEndian.AppendUint32([]byte{1}, output[calls-1]), nil
		})
		if calls != 4 || len(reply) != agentReplySize || reply[0] != 1 || reply[1] != 2 ||
			binary.LittleEndian.Uint32(reply[18:]) != 11 || binary.LittleEndian.Uint32(reply[22:]) != 12 {
			t.Fatal("expected exactly two tokens before stop")
		}
	}
	calls := 0
	reply := generateAgent(t.Context(), largeModels[4], make([]byte, 4), maxAnswer, allow, func([]byte, int) ([]byte, error) {
		calls++
		return []byte{1, 1, 0, 0, 0}, nil
	})
	if calls != maxAnswer || len(reply) != agentReplySize || reply[1] != maxAnswer {
		t.Fatal("generation ignored the answer budget")
	}
}

func TestAgentProtocolAbort(t *testing.T) {
	m := largeModels[4]
	row := func(id uint32) []byte { return binary.LittleEndian.AppendUint32([]byte{1}, id) }
	for _, tc := range []struct {
		name   string
		tokens int
		output []byte
		err    error
	}{
		{"failed step", 1, row(1), errUnavailable},
		{"short reply", 1, []byte{1}, nil},
		{"bad status", 1, make([]byte, 5), nil},
		{"stop before text", 1, row(100001), nil},
		{"invalid output", 1, row(m.vocabulary), nil},
		{"missing prefill sentinel", 2, row(1), nil},
		{"unexpected decode sentinel", 1, row(^uint32(0)), nil},
	} {
		step := func([]byte, int) ([]byte, error) { return tc.output, tc.err }
		out := generateAgent(t.Context(), m, make([]byte, 4*tc.tokens), 1, func() bool { return true }, step)
		if out != nil {
			t.Errorf("published result after %s", tc.name)
		}
	}
	for _, revoke := range []bool{false, true} {
		for _, limit := range []int{1, 2} {
			ctx, cancel := context.WithCancel(t.Context())
			allowed, calls := true, 0
			out := generateAgent(ctx, m, make([]byte, 4), limit, func() bool { return allowed }, func([]byte, int) ([]byte, error) {
				calls++
				if revoke {
					allowed = false
				} else {
					cancel()
				}
				return row(1), nil
			})
			cancel()
			if out != nil || calls != 1 {
				t.Fatal("continued or published after cancellation or revocation")
			}
		}
	}
}

func TestAgentProtocolUnpack(t *testing.T) {
	task := preparedTask{m: largeModels[4], agentTask: agentTask{MaxTokens: 2},
		input: generationInput{ids: []uint32{7, 9}, codec: &largeTokenizer{code: 4, pieces: []string{"", "A", "B"}}}}
	frame := make([]byte, agentReplySize)
	frame[0], frame[1] = 1, 2
	binary.BigEndian.PutUint64(frame[2:], 6)
	binary.BigEndian.PutUint64(frame[10:], 10)
	binary.LittleEndian.PutUint32(frame[18:], 1)
	binary.LittleEndian.PutUint32(frame[22:], 2)
	var result agentResult
	s, err := unpackAgent(task, frame, 13, &result)
	if err != nil || result.Text != "AB" || result.CompletionTokens != 2 || s.Setup != 3 || s.Prefill != 3 || s.Decode != 4 {
		t.Fatal("wrong decoded answer or timing sample")
	}
	task.MaxTokens = 3
	if s, err := unpackAgent(task, frame, 13, &result); err != nil || s.Decode != 2 {
		t.Fatal("missing decode step for the stop token")
	}
	task.MaxTokens = 2
	bad := func(data []byte) {
		t.Helper()
		var got agentResult
		if _, err := unpackAgent(task, data, 13, &got); err != errProtocol || got != (agentResult{}) {
			t.Fatal("malformed answer accepted")
		}
	}
	bad(frame[:len(frame)-1])
	bad(append(bytes.Clone(frame), 0))
	// Invalid status, heartbeat, excess tokens, impossible timing, or unknown pieces.
	for _, mutation := range [][2]byte{{0, 0}, {1, 0}, {1, 3}, {9, 0}, {17, 5}, {17, 14}, {18, 0}, {22, 3}} {
		data := bytes.Clone(frame)
		data[mutation[0]] = mutation[1]
		bad(data)
	}
}
