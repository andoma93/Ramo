package main

import (
	"context"
	"encoding/binary"
	"time"
)

// Announced only inside the authenticated node status reply. Old clients ignore
// the optional packet ID. Old providers never see an independent prompt.
const (
	agentCapability      = "agents-v1"
	agentInit       byte = 3
	agentSubmit     byte = 4
	agentCollect    byte = 5
	// Success, count (0 for a heartbeat), first token ns, total ns, token IDs.
	agentReplySize = 18 + 4*maxAnswer
)

// A complete task owns one model, grant and attention cache. No model paths,
// host commands, tool invocations or writable files are accepted over the wire.
func (bank expertBank) planAgent(m largeModel, body []byte) (expertBank, int, error) {
	phase, limit, n := body[22], body[23], binary.BigEndian.Uint16(body[24:])
	if phase == agentInit {
		if bank != (expertBank{}) || limit != 0 || n >= maxPrompt || len(body) != largeHeader {
			return bank, 0, errProtocol
		}
		return expertBank{largeCode: m.code, largeLimit: n + maxAnswer, size: largeBudgetMiB * MiB}, 1, nil
	}
	if bank.largeCode != m.code || bank.largeSplit != 0 || bank.size != largeBudgetMiB*MiB {
		return bank, 0, errProtocol
	}
	switch phase {
	case agentSubmit:
		if bank.largePosition != 0 || n < 1 || n > maxPrompt || n+maxAnswer-1 != bank.largeLimit || limit < 1 || limit > maxAnswer || len(body) != largeHeader+4*int(n) {
			return bank, 0, errProtocol
		}
		for p := largeHeader; p < len(body); p += 4 {
			if binary.LittleEndian.Uint32(body[p:]) >= m.vocabulary {
				return bank, 0, errProtocol
			}
		}
		bank.largePosition = n
		return bank, 1, nil
	case agentCollect:
		if bank.largePosition > 0 && n == 0 && limit == 0 && len(body) == largeHeader {
			return bank, agentReplySize, nil
		}
	}
	return bank, 0, errProtocol
}

func (a *agent) agentReply(s *session, m largeModel, body []byte) ([]byte, error) {
	phase := body[22]
	if phase == agentSubmit || phase == agentPairSubmit {
		if s.answer != nil || s.compute == nil || (phase == agentPairSubmit) != (s.pairCompute != nil) {
			return nil, errProtocol
		}
		out := make(chan []byte, 1)
		s.answer = out
		// The provider generates the entire answer without waiting for the network.
		// The existing control channel cancels the worker on disconnect/revocation.
		go func() {
			defer close(out)
			allowed := func() bool {
				a.mu.Lock()
				defer a.mu.Unlock()
				return a.authorizedLocked(s) && a.catalog.allowed(m.id)
			}
			var reply []byte
			if phase == agentPairSubmit {
				reply = a.generateAgentPair(s, m, body, allowed)
			} else {
				reply = generateAgent(s.ctx, m, body[largeHeader:], int(body[23]), allowed, s.compute.largeStep)
			}
			if reply != nil {
				out <- reply
			}
		}()
		return []byte{1}, nil
	}
	if s.answer == nil || (phase == agentPairCollect) != (s.pairCompute != nil) {
		return nil, errProtocol
	}
	select {
	case <-s.ctx.Done():
		return nil, errUnavailable
	case result := <-s.answer:
		if result == nil || s.ctx.Err() != nil {
			return nil, errUnavailable
		}
		return result, nil
	case <-time.After(5 * time.Second):
		heartbeat := make([]byte, agentReplySize)
		heartbeat[0] = 1
		if phase == agentPairCollect {
			heartbeat = append(heartbeat, heartbeat...)
		}
		return heartbeat, nil
	}
}

func generateAgent(ctx context.Context, m largeModel, prompt []byte, limit int, allowed func() bool, step func([]byte, int) ([]byte, error)) []byte {
	if limit < 1 || limit > longAnswer || limit > maxAnswer && m.code != vulkanModelCode {
		return nil
	}
	result := newAnswer(limit)
	count := 0
	start := time.Now()
	codec := largeTokenizer{code: m.code}
	var token uint32
	for i := 0; i < len(prompt)/4+limit-1; i++ {
		if ctx.Err() != nil || !allowed() {
			return nil
		}
		var input []byte
		if i < len(prompt)/4 {
			input = prompt[4*i : 4*i+4]
		} else {
			input = binary.LittleEndian.AppendUint32(nil, token)
		}
		row, err := step(input, 5)
		if err != nil || len(row) != 5 || row[0] != 1 {
			return nil
		}
		token = binary.LittleEndian.Uint32(row[1:])
		if i+1 < len(prompt)/4 {
			// Both helpers can skip the output projection on early prompt rows.
			if token != ^uint32(0) {
				return nil
			}
			continue
		}
		if token >= m.vocabulary {
			return nil
		}
		if codec.stop(token) {
			break
		}
		if count == 0 {
			binary.BigEndian.PutUint64(result[2:], uint64(time.Since(start)))
		}
		binary.LittleEndian.PutUint32(result[18+count*4:], token)
		count++
	}
	if count == 0 || ctx.Err() != nil || !allowed() {
		return nil
	}
	setAnswerCount(result, count)
	binary.BigEndian.PutUint64(result[10:], uint64(time.Since(start)))
	return result
}
