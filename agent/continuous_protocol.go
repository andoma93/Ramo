package main

import "encoding/binary"

// A provider with two KV slots can keep its single GPU grant while the
// requester replaces a completed sequence. Each step carries one token
// per active slot. The requester retains stop decisions and all texts.
const (
	continuousCapability      = "vulkan-batch-v1"
	q4Capability              = "vulkan-batch-q4-v1"
	longQ4Capability          = "vulkan-batch-q4-v2"
	q4DeepSeek                = "deepseek-v2-lite-chat-q4"
	longAnswer                = 512
	longContext               = 1024
	longReplySize             = 18 + 4*longAnswer
	batchQ4Long          byte = 4
	localQ4              byte = 5 // Local process only. Never accepted on a peer grant.
	mixedDeepSeek             = "deepseek-v2-lite-chat-mixed-q4"
	batchInit            byte = 9
	batchStep            byte = 10
	batchFinish          byte = 11
	batchBF16            byte = 1
	batchQ4              byte = 2
	stepBytes                 = 12
	stepReply                 = 25
	continueSlot              = ^uint16(0)
	idleToken                 = ^uint32(0)
	maxBatchStarts            = 16
)

type batchBudget struct {
	mode, starts byte
	left         [2]uint16
}

func (bank expertBank) planContinuous(m largeModel, body []byte) (expertBank, int, error) {
	phase, mode := body[22], body[23]
	if m.code != vulkanModelCode || binary.BigEndian.Uint16(body[24:]) != 0 {
		return bank, 0, errProtocol
	}
	if phase == batchInit {
		if bank != (expertBank{}) || len(body) != largeHeader || mode != batchBF16 && mode != batchQ4 && mode != batchQ4Long {
			return bank, 0, errProtocol
		}
		return expertBank{largeCode: m.code, size: largeBudgetMiB * MiB, continuous: batchBudget{mode: mode}}, 1, nil
	}
	if bank.largeCode != m.code || bank.continuous.mode == 0 || mode != 0 {
		return bank, 0, errProtocol
	}
	if phase == batchFinish && len(body) == largeHeader && bank.continuous.starts > 0 {
		// A parked helper cannot be used again on this lease.
		bank.continuous.mode = 0
		bank.largeCode = 0
		return bank, 1, nil
	}
	if phase != batchStep || len(body) != largeHeader+stepBytes {
		return bank, 0, errProtocol
	}
	next := bank
	active := false
	for i := range next.continuous.left {
		data := body[largeHeader+6*i:]
		skip, token := binary.LittleEndian.Uint16(data), binary.LittleEndian.Uint32(data[2:])
		if token == idleToken && skip == continueSlot {
			continue
		}
		if token >= m.vocabulary {
			return bank, 0, errProtocol
		}
		left := &next.continuous.left[i]
		if skip != continueSlot {
			if skip >= maxPrompt || next.continuous.starts >= maxBatchStarts {
				return bank, 0, errProtocol
			}
			next.continuous.starts++
			*left = skip + maxAnswer
			if bank.continuous.mode == batchQ4Long {
				*left = skip + longAnswer
			}
		}
		if *left == 0 {
			return bank, 0, errProtocol
		}
		*left--
		active = true
	}
	if !active {
		return bank, 0, errProtocol
	}
	return next, stepReply, nil
}

func batchFrame() []byte {
	data := make([]byte, stepBytes)
	for i := range data {
		data[i] = 0xff
	}
	return data
}
