package main

import "encoding/binary"

func answerBudget(model string) int {
	if model == q4DeepSeek {
		return longAnswer
	}
	return maxAnswer
}

// The extended row is private to the requester. The existing remote
// submit/collect format still has a one-byte count and a 64-token cap.
// Long replies are assembled locally from authenticated step responses.
func newAnswer(limit int) []byte {
	if limit > maxAnswer {
		return make([]byte, longReplySize)
	}
	return make([]byte, agentReplySize)
}
func setAnswerCount(data []byte, n int) {
	if len(data) == longReplySize {
		binary.BigEndian.PutUint16(data, uint16(n))
	} else {
		data[0], data[1] = 1, byte(n)
	}
}
func answerCount(data []byte) int {
	switch len(data) {
	case agentReplySize:
		if data[0] == 1 && data[1] <= maxAnswer {
			return int(data[1])
		}
	case longReplySize:
		return int(binary.BigEndian.Uint16(data))
	}
	return 0
}

func localAgentMode(model string) byte {
	if model == q4DeepSeek {
		return localQ4
	}
	return 0
}
