package main

import (
	"encoding/json"
	"errors"
	"strings"
	"unicode/utf8"
)

type openCodeRequest struct {
	Model         string `json:"model"`
	Stream        bool   `json:"stream"`
	StreamOptions struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`
	Messages []struct {
		Role     string            `json:"role"`
		Content  json.RawMessage   `json:"content"`
		Calls    []json.RawMessage `json:"tool_calls"`
		Function any               `json:"function_call"`
	} `json:"messages"`
	MaxTokens      *int              `json:"max_tokens"`
	MaxCompletion  *int              `json:"max_completion_tokens"`
	N              *int              `json:"n"`
	Tools          []json.RawMessage `json:"tools"`
	Functions      []json.RawMessage `json:"functions"`
	ToolChoice     any               `json:"tool_choice"`
	FunctionChoice any               `json:"function_call"`
	Format         struct {
		Type string `json:"type"`
	} `json:"response_format"`
	Temperature float64  `json:"temperature"`
	TopP        *float64 `json:"top_p"`
	Stop        any      `json:"stop"`
	title       bool
}

type openCodeTurn struct {
	Role string `json:"r"`
	Text string `json:"t"`
}

func (r openCodeRequest) limit() int {
	maximum := maxAnswer
	if r.Model == workerPrefix+q4DeepSeek || r.Model == coderModel {
		maximum = longAnswer
	}
	if r.MaxTokens != nil {
		return min(maximum, *r.MaxTokens)
	}
	if r.MaxCompletion != nil {
		return min(maximum, *r.MaxCompletion)
	}
	if r.Model == coderModel {
		return coderMaxReply
	}
	return maxAnswer
}

func openCodeText(raw json.RawMessage) string {
	var text string
	if json.Unmarshal(raw, &text) == nil {
		return text
	}
	var parts []struct{ Type, Text string }
	if json.Unmarshal(raw, &parts) != nil {
		return ""
	}
	var out strings.Builder
	for i, p := range parts {
		if p.Type != "text" {
			return ""
		}
		if i > 0 {
			out.WriteByte('\n')
		}
		out.WriteString(p.Text)
	}
	return out.String()
}

// Carry the full bounded transcript to the verified tokenizer. Never trim
// earlier turns, flatten roles into user text or silently discard tool calls.
func parseOpenCode(body []byte) (openCodeRequest, string, error) {
	var r openCodeRequest
	if !utf8.Valid(body) || json.Unmarshal(body, &r) != nil || r.Model == "" || len(r.Messages) == 0 || len(r.Messages) > 64 {
		return r, "", errors.New("Provide a model and 1 to 64 text messages.")
	}
	if r.N != nil && *r.N != 1 || r.limit() < 1 || r.MaxTokens != nil && r.MaxCompletion != nil ||
		len(r.Tools) != 0 || len(r.Functions) != 0 || r.FunctionChoice != nil || r.ToolChoice != nil && r.ToolChoice != "none" && r.ToolChoice != "auto" ||
		r.Format.Type != "" && r.Format.Type != "text" || r.Temperature != 0 || r.TopP != nil && *r.TopP != 1 || r.Stop != nil {
		return r, "", errors.New("Use the Ramo text agent for one greedy answer without tools or custom stop sequences.")
	}
	turns := make([]openCodeTurn, 0, len(r.Messages))
	user := false
	for _, m := range r.Messages {
		role := m.Role
		if role == "developer" {
			role = "system"
		}
		text := openCodeText(m.Content)
		if strings.TrimSpace(text) == "" || len(m.Calls) != 0 || m.Function != nil ||
			role != "user" && role != "system" && role != "assistant" || role == "assistant" && !user {
			return r, "", errors.New("Only text from the system, user and assistant is supported.")
		}
		user = user || role == "user"
		turns = append(turns, openCodeTurn{role, text})
	}
	if turns[len(turns)-1].Role != "user" {
		return r, "", errors.New("End the conversation with a user question.")
	}
	// OpenCode 1.18.35 may schedule a second generation to name the
	// conversation. Recognize this specific internal request, not user text.
	r.title = len(turns) == 3 && turns[0].Role == "system" &&
		strings.HasPrefix(turns[0].Text, "You are a title generator. You output ONLY a thread title. Nothing else.\n\n<task>\n") &&
		turns[1] == (openCodeTurn{"user", "Generate a title for this conversation:\n"})
	raw, err := json.Marshal(turns)
	if err != nil || len(raw) > 8192 {
		if r.Model == coderModel {
			return r, "", errors.New("Shorten the conversation to fit 8192 bytes and 1536 input tokens.")
		}
		return r, "", errors.New("Start a shorter conversation. The entire input must fit in 448 tokens.")
	}
	r.Messages = nil
	return r, string(raw), nil
}

func (t *largeTokenizer) encodeGeneration(prompt string, job *openCodeJob) ([]uint32, error) {
	if job == nil {
		return t.encode(prompt)
	}
	var turns []openCodeTurn
	if len(prompt) > 8192 || json.Unmarshal([]byte(prompt), &turns) != nil || len(turns) == 0 {
		return nil, errors.New("invalid conversation")
	}
	var ids, scratch []uint32
	emit := func(part string) {
		scratch = scratch[:0]
		for i := 0; i < len(part); i++ {
			scratch = append(scratch, t.singles[part[i]])
		}
		ids = append(ids, t.bpe(scratch)...)
	}
	var pending strings.Builder
	if t.code == 4 {
		ids = append(ids, 100000)
	}
	for _, turn := range turns {
		for _, marker := range t.special {
			if strings.Contains(turn.Text, marker) {
				return nil, errors.New("reserved marker in conversation")
			}
		}
		if t.code == 4 {
			switch turn.Role {
			case "system":
				pending.WriteString(turn.Text + "\n\n")
			case "user":
				pending.WriteString("User: " + turn.Text + "\n\n")
			case "assistant":
				pending.WriteString("Assistant: " + turn.Text)
				splitDeepSeek(pending.String(), t.splits, emit)
				pending.Reset()
				ids = append(ids, 100001)
			}
			continue
		}
		normalized := openCodeNFC(turn.Text)
		if normalized == "" {
			return nil, errors.New("invalid Qwen text")
		}
		ids = append(ids, 151644)
		text := turn.Role + "\n" + normalized
		for len(text) > 0 {
			end, marker := len(text), ""
			for token := range t.added {
				if i := strings.Index(text, token); i >= 0 && i < end {
					end, marker = i, token
				}
			}
			splitQwen(text[:end], emit)
			if marker != "" {
				ids = append(ids, t.added[marker])
			}
			text = text[end+len(marker):]
		}
		ids = append(ids, 151645)
		splitQwen("\n", emit)
	}
	if t.code == 4 {
		pending.WriteString("Assistant:")
		splitDeepSeek(pending.String(), t.splits, emit)
	} else {
		ids = append(ids, 151644)
		splitQwen("assistant\n", emit)
	}
	job.promptTokens = len(ids)
	return ids, nil
}
