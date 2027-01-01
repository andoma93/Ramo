package main

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestCoder35PinnedWeights(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, coder35FileName)
	w := coderWeightsFor(path)
	if w.id != coder35Model || w.size != 5680522464 ||
		w.sha256 != "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8" ||
		len(w.digests) == 0 || w.size%int64(len(w.digests)) != 0 {
		t.Fatal("Incorrect Qwen3.5 identity or manifest")
	}
	old := coderWeightsFor(filepath.Join(dir, coder25FileName))
	if old.id != coder25Model || old.size != coderModelBytes || old.sha256 != coderModelSHA256 ||
		!slices.Equal(old.digests, coderChunkDigests[:]) {
		t.Fatal("Legacy pin changed")
	}
	if err := os.WriteFile(path, []byte("incomplete"), 0600); err != nil {
		t.Fatal(err)
	}
	if verifyCoderModel(t.Context(), path) {
		t.Fatal("Accepted partial Qwen3.5 checkpoint")
	}
}

func TestCoder35GPUPlacement(t *testing.T) {
	for _, tc := range []struct {
		model, system, trace string
		ok                   bool
	}{
		{coder35Model, "darwin", "offloaded 33/33 layers to GPU\n Metal_Mapped model buffer size", true},
		{coder35Model, "linux", "offloaded 33/33 layers to GPU\n Vulkan0 model buffer size", true},
		{coder35Model, "linux", "offloaded 32/33 layers to GPU\n Vulkan0 model buffer size", false},
		{coder35Model, "darwin", "offloaded 29/29 layers to GPU\n MTL0 model buffer size", false},
		{coder25Model, "linux", "offloaded 33/33 layers to GPU\n Vulkan0 model buffer size", false},
		{coder35Model, "linux", "offloaded 33/33 layers to GPU\n Vulkan0 model buffer size\nlavapipe", false},
	} {
		trace := &coderTrace{modelID: tc.model}
		io.WriteString(trace, tc.trace)
		if trace.gpu(tc.system) != tc.ok || !trace.discard || len(trace.data) != 0 {
			t.Fatalf("Unexpected outcome for %s on %s with %q", tc.model, tc.system, tc.trace)
		}
	}
}

func TestCoder35AnswerBudget(t *testing.T) {
	want := []string{"--jinja", "--reasoning", "off", "--chat-template-kwargs", `{"enable_thinking":false}`, "--ctx-checkpoints", "0"}
	if !slices.Equal(coder35Args(), want) {
		t.Fatal("Worker must disable thinking and recurrent checkpoints")
	}
	history := []openCodeTurn{{"system", coderInstruction}, {"user", "Write a Python function."}}
	model := coder35Model
	message := map[string]string{"role": "assistant", "content": "code"}
	e, runtime := syntheticCoder(t, func(req *http.Request) (*http.Response, error) {
		var payload struct {
			Model    string
			Messages []coderMessage
			Limit    int             `json:"max_tokens"`
			Kwargs   map[string]bool `json:"chat_template_kwargs"`
			Cache    *bool           `json:"cache_prompt"`
			Content  string
		}
		if err := json.NewDecoder(req.Body).Decode(&payload); err != nil {
			t.Fatal(err)
		}
		if req.URL.Path == "/tokenize" {
			if payload.Content != "rendered" {
				t.Fatal("Expected the complete template")
			}
			return coderJSONResponse(map[string]any{"tokens": []int{1, 2, 3}})
		}
		if enabled, ok := payload.Kwargs["enable_thinking"]; !ok || enabled || len(payload.Messages) != 2 {
			t.Fatal("Counting and generation must render the same non-thinking template")
		}
		if req.URL.Path == "/apply-template" {
			return coderJSONResponse(map[string]any{"prompt": "rendered"})
		}
		if req.URL.Path != "/v1/chat/completions" || payload.Limit != 512 || payload.Model != coder35Model ||
			payload.Cache == nil || *payload.Cache {
			t.Fatal("Wrong model, output budget or cache configuration")
		}
		return coderJSONResponse(map[string]any{
			"model": model, "usage": map[string]int{"prompt_tokens": 3, "completion_tokens": 408},
			"choices": []any{map[string]any{"message": message, "finish_reason": "stop"}},
		})
	})
	runtime.modelID = coder35Model
	answer, err := e.complete(t.Context(), history, 512)
	if err != nil || answer.Text != "code" || answer.CompletionTokens != 408 || answer.PromptTokens != 3 {
		t.Fatal("Lost the answer or its original token counts")
	}
	for _, key := range []string{"reasoning", "reasoning_content", "content"} {
		message[key] = "<think>test</think>"
		if _, err := e.complete(t.Context(), history, 512); !errors.Is(err, errCoderReply) {
			t.Fatalf("Accepted unexpected reasoning in %s", key)
		}
		delete(message, key)
	}
	message["content"] = "code"
	model = coder25Model
	if _, err := e.complete(t.Context(), history, 512); !errors.Is(err, errCoderReply) {
		t.Fatal("Accepted a different model")
	}
}

func TestCoder35Reserve(t *testing.T) {
	if !coder35HasRoom(3072, 3457, false) || coder35HasRoom(3072, 3456, false) ||
		coder35HasRoom(3072, 16384, true) || coder35HasRoom(3072, 0, false) || coder35HasRoom(0, 16384, false) {
		t.Fatal("invalid 9B memory guard")
	}
}
