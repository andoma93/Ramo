package main

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestCoder35CodeOnlyGuidance(t *testing.T) {
	first := openCodeTurn{"system", coderInstruction}
	for _, tc := range []struct {
		prompt string
		match  bool
	}{
		{"Write a Python function to map dates. No imports. Return code only.", true},
		{"Implement a Python function without any imports. Output just the function.", true},
		{"Create a Python function. Only output the function, without imports.", true},
		{"Write Python code. Return only code and use imports as needed.", false},
		{"Write a Python function without imports, then explain the edge cases.", false},
		{"Write two Python functions. Code only, no imports.", false},
		{"Write a Go function. Only output the code. No imports.", false},
		{"Explain a Python function. Code only, no imports.", false},
	} {
		turns := []openCodeTurn{first, {"user", tc.prompt}}
		original := slices.Clone(turns)
		for _, limit := range []int{64, 128, 129, 256, 257, 383, 384, 512} {
			old := coderGenerationFor(coder25Model, turns, limit)
			got := coderGenerationFor(coder35Model, turns, limit)
			if !slices.Equal(turns, original) || !slices.Equal(got[1:], turns[1:]) {
				t.Fatal("instruction changed the input")
			}
			if tc.match && limit >= 128 {
				expected := coder35Python
				if limit >= 129 && limit <= 256 {
					expected = coder35CompactFunction
				} else if limit >= 384 {
					expected = coder35LongFunction
				}
				if got[0].Text != expected || got[0].Text == old[0].Text {
					t.Fatal("missing model-specific guidance", tc.prompt, limit)
				}
			} else if !slices.Equal(got, old) {
				t.Fatal("overrode the requested format", tc.prompt, limit)
			}
		}
		history := []openCodeTurn{first, {"user", "Use comments."}, {"assistant", "OK"}, turns[1]}
		if !slices.Equal(coderGenerationFor(coder35Model, history, 512), coderGenerationFor(coder25Model, history, 512)) {
			t.Fatal("lost preceding constraints")
		}
	}
}

func TestCoder35PreservesOtherCodeFormats(t *testing.T) {
	for _, prompt := range []string{
		"Write Python code with two functions. Code only, no imports.",
		"Implement a Python class. Code only, no imports.",
	} {
		for _, limit := range []int{128, 256, 512} {
			original := []openCodeTurn{{"system", coderInstruction}, {"user", prompt}}
			if coderGenerationFor(coder35Model, original, limit)[0].Text != coder35Python {
				t.Fatal("instruction requested a single function for another format", prompt)
			}
		}
	}
}

func TestCoderProfileBoundaries(t *testing.T) {
	a, b := selectCoderProfile(""), selectCoderProfile("qwen3.5-9b")
	if a != selectCoderProfile("qwen2.5-coder-7b") || a.file != coder25FileName || a.model != coder25Model || a.access != "access" || a.vram(4) != 6144 || a.macMiB != 5632 {
		t.Fatal("default profile changed")
	}
	if b.model != coder35Model || b.file != coder35FileName || b.access == a.access || b.vram(4) != 7424 || b.vram(2) != 6912 || b.macMiB != 5760 || b.metalMiB != 7168 {
		t.Fatal("incorrect Qwen3.5 profile")
	}
	if b.canReuseMac(511) || !b.canReuseMac(512) || a.canReuseMac(1023) || !a.canReuseMac(1024) {
		t.Fatal("incorrect warm worker headroom")
	}
	for _, bad := range []string{"9b", "qwen3.5-9b-extra", "../qwen3.5-9b", coder35Model} {
		if selectCoderProfile(bad) != (coderProfile{}) {
			t.Fatal("unknown selection enabled a model")
		}
	}
	other := b
	if coderModel == b.model {
		other = a
	}
	for _, hint := range []string{other.two, other.four} {
		r := clusterRoute{coder: true, coderSlots: 4}
		r.readAgentCapabilities(packet{Caller: hint})
		if r.coder || r.coderSlots != 0 {
			t.Fatal("advertised another model as compatible")
		}
	}
	hello := coderHello("run")
	if hello.Op == other.two || hello.Revision == other.model || coderReady("run", "id").Revision != coderModel {
		t.Fatal("ambiguous request or acceptance")
	}
}

func TestCoderProfileApprovalFiles(t *testing.T) {
	if !expertSupported {
		t.Skip("requires desktop")
	}
	root := t.TempDir()
	legacy := filepath.Join(root, selectCoderProfile("").access)
	current := filepath.Join(root, selectCoderProfile("qwen3.5-9b").access)
	if err := os.WriteFile(legacy, []byte("client-v1\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if !newCoderNode(nil, legacy, false).permitted("") || newCoderNode(nil, current, false).permitted("") {
		t.Fatal("approval crossed a model boundary")
	}
}
