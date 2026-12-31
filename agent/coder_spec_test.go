package main

import (
	"path/filepath"
	"slices"
	"testing"
)

func TestCoderSpeculativeOptIn(t *testing.T) {
	model := filepath.Join(t.TempDir(), "qwen2.5-coder-7b-instruct-q4_k_m.gguf")
	const setting = "RAMO_CODER_SPECULATIVE"
	for _, mode := range []string{"", "1", "NGRAM", "ngram ", "ngram-cache", "ngram --spec-type draft-simple"} {
		t.Setenv(setting, mode)
		if len(coderSpeculativeArgs("darwin", "arm64", model)) != 0 {
			t.Fatalf("Unexpected opt-in for %q", mode)
		}
	}
	t.Setenv(setting, "ngram")
	for _, args := range [][]string{
		coderSpeculativeArgs("linux", "amd64", model),
		coderSpeculativeArgs("linux", "arm64", model),
		coderSpeculativeArgs("darwin", "amd64", model),
		coderSpeculativeArgs("darwin", "arm64", model+".other"),
	} {
		if len(args) != 0 {
			t.Fatal("Speculation enabled on a different platform or checkpoint")
		}
	}
	want := []string{
		"--spec-type", "ngram-simple",
		"--spec-ngram-simple-size-n", "4",
		"--spec-ngram-simple-size-m", "4",
		"--spec-ngram-simple-min-hits", "1",
		"--no-kv-unified",
	}
	if got := coderSpeculativeArgs("darwin", "arm64", model); !slices.Equal(got, want) {
		t.Fatalf("Unexpected speculation options %q", got)
	}
}
