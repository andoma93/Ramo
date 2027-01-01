package main

import (
	"os"
	"path/filepath"
)

// Read the local opt-in only at worker startup. Never forward the setting
// itself or take llama.cpp arguments from the client or a cluster peer.
func coderSpeculativeArgs(platform, arch, model string) []string {
	if platform != "darwin" || arch != "arm64" || filepath.Base(model) != coder25FileName ||
		os.Getenv("RAMO_CODER_SPECULATIVE") != "ngram" {
		return nil
	}
	// In b13837, ngram-simple searches the current sequence's own tokens.
	// Match four tokens and let the target verify at most four proposals.
	// Keep slots separate and retain the engine's disabled prompt caches.
	return []string{
		"--spec-type", "ngram-simple",
		"--spec-ngram-simple-size-n", "4",
		"--spec-ngram-simple-size-m", "4",
		"--spec-ngram-simple-min-hits", "1",
		"--no-kv-unified",
	}
}
