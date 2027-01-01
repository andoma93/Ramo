package main

import "os"

const (
	coder25Model    = "worker-qwen2.5-coder-7b-instruct-q4-k-m"
	coder25FileName = "qwen2.5-coder-7b-instruct-q4_k_m.gguf"
	coder35Model    = "worker-qwen3.5-9b-q4-k-m"
	coder35FileName = "qwen3.5-9b-q4_k_m.gguf"
)

// One model per worker. The process selects the profile locally at startup.
// Downloading a file, selecting a cluster or seeing a new peer cannot change it.
type coderProfile struct {
	model, file, access string
	two, four           string
	macMiB, metalMiB    int
	vramBaseMiB         int64
}

func selectCoderProfile(value string) coderProfile {
	switch value {
	case "", "qwen2.5-coder-7b":
		return coderProfile{coder25Model, coder25FileName, "access", "qwen-coder-v1", "qwen-coder-4-v1", 5632, 5632, 5120}
	case "qwen3.5-9b":
		return coderProfile{coder35Model, coder35FileName, "access-qwen35", "qwen35-9b-v1", "qwen35-9b-4-v1", 5760, 7168, 6400}
	default:
		// Avoid accidentally authorizing another model for a mistyped profile.
		return coderProfile{}
	}
}

func (p coderProfile) vram(slots int) int64 {
	return p.vramBaseMiB + int64(slots)*256
}

// A loaded 9B worker already owns all four context slots. Its continuous
// memory monitor stays active during reuse and stops it at a lower threshold.
// A second cold start must pass the full policy again under the engine lock.
func (p coderProfile) canReuseMac(available int) bool {
	if p.model == coder35Model {
		return available >= 512
	}
	return available >= 1024
}

var (
	activeCoder         = selectCoderProfile(os.Getenv("RAMO_CODER_MODEL"))
	coderModel          = activeCoder.model
	coderFileName       = activeCoder.file
	coderCapability     = activeCoder.two
	coderFourCapability = activeCoder.four
)
