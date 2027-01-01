package main

import (
	"path/filepath"
	"regexp"
	"time"

	"github.com/andoma93/Ramo/agent/hardware"
)

const (
	coder35ModelSHA256 = "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"
	coder35ModelBytes  = 5680522464
)

// Sixteen equal byte ranges in the pinned file. Regenerate with
// TestCoderInstalledDigest after validating the upstream whole-file pin.
var coder35ChunkDigests = [...]string{
	"7a58c7c99d7c6a23ecb151447a96142be046239fd9a56060e62bf65f21e6513f",
	"42b60f29666463e086179b6e28eeb358db5e355a362c21948a2504ce215ae9b8",
	"5fa207b423cc89555ebf49435e6263752f7b02f3fcefce7b86c1a76d4c02afb2",
	"dc96668aa952b03060be79c13209291872d6e1dd49cba4d758251fd4af233bb0",
	"dbec50d43f1db03c7a6bfa535392e92b294e0fffd912bea61a20403525a78acf",
	"6bbb6f7bd6376754acca07f346678745a17d27619b809ad97bad0d9be68e7821",
	"0df2cfd0bc56cd4086f108d9c8e74f986080aea211039186134e288109bacb8f",
	"6a7ddb4ba4ea4e531ba0c2f2bc6b8b8216fe09bf751f90db2f500cec935ddc4c",
	"82a2de3b5e5f7ef1e9bc273f26c9b4a6a90621e4ad2a05821c09886104baf198",
	"b70a08fefb80030a8de5a0d7326d306613b1a09855961b189bebd2218352349b",
	"539281e9a89162e73de3551b1cf2c8527de2ae5de0b1ac307efcdb7350931d37",
	"64f886c7454387cabc4234c18cb572dbfaf2bf447c2ba6b52837084676cfc55e",
	"34b71442280ff71ebce9a15a2991376fa31b4cd3a53857ac82775aa5b6207fc1",
	"edc74af5fc7c1e735011e633ecf4799e200598f3d57fc25ae7b5aea77f51ece4",
	"37a0146034f5901a101e9825abf3d587eccdceab81d887c8542ce6eba38a96da",
	"8d02cbf6f7de246b388a8074cd02e7e8bccd3f9d2f31456a238966ff762247df",
}

var coder35Layers = regexp.MustCompile(`offloaded 33/33 layers to GPU\b`)

// Choose the alias and the integrity checks together. A renamed checkpoint
// cannot be served as another model because its size and hashes must match.
type coderWeights struct {
	id, sha256 string
	size       int64
	digests    []string
}

func coderWeightsFor(path string) coderWeights {
	if filepath.Base(path) == coder35FileName {
		return coderWeights{coder35Model, coder35ModelSHA256, coder35ModelBytes, coder35ChunkDigests[:]}
	}
	return coderWeights{coder25Model, coderModelSHA256, coderModelBytes, coderChunkDigests[:]}
}

// Use the pinned GGUF's own chat template. Keep the entire output budget
// for the requested answer. With no prompt reuse or context shifting, the
// hybrid model does not need saved recurrent state checkpoints.
func coder35Args() []string {
	return []string{
		"--jinja", "--reasoning", "off", "--chat-template-kwargs", `{"enable_thinking":false}`,
		"--ctx-checkpoints", "0",
	}
}

// Metal can map the verified model file. On the 9B profile we admit a cold
// start against 5,760 MiB after reserve and risk limits, while separately
// requiring a 7 GiB Metal working set. Watch actual memory through load,
// inference and idle time. Never reuse a process stopped by this monitor.
func coder35HasRoom(reserve, available int, pressure bool) bool {
	return reserve > 0 && available > reserve+384 && !pressure
}

func (r *coderRuntime) monitorCoder35(reserve int) {
	tick := time.NewTicker(200 * time.Millisecond)
	defer tick.Stop()
	for {
		select {
		case <-r.ctx.Done():
			return
		case <-tick.C:
			if !coder35HasRoom(reserve, hardware.AvailableMiB(), hardware.Pressure()) {
				r.stop()
				return
			}
		}
	}
}

func (r *coderRuntime) watchCoder35() bool {
	p := hardware.Detect()
	b := budgetFor(p.TotalMiB, p.AvailableMiB, hardware.Pressure())
	if b.MaximumMiB < selectCoderProfile("qwen3.5-9b").macMiB {
		return false
	}
	go r.monitorCoder35(b.ReserveMiB)
	return true
}
