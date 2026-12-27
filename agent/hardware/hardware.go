// Package hardware reads local CPU, display and memory hints. Device labels
// are for the owner's screen only. A display label implies no GPU capability.
package hardware

import (
	"runtime"
	"strings"
	"unicode"
)

type Profile struct {
	OS           string `json:"os"`
	Arch         string `json:"arch"`
	CPU          string `json:"cpu"`
	Threads      int    `json:"threads"`
	TotalMiB     int    `json:"totalMiB"`
	AvailableMiB int    `json:"availableMiB"`
	GPU          string `json:"gpu"`
}

// Detect takes a startup snapshot. Threads counts logical CPUs visible to
// this process. TotalMiB counts OS-visible physical RAM, never GPU memory.
func Detect() Profile {
	total, available := memory()
	cpu, gpu := labels()
	return Profile{
		OS: runtime.GOOS, Arch: runtime.GOARCH, Threads: runtime.NumCPU(),
		CPU: label(cpu), GPU: label(gpu),
		TotalMiB: mib(total), AvailableMiB: mib(min(total, available)),
	}
}

// AvailableMiB takes a fresh conservative estimate. Zero means no measured
// headroom or an unavailable reading. This never reserves memory.
func AvailableMiB() int {
	total, available := memory()
	return mib(min(total, available))
}

func mib(bytes uint64) int {
	return int(min(bytes>>20, uint64(^uint(0)>>1)))
}

func label(raw string) string {
	s := strings.Join(strings.Fields(raw), " ")
	if len(s) > 96 || strings.IndexFunc(s, func(r rune) bool {
		return r == unicode.ReplacementChar || !unicode.IsPrint(r)
	}) >= 0 {
		return ""
	}
	return s
}
