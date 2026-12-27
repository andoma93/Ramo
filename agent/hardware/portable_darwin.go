//go:build darwin && !cgo

package hardware

import (
	"os"

	"golang.org/x/sys/unix"
)

// Without Mach bindings count only free pages. Do not infer the GPU from
// the processor name.
func headroom() uint64 {
	free, _ := unix.SysctlUint32("vm.page_free_count")
	return uint64(free) * uint64(os.Getpagesize())
}

func display() string { return "" }
