package hardware

import "golang.org/x/sys/unix"

func labels() (string, string) {
	cpu, _ := unix.Sysctl("machdep.cpu.brand_string")
	return cpu, display()
}

func memory() (uint64, uint64) {
	total, _ := unix.SysctlUint64("hw.memsize")
	return total, headroom()
}
