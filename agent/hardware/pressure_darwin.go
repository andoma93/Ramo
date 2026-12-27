package hardware

import "golang.org/x/sys/unix"

// Pressure is a second signal independent of reclaimable file pages.
func Pressure() bool {
	level, err := unix.SysctlUint32("kern.memorystatus_vm_pressure_level")
	return err == nil && level >= 2
}
