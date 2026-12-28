//go:build darwin && arm64 && cgo

package main

/*
#include <sys/resource.h>
#include <libproc.h>

// Called only for a supervised child before Wait reaps it. Unlike RSS,
// physical footprint does not charge every clean mapped checkpoint page.
static uint64_t whole_footprint(int pid) {
	struct rusage_info_v2 info = {0};
	if (proc_pid_rusage(pid, RUSAGE_INFO_V2, (rusage_info_t *)&info) != 0) return 0;
	return info.ri_phys_footprint;
}
*/
import "C"

import (
	"os"

	"golang.org/x/sys/unix"
)

func wholeFootprint(p *os.Process) uint64 {
	return uint64(C.whole_footprint(C.int(p.Pid)))
}

func wholeNormalPressure() bool {
	level, err := unix.SysctlUint32("kern.memorystatus_vm_pressure_level")
	return err == nil && level == 1
}
