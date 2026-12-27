//go:build darwin && cgo

package main

/*
#include <libproc.h>
#include <unistd.h>

static uint64_t child_rss(int pid) {
	struct proc_taskallinfo info = {0};
	int n = proc_pidinfo(pid, PROC_PIDTASKALLINFO, 0, &info, sizeof(info));
	if (n != sizeof(info) || info.pbsd.pbi_ppid != getpid()) return 0;
	return info.ptinfo.pti_resident_size;
}
*/
import "C"

import "os"

func workerRSS(child *os.Process) int64 {
	return int64(C.child_rss(C.int(child.Pid)))
}
