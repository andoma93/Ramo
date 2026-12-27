package main

import (
	"os"
	"unsafe"

	"golang.org/x/sys/windows"
)

var processMemoryInfo = windows.NewLazySystemDLL("kernel32.dll").NewProc("K32GetProcessMemoryInfo")

func workerRSS(child *os.Process) int64 {
	if processMemoryInfo.Find() != nil {
		return 0
	}
	var rss int64
	// Use the original process handle even if the child exits concurrently.
	err := child.WithHandle(func(handle uintptr) {
		// PROCESS_MEMORY_COUNTERS reports the current working set in bytes.
		var counters struct {
			size, faults     uint32
			peak, workingSet uintptr
			unused           [6]uintptr
		}
		counters.size = uint32(unsafe.Sizeof(counters))
		ok, _, _ := processMemoryInfo.Call(handle, uintptr(unsafe.Pointer(&counters)), uintptr(counters.size))
		if ok != 0 {
			rss = int64(counters.workingSet)
		}
	})
	if err != nil {
		return 0
	}
	return rss
}
