package main

import (
	"math"
	"os"
	"strconv"
	"strings"
)

func workerRSS(child *os.Process) int64 {
	status, err := os.ReadFile("/proc/" + strconv.Itoa(child.Pid) + "/status")
	if err != nil {
		return 0
	}
	return childResidentBytes(string(status))
}

// Read parent and current resident pages from the same procfs record.
func childResidentBytes(status string) int64 {
	var parent int
	var kib int64
	for line := range strings.SplitSeq(status, "\n") {
		if value, ok := strings.CutPrefix(line, "PPid:"); ok {
			parent, _ = strconv.Atoi(strings.TrimSpace(value))
		} else if value, ok := strings.CutPrefix(line, "VmRSS:"); ok {
			if fields := strings.Fields(value); len(fields) == 2 && fields[1] == "kB" {
				kib, _ = strconv.ParseInt(fields[0], 10, 64)
			}
		}
	}
	if parent != os.Getpid() || kib <= 0 || kib > math.MaxInt64/1024 {
		return 0
	}
	return kib * 1024
}
