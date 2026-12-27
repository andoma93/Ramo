package main

import (
	"os"
	"strconv"
	"testing"
)

func TestWorkerRSSProcStatus(t *testing.T) {
	parent := "PPid:\t" + strconv.Itoa(os.Getpid()) + "\n"
	current := "VmRSS:\t   1376 kB\n"
	if got := childResidentBytes(parent + "VmHWM:\t 6000 kB\n" + current); got != 1376*1024 {
		t.Fatal("wrong resident byte count")
	}
	for _, status := range []string{
		current, "PPid: 0\n" + current, parent, parent + "VmRSS: invalid kB",
		parent + "VmRSS: 512 B", parent + "VmRSS: -1 kB", parent + "VmRSS: 9223372036854775807 kB",
	} {
		if childResidentBytes(status) != 0 {
			t.Fatal("invalid or unrelated process record affected the measurement")
		}
	}
}
