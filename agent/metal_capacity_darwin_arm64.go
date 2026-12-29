//go:build darwin && arm64 && cgo

package main

/*
#cgo LDFLAGS: -framework Metal -framework Foundation
#include <stdint.h>
uint64_t ramo_metal_working_set(void);
*/
import "C"

import "sync"

// The recommended working set is a ceiling for planning, not free memory.
// Query it only on a Mac with a configured model helper.
var metalWorkingSetMiB = sync.OnceValue(func() int {
	return int(C.ramo_metal_working_set() / MiB)
})
