//go:build (darwin && !cgo) || (!darwin && !linux && !windows)

package main

import "os"

func workerRSS(*os.Process) int64 { return 0 }
