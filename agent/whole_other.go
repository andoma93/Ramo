//go:build !darwin || !arm64 || !cgo

package main

import "os"

// This benchmark needs both the Apple silicon helper and live process gauges.
func wholeFootprint(*os.Process) uint64 { return 0 }
func wholeNormalPressure() bool         { return false }
