//go:build !darwin || !arm64 || !cgo

package main

func metalWorkingSetMiB() int { return 0 }
