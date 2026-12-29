//go:build !darwin || !cgo

package main

// These builds do not ship the Mac model helper. Only test fixtures
// with already normalized inputs reach this code path.
func openCodeNFC(text string) string { return text }
