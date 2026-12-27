//go:build !darwin || !arm64

package main

const expertSupported = false

func validExpertHelper(string) bool { return false }
