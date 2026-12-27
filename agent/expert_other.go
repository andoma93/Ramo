//go:build !darwin || !arm64

package main

const expertSupported = false

func expertInterpreter(string) (string, bool) { return "", false }
