//go:build !linux && !darwin

package main

import "os"

// No local Qwen Coder runtime is supported on this platform.
const coderDigestFlags = 0

func coderUnchanged(os.FileInfo, os.FileInfo) bool { return false }
