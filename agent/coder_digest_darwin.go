package main

import (
	"os"
	"syscall"
)

const coderDigestFlags = syscall.O_NOFOLLOW | syscall.O_NONBLOCK

// The inode change stamp also catches a write followed by restoring mtime.
func coderUnchanged(before, after os.FileInfo) bool {
	a, b := before.Sys().(*syscall.Stat_t), after.Sys().(*syscall.Stat_t)
	return a.Nlink == 1 && b.Nlink == 1 && a.Ctimespec == b.Ctimespec
}
