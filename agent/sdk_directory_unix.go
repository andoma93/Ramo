//go:build darwin || linux

package main

import (
	"os"
	"syscall"
)

func privateSDKDirectory(path string, create bool) bool {
	if create {
		if err := os.Mkdir(path, 0700); err != nil && !os.IsExist(err) {
			return false
		}
	}
	info, err := os.Lstat(path)
	if err != nil || !info.IsDir() || info.Mode().Perm() != 0700 {
		return false
	}
	stat, ok := info.Sys().(*syscall.Stat_t)
	return ok && stat.Uid == uint32(os.Geteuid())
}
