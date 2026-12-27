package main

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"golang.org/x/sys/unix"
)

// The MLX helper targets macOS 15. Older systems can still share storage.
var expertSupported = func() bool {
	version, err := unix.Sysctl("kern.osproductversion")
	major, _, _ := strings.Cut(version, ".")
	n, parseErr := strconv.Atoi(major)
	return err == nil && parseErr == nil && n >= 15
}()

func validExpertHelper(path string) bool {
	if !expertSupported || !filepath.IsAbs(path) || filepath.Base(path) != "ramo-expert" || filepath.Clean(path) != path {
		return false
	}
	info, err := os.Lstat(path)
	if err != nil || !info.Mode().IsRegular() {
		return false
	}
	resolved, err := filepath.EvalSymlinks(path)
	var volume unix.Statfs_t
	return err == nil && resolved == path && unix.Statfs(path, &volume) == nil &&
		volume.Flags&unix.MNT_LOCAL != 0 && unix.Access(path, unix.X_OK) == nil
}
