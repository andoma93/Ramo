package main

import (
	"os"
	"path/filepath"
	"strings"

	"golang.org/x/sys/unix"
)

const expertSupported = true

// The owner supplies a virtual environment through the desktop, never a
// Python command from the peer. Keep the final symlink so Python discovers
// pyvenv.cfg. Check the target volume as well as the chosen directory.
func expertInterpreter(folder string) (string, bool) {
	if !filepath.IsAbs(folder) || strings.HasPrefix(folder, "//") {
		return "", false
	}
	cfg := filepath.Join(folder, "pyvenv.cfg")
	python := filepath.Join(folder, "bin", "python")
	for _, path := range []string{folder, cfg, python} {
		var volume unix.Statfs_t
		info, err := os.Stat(path)
		if err != nil || unix.Statfs(path, &volume) != nil || volume.Flags&unix.MNT_LOCAL == 0 ||
			(path == folder && !info.IsDir()) || (path != folder && !info.Mode().IsRegular()) {
			return "", false
		}
	}
	return python, unix.Access(python, unix.X_OK) == nil
}
