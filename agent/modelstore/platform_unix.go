//go:build darwin || linux

package modelstore

import (
	"os"
	"syscall"

	"golang.org/x/sys/unix"
)

func makePrivate(path string) error { return os.Mkdir(path, 0700) }

func ordinaryFile(info os.FileInfo) bool {
	stat, ok := info.Sys().(*syscall.Stat_t)
	return ok && stat.Nlink == 1
}

func private(info os.FileInfo) bool {
	stat, ok := info.Sys().(*syscall.Stat_t)
	return ok && stat.Uid == uint32(os.Geteuid()) &&
		(info.IsDir() && info.Mode().Perm() == 0700 ||
			info.Mode().IsRegular() && stat.Nlink == 1 && info.Mode().Perm() == 0600)
}

func stamp(f *os.File) (metadata, error) {
	var st unix.Stat_t
	if err := unix.Fstat(int(f.Fd()), &st); err != nil {
		return metadata{}, err
	}
	if st.Nlink != 1 {
		return metadata{}, errUnsafe
	}
	return metadata{uint64(st.Dev), st.Ino, st.Size, st.Mtim.Nano(), st.Ctim.Nano()}, nil
}

func available(path string) (int64, error) {
	var st unix.Statfs_t
	if err := unix.Statfs(path, &st); err != nil {
		return 0, err
	}
	return int64(st.Bavail) * int64(st.Bsize), nil
}

func lock(root *os.Root) (*os.File, error) {
	f, err := root.Open(".")
	if err != nil {
		return nil, err
	}
	if err := unix.Flock(int(f.Fd()), unix.LOCK_EX|unix.LOCK_NB); err != nil {
		f.Close()
		return nil, err
	}
	return f, nil
}
