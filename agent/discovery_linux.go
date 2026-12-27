package main

import "golang.org/x/sys/unix"

func systemRelease() (string, string) {
	var sys unix.Utsname
	if unix.Uname(&sys) != nil {
		return "Linux", ""
	}
	return "Linux", unix.ByteSliceToString(sys.Release[:])
}
