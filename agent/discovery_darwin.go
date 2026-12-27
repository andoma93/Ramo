package main

import "golang.org/x/sys/unix"

func systemRelease() (string, string) {
	version, _ := unix.Sysctl("kern.osproductversion")
	return "macOS", version
}
