package main

import (
	"encoding/binary"
	"golang.org/x/sys/windows"
)

func bindLink(fd uintptr, index int, v6 bool) error {
	const unicastIF = 31
	if v6 {
		return windows.SetsockoptInt(windows.Handle(fd), windows.IPPROTO_IPV6, unicastIF, index)
	}
	var b [4]byte
	binary.BigEndian.PutUint32(b[:], uint32(index))
	return windows.SetsockoptInt(windows.Handle(fd), windows.IPPROTO_IP, unicastIF, int(binary.NativeEndian.Uint32(b[:])))
}
