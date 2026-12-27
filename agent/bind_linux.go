package main

import (
	"encoding/binary"
	"golang.org/x/sys/unix"
)

func bindLink(fd uintptr, index int, v6 bool) error {
	if v6 {
		return unix.SetsockoptInt(int(fd), unix.IPPROTO_IPV6, unix.IPV6_UNICAST_IF, index)
	}
	var b [4]byte
	binary.BigEndian.PutUint32(b[:], uint32(index))
	return unix.SetsockoptInt(int(fd), unix.IPPROTO_IP, unix.IP_UNICAST_IF, int(binary.NativeEndian.Uint32(b[:])))
}
