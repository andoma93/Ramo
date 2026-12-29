//go:build !windows

package main

import (
	"net"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

func lanAdapter(n net.Interface) bool {
	switch runtime.GOOS {
	case "darwin":
		// Native Wi-Fi, Ethernet and USB Ethernet use enN. The Thunderbolt
		// bridge uses bridge0. Do not select VM bridges (e.g. bridge100).
		if n.Name == "bridge0" {
			return true
		}
		tail, found := strings.CutPrefix(n.Name, "en")
		return found && tail != "" && strings.Trim(tail, "0123456789") == ""
	case "linux":
		// Physical network adapters have a device link in sysfs. Software
		// bridges, container pairs, TAP and WireGuard do not.
		if n.Name == "" || n.Name == "." || n.Name == ".." || filepath.Base(n.Name) != n.Name {
			return false
		}
		device, err := os.Stat(filepath.Join("/sys/class/net", n.Name, "device"))
		return err == nil && device.IsDir()
	}
	return false
}
