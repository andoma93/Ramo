package main

import (
	"fmt"

	"golang.org/x/sys/windows"
)

func systemRelease() (string, string) {
	v := windows.RtlGetVersion()
	// Windows 10 and 11 both report NT 10.0. Use the build locally to
	// distinguish desktop releases without putting it on the network.
	const workstation = 1
	if v.ProductType == workstation && v.MajorVersion == 10 && v.MinorVersion == 0 {
		if v.BuildNumber >= 22000 {
			return "Windows", "11"
		}
		return "Windows", "10"
	}
	return "Windows", fmt.Sprintf("%d.%d", v.MajorVersion, v.MinorVersion)
}
