package main

import (
	"net"

	"golang.org/x/sys/windows"
)

func lanAdapter(n net.Interface) bool {
	// Check the driver-reported hardware bit, not the user-editable alias.
	const hardwareInterface = 1
	row := windows.MibIfRow2{InterfaceIndex: uint32(n.Index)}
	return windows.GetIfEntry2Ex(windows.MibIfEntryNormalWithoutStatistics, &row) == nil &&
		row.InterfaceAndOperStatusFlags&hardwareInterface != 0 && row.TunnelType == 0 &&
		(row.Type == windows.IF_TYPE_ETHERNET_CSMACD || row.Type == windows.IF_TYPE_IEEE80211)
}
