package hardware

import (
	"unsafe"

	"golang.org/x/sys/windows"
	"golang.org/x/sys/windows/registry"
)

var (
	memoryStatusEx     = windows.NewLazySystemDLL("kernel32.dll").NewProc("GlobalMemoryStatusEx")
	enumDisplayDevices = windows.NewLazySystemDLL("user32.dll").NewProc("EnumDisplayDevicesW")
)

func memory() (uint64, uint64) {
	// MEMORYSTATUSEX. The commit limit can be tighter than physical RAM.
	var status struct {
		length, load                       uint32
		total, available, limit, remaining uint64
		unused                             [3]uint64
	}
	status.length = uint32(unsafe.Sizeof(status))
	if memoryStatusEx.Find() != nil {
		return 0, 0
	}
	if ok, _, _ := memoryStatusEx.Call(uintptr(unsafe.Pointer(&status))); ok == 0 {
		return 0, 0
	}
	return status.total, min(status.available, status.remaining)
}

func labels() (string, string) {
	return processor(), display()
}

func processor() string {
	k, err := registry.OpenKey(registry.LOCAL_MACHINE, `HARDWARE\DESCRIPTION\System\CentralProcessor\0`, registry.QUERY_VALUE)
	if err != nil {
		return ""
	}
	defer k.Close()
	var buf [128]uint16
	bytes := unsafe.Slice((*byte)(unsafe.Pointer(&buf[0])), int(unsafe.Sizeof(buf)))
	if _, kind, err := k.GetValue("ProcessorNameString", bytes); err != nil || kind != registry.SZ {
		return ""
	}
	return windows.UTF16ToString(buf[:])
}

func display() string {
	if enumDisplayDevices.Find() != nil {
		return ""
	}
	const (
		active  = 1
		primary = 4
		mirror  = 8
		remote  = 0x04000000
	)
	for index := uintptr(0); index < 16; index++ {
		// DISPLAY_DEVICEW. Ignore paths, device IDs and registry keys.
		var device struct {
			size        uint32
			unusedName  [32]uint16
			description [128]uint16
			flags       uint32
			unused      [256]uint16
		}
		device.size = uint32(unsafe.Sizeof(device))
		ok, _, _ := enumDisplayDevices.Call(0, index, uintptr(unsafe.Pointer(&device)), 0)
		if ok == 0 {
			return ""
		}
		if device.flags&(active|primary|mirror|remote) == active|primary {
			return windows.UTF16ToString(device.description[:])
		}
	}
	return ""
}
