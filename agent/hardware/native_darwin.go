//go:build darwin && cgo

package hardware

/*
#cgo LDFLAGS: -framework CoreFoundation -framework IOKit
#include <mach/mach.h>
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>

// Match the macOS desktop's estimate. Exclude compressed and wired pages.
static uint64_t available_bytes(void) {
	mach_port_t host = mach_host_self();
	vm_statistics64_data_t stats = {0};
	mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
	kern_return_t status = host_statistics64(host, HOST_VM_INFO64,
		(host_info64_t)&stats, &count);
	mach_port_deallocate(mach_task_self(), host);
	if (status != KERN_SUCCESS || count < HOST_VM_INFO64_COUNT) return 0;
	uint64_t reclaim = stats.inactive_count < stats.external_page_count
		? stats.inactive_count : stats.external_page_count;
	return ((uint64_t)stats.free_count + reclaim) * vm_page_size;
}

// Only the model label is read. No graphics context or device is opened.
static int display_label(char *buf, int size) {
	CFMutableDictionaryRef match = IOServiceMatching("IOGPU");
	if (!match) return 0;
	io_service_t entry = IOServiceGetMatchingService(MACH_PORT_NULL, match);
	if (!entry) return 0;
	CFTypeRef v = IORegistryEntryCreateCFProperty(entry, CFSTR("model"),
		kCFAllocatorDefault, 0);
	IOObjectRelease(entry);
	if (!v) return 0;
	int ok = CFGetTypeID(v) == CFStringGetTypeID() &&
		CFStringGetCString((CFStringRef)v, buf, size, kCFStringEncodingUTF8);
	CFRelease(v);
	return ok;
}
*/
import "C"

func headroom() uint64 {
	return uint64(C.available_bytes())
}

func display() string {
	var buf [128]C.char
	if C.display_label(&buf[0], C.int(len(buf))) == 0 {
		return ""
	}
	return C.GoString(&buf[0])
}
