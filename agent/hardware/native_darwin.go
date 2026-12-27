//go:build darwin && cgo

package hardware

/*
#cgo LDFLAGS: -framework CoreFoundation -framework IOKit
#include <mach/mach.h>
#include <stddef.h>
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>

// An older kernel can return fewer words than the build SDK declares.
// Only require the prefix through external_page_count, inclusive.
enum {
	required_vm_words = (offsetof(vm_statistics64_data_t, external_page_count)
		+ sizeof(((vm_statistics64_data_t *)0)->external_page_count)) / sizeof(integer_t)
};
static mach_msg_type_number_t read_vm_info(vm_statistics64_data_t *stats) {
	mach_port_t host = mach_host_self();
	mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
	kern_return_t status = host_statistics64(host, HOST_VM_INFO64,
		(host_info64_t)stats, &count);
	mach_port_deallocate(mach_task_self(), host);
	return status == KERN_SUCCESS ? count : 0;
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
	var stats C.vm_statistics64_data_t
	words := C.read_vm_info(&stats)
	return vmHeadroom(uint32(words), uint64(C.vm_page_size), uint32(stats.free_count),
		uint32(stats.inactive_count), uint32(stats.external_page_count))
}

func vmHeadroom(words uint32, pageSize uint64, free, inactive, external uint32) uint64 {
	if words < C.required_vm_words || words > C.HOST_VM_INFO64_COUNT {
		return 0
	}
	// Mach includes speculative pages in free_count. Do not count them twice.
	return (uint64(free) + uint64(min(inactive, external))) * pageSize
}

func display() string {
	var buf [128]C.char
	if C.display_label(&buf[0], C.int(len(buf))) == 0 {
		return ""
	}
	return C.GoString(&buf[0])
}
