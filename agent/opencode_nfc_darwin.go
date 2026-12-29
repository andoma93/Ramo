//go:build darwin && cgo

package main

/*
#cgo LDFLAGS: -framework CoreFoundation
#include <CoreFoundation/CoreFoundation.h>
static CFIndex ramo_normalize(const UInt8 *src, CFIndex n, UInt8 *dst, CFIndex cap) {
    CFStringRef s = CFStringCreateWithBytes(NULL, src, n, kCFStringEncodingUTF8, false);
    if (!s) return 0;
    CFMutableStringRef m = CFStringCreateMutableCopy(NULL, 0, s);
    CFRelease(s);
    if (!m) return 0;
    CFStringNormalize(m, kCFStringNormalizationFormC);
    CFIndex bytes = 0, length = CFStringGetLength(m);
    CFIndex count = CFStringGetBytes(m, CFRangeMake(0, length), kCFStringEncodingUTF8,
                                    0, false, dst, cap, &bytes);
    CFRelease(m);
    return count == length ? bytes : 0;
}
*/
import "C"

// Unlike desktop questions, OpenCode input does not pass through Swift.
func openCodeNFC(text string) string {
	if text == "" {
		return ""
	}
	src, dst := []byte(text), make([]byte, 8192)
	n := C.ramo_normalize((*C.UInt8)(&src[0]), C.CFIndex(len(src)), (*C.UInt8)(&dst[0]), C.CFIndex(len(dst)))
	return string(dst[:n])
}
