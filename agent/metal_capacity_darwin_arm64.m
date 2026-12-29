//go:build darwin && arm64 && cgo

#import <Metal/Metal.h>

uint64_t ramo_metal_working_set(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        uint64_t bytes = device.hasUnifiedMemory ? device.recommendedMaxWorkingSetSize : 0;
        [device release];
        return bytes;
    }
}
