#pragma once
// The GitHub macOS runners have no real GPU: Metal runs on the "Apple
// Paravirtual device", which compiles the shader but cannot build its largest
// kernels (the unified trace_pixel, the pixel-list kernel, test kernels that
// inline whole ray tracers). A Metal test that meets such a limit there skips
// (exit 77, with the reason) instead of failing; on a real GPU the same
// condition is a failure. The renderer itself falls back to the CPU.
#import <Metal/Metal.h>
#include <iostream>

inline bool metal_device_is_paravirtual(id<MTLDevice> device) {
    return device && [[device name] rangeOfString:@"Paravirtual"].location != NSNotFound;
}

inline void print_metal_device(id<MTLDevice> device) {
    std::cout << "Metal device: " << (device ? [[device name] UTF8String] : "none") << '\n';
}
