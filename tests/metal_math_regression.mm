// The shader's floating-point mode (audit B1, --metal-math). Safe, the old
// default, keeps every operation separate (no fused multiply-add, no
// reassociation) and is about ten times slower; Relaxed, the default since
// December 2026, gives the same geometry and keeps NaN and infinity, which the
// tracers test with isfinite to stop a ray that blew up.
//   1. the default is Relaxed;
//   2. on this GPU, a shader compiled Relaxed still sees 0/0 and 1/0 as not
//      finite (fast-math once broke this, audit 2026-09-08);
//   3. a Relaxed frame is the Safe frame to within rounding, and as close to
//      the CPU as the Safe one;
//   4. switching mode recompiles: Safe again gives the first Safe frame bit for bit.
#import <Metal/Metal.h>
#define KERRTRACE_NO_MAIN
#define OUT_DIR "."
#include "../main.cpp"
#include "metal_device.hpp"

namespace {
int failures = 0;
void check(bool ok, const std::string& description) {
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << description << '\n';
    if (!ok) ++failures;
}

struct Diff { double mean, big; };   // mean |difference| in levels, fraction off by > 8
Diff diff(const std::vector<RGB>& a, const std::vector<RGB>& b) {
    double sum = 0; long big = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const int d[3] = {std::abs(a[i].r - b[i].r), std::abs(a[i].g - b[i].g), std::abs(a[i].b - b[i].b)};
        sum += d[0] + d[1] + d[2];
        big += std::max({d[0], d[1], d[2]}) > 8;
    }
    return {sum / (3.0 * a.size()), double(big) / a.size()};
}

// isfinite on 0/0, 1/0, 1/1 read from a buffer, so nothing folds at compile time.
bool isfinite_survives(id<MTLDevice> dev, MTLMathMode mode) {
    NSString* src = @"#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void k(device const float* in [[buffer(0)]], device int* out [[buffer(1)]],"
        " uint i [[thread_position_in_grid]]) { out[i] = isfinite(in[i] / in[i + 3]) ? 1 : 0; }\n";
    MTLCompileOptions* o = [MTLCompileOptions new];
    o.mathMode = mode;
    NSError* e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:o error:&e];
    id<MTLComputePipelineState> p = lib ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"] error:&e] : nil;
    if (!p) return false;
    const float in[6] = {0, 1, 1, 0, 0, 1};
    id<MTLBuffer> bi = [dev newBufferWithBytes:in length:sizeof(in) options:0];
    id<MTLBuffer> bo = [dev newBufferWithLength:3 * sizeof(int) options:0];
    id<MTLCommandBuffer> c = [[dev newCommandQueue] commandBuffer];
    id<MTLComputeCommandEncoder> en = [c computeCommandEncoder];
    [en setComputePipelineState:p];
    [en setBuffer:bi offset:0 atIndex:0];
    [en setBuffer:bo offset:0 atIndex:1];
    [en dispatchThreads:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(3, 1, 1)];
    [en endEncoding];
    [c commit];
    [c waitUntilCompleted];
    const int* r = static_cast<const int*>([bo contents]);
    return r[0] == 0 && r[1] == 0 && r[2] == 1;
}
}

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return 77;
        print_metal_device(device);
        check(metal_math() == MetalMath::RELAXED, "the default floating-point mode is Relaxed");
        check(isfinite_survives(device, MTLMathModeRelaxed),
              "compiled Relaxed, isfinite still rejects 0/0 and 1/0");

        constexpr int W = 192, H = 108;
        FrameParams frame; frame.a = .9; frame.theta = 80; frame.r_obs = 40; frame.fov = 45; frame.disk_out = 14;
        BackgroundImage sky;
        sky.w = 64; sky.h = 32; sky.px.resize(size_t(sky.w) * sky.h * 3);
        for (size_t i = 0; i < sky.px.size(); ++i) sky.px[i] = uint8_t((i * 37) % 251);  // a textured sky
        IntegratorControls controls; controls.max_steps = 60000;
        auto render = [&](MetalMath mode) {
            metal_set_math(mode);
            auto img = render_image(W, H, frame, sky, false, RaySolverMode::STANDARD, CoordinateChart::KS,
                                    Integrator::RK4_DOUBLING, controls, 1, 1, 0, 0);
            return std::make_pair(img, std::string(last_render_backend));
        };
        const auto safe = render(MetalMath::SAFE);
        if (safe.second != "gpu-metal") {
            if (metal_device_is_paravirtual(device)) { std::cout << "SKIP: paravirtual GPU\n"; return 77; }
            check(false, "the frame runs on Metal");
        }
        const auto relaxed = render(MetalMath::RELAXED);
        // The CI's paravirtual GPU builds the kernels compiled Safe but not
        // those compiled Relaxed; there the frame falls back to the CPU.
        if (relaxed.second != "gpu-metal" && metal_device_is_paravirtual(device)) {
            std::cout << "SKIP: the paravirtual GPU cannot build the Relaxed kernels\n";
            metal_set_math(MetalMath::RELAXED);
            return 77;
        }
        const auto safe_again = render(MetalMath::SAFE);
        KGeoMeta meta;
        const ColorParams cp;
        const auto geo = trace_geodesics(W, H, frame, false, RaySolverMode::STANDARD, CoordinateChart::KS,
                                         Integrator::RK4_DOUBLING, controls, 0, 0, 1, 0, 0, &cp, &meta);
        const auto cpu = colorize_buffer(geo, W, H, cp, sky, 1, frame.a, meta.r_isco, meta.r_disk_in, meta.r_disk_out);

        const Diff sr = diff(safe.first, relaxed.first), sc = diff(safe.first, cpu), rc = diff(relaxed.first, cpu);
        std::cout << "  Safe vs Relaxed: mean " << sr.mean << " levels, " << 100 * sr.big << "% off by > 8\n"
                  << "  vs CPU: Safe mean " << sc.mean << " (" << 100 * sc.big << "%), Relaxed mean " << rc.mean
                  << " (" << 100 * rc.big << "%)\n";
        check(relaxed.second == "gpu-metal" && sr.mean < 0.2 && sr.big < 0.005,
              "a Relaxed frame is the Safe frame to within rounding");
        check(rc.mean < 1.5 * sc.mean + 0.05 && rc.big < 1.5 * sc.big + 0.002,
              "Relaxed is as close to the CPU as Safe");
        check(diff(safe.first, safe_again.first).mean == 0.0, "back to Safe, the frame is the first Safe one");
        metal_set_math(MetalMath::RELAXED);
    }
    std::cout << (failures ? "FAILED" : "ALL PASSED") << '\n';
    return failures ? 1 : 0;
}
