// The Metal bundle's |det J| against the CPU bundle's (audit C3): both are the
// disk area per unit solid angle, |det d(r, r phi)/d(alpha, beta)|. Until
// 2026-12-04 Metal left out the factor r and returned |det d(r, phi)/d(alpha,
// beta)|, a different quantity: 6 to 12 times smaller on this frame.
// Calls the production shader function, not a port.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#define KERRTRACE_NO_MAIN
#ifndef OUT_DIR
#define OUT_DIR "."
#endif
#include "../main.cpp"
#include "../gpu/metal/metal_renderer.hpp"
#include "metal_device.hpp"

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc != 2) return 1;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return 77;
        print_metal_device(device);
        NSError* error = nil;
        NSString* source = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]]
            encoding:NSUTF8StringEncoding error:&error];
        if (!source) { std::cerr << [[error localizedDescription] UTF8String] << '\n'; return 1; }
        source = [source stringByAppendingString:@R"(
kernel void test_bundle_magnif(constant KNdSParams& kp [[buffer(0)]],
                               constant CameraParams& cp [[buffer(1)]],
                               device const int2* pix [[buffer(2)]],
                               device float* out [[buffer(3)]],
                               uint i [[thread_position_in_grid]]) {
    const int span = max(cp.width - 1, 1);
    const float alpha = cp.fov_h * (float(pix[i].x) - 0.5f * (cp.width - 1)) / float(span);
    const float beta  = cp.fov_h * (0.5f * (cp.height - 1) - float(pix[i].y)) / float(span);
    const RayTraceResultBL c = trace_standard_chart_from_angles(
        alpha, beta, kp.M, kp.a, kp.Q, kp.Lambda,
        cp.r_obs, cp.theta_obs, cp.phi_obs,
        kp.r_horizon, kp.r_isco, kp.r_disk_out,
        cp.chart, cp.intersection_mode, cp.integrator_mode,
        cp.max_steps, cp.step_init, cp.integrator_tol, cp, nullptr);   // no stratified cells
    float red = c.redshift;
    out[i] = (c.outcome == 1) ? bundle_disk_magnif(alpha, beta, c, kp, cp, red, nullptr) : -1.0f;
}
)"];
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion2_4;
        if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        else options.fastMathEnabled = NO;
#pragma clang diagnostic pop
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:options error:&error];
        id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"test_bundle_magnif"] : nil;
        id<MTLComputePipelineState> pipeline = fn ?
            [device newComputePipelineStateWithFunction:fn error:&error] : nil;
        if (!pipeline) {
            std::cerr << [[error localizedDescription] UTF8String] << '\n';
            if (metal_device_is_paravirtual(device)) {
                std::cout << "skipped: the paravirtual GPU cannot build the test kernel\n";
                return 77;
            }
            return 1;
        }

        // The frame of tests/magnif_regression.cpp.
        const int W = 160, H = 90;
        KNdSMetric g(1, 0.9, 0, 0);
        const double r_in = g.r_isco(), r_out = 12, r_esc = 63;
        Camera cam(60, 82, 0, 30, W, H);
        KNdSParams_C kp{1.0f, 0.9f, 0.0f, 0.0f, float(g.r_horizon()), float(r_in), float(r_out)};
        CameraParams_C cp{};
        cp.r_obs = float(cam.r_obs); cp.theta_obs = float(cam.theta_obs);
        cp.phi_obs = float(cam.phi_obs); cp.fov_h = float(cam.fov_h);
        cp.width = W; cp.height = H;
        cp.use_bundles = 1; cp.intersection_mode = 1;
        cp.max_steps = 500000; cp.step_init = 1.0f; cp.integrator_tol = 1e-7f;

        // Pixels whose half-pixel neighbours all land on the same image: a
        // pencil across a ring boundary or the disk edge has no derivative.
        std::vector<int> pix;
        std::vector<double> cpu;
        for (int y = 1; y < H - 1; y += 2) for (int x = 1; x < W - 1; x += 2) {
            const BundleResult bu = trace_bundle(x, y, cam, g, r_in, r_out, r_esc);
            if (!bu.disk_hit) continue;
            bool same = true;
            for (auto [ox, oy] : {std::pair{.5, 0.}, {-.5, 0.}, {0., .5}, {0., -.5}}) {
                const TraceResult t = trace_single(cam.pixel_ray(x, y, g, ox, oy), g, r_in, r_out, r_esc);
                same = same && t.out == Outcome::DISK_HIT && t.ring_order == bu.ring_order;
            }
            if (!same) continue;
            pix.push_back(x); pix.push_back(y);
            cpu.push_back(bu.magnif);
        }
        const NSUInteger n = cpu.size();
        id<MTLBuffer> pbuf = [device newBufferWithBytes:pix.data() length:pix.size() * sizeof(int)
                                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> obuf = [device newBufferWithLength:n * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        int failures = 0;
        auto check = [&](bool ok, const char* what) {
            std::cout << (ok ? "[PASS] " : "[FAIL] ") << what << '\n';
            failures += !ok;
        };
        // The anti-fireflies branch takes a median of three one-sided
        // determinants; it has to measure the same thing.
        for (int af = 0; af < 2; ++af) {
            CameraParams_C cpf = cp;
            cpf.anti_fireflies = af;
            id<MTLCommandQueue> queue = [device newCommandQueue];
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pipeline];
            [enc setBytes:&kp length:sizeof(kp) atIndex:0];
            [enc setBytes:&cpf length:sizeof(cpf) atIndex:1];
            [enc setBuffer:pbuf offset:0 atIndex:2];
            [enc setBuffer:obuf offset:0 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            const float* gpu = static_cast<const float*>([obuf contents]);

            std::vector<double> ratio;
            int missed = 0, off = 0;
            for (NSUInteger i = 0; i < n; ++i) {
                if (!(gpu[i] > 0)) { ++missed; continue; }
                const double q = gpu[i] / cpu[i];
                ratio.push_back(q);
                off += std::abs(q - 1) > 0.10;
            }
            std::sort(ratio.begin(), ratio.end());
            const double med = ratio.empty() ? 0 : ratio[ratio.size() / 2];
            std::cout << "  anti-fireflies " << (af ? "on" : "off") << ": " << n
                      << " disk pixels; Metal / CPU |det J|: median " << med
                      << ", off by >10%: " << off << ", Metal missed the disk: " << missed << '\n';
            check(n > 200 && missed <= int(n) / 100, "Metal finds the disk where the CPU bundle does");
            check(std::abs(med - 1) < 0.02 && off <= int(n) / 20,
                  "Metal magnif is the CPU's |det d(r, r phi)/d(alpha, beta)|");
        }
        std::cout << (failures ? "FAILED" : "ALL PASSED") << '\n';
        return failures ? 1 : 0;
    }
}
