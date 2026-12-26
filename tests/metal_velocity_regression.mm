// A moving camera (--camera-velocity) on Metal against the CPU: the same picture
// as close as the two are for a camera at rest, with each solver, with
// --radiance, and through --gpu-geometry.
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
constexpr int W = 128, H = 72;

// A smooth sky, so that a sub-pixel difference is not a star more or less.
BackgroundImage smooth_sky() {
    BackgroundImage sky;
    sky.w = 256; sky.h = 128;
    for (int y = 0; y < sky.h; ++y) for (int x = 0; x < sky.w; ++x)
        for (int c = 0; c < 3; ++c)
            sky.px.push_back(uint8_t(90 + 40*std::sin(2*M_PI*x/sky.w + c) * std::sin(M_PI*y/sky.h)));
    return sky;
}
// Mean difference per channel over the pixels not on an edge, and how many are.
struct Difference { double mean; double edges; };
Difference compare(const std::vector<RGB>& a, const std::vector<RGB>& b) {
    double sum = 0; int n = 0, edges = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const int d = std::max({std::abs(a[i].r-b[i].r), std::abs(a[i].g-b[i].g), std::abs(a[i].b-b[i].b)});
        if (d > 24) ++edges; else { sum += d; ++n; }
    }
    return {sum/std::max(n, 1), double(edges)/double(a.size())};
}
}

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return 77;
        print_metal_device(device);
        const BackgroundImage sky = smooth_sky();
        FrameParams rest;
        rest.a = .8; rest.theta = 78; rest.phi = 15; rest.r_obs = 20; rest.fov = 80; rest.disk_out = 12;
        FrameParams moving = rest;
        moving.camera_beta[0] = -.4; moving.camera_beta[1] = .1; moving.camera_beta[2] = .35;
        const auto cpu_image = [&](const FrameParams& fp, RenderOptions o) {
            KGeoMeta meta;
            const auto geo = trace_geodesics(W, H, fp, false, o.solver_mode, o.chart, Integrator::RK4_DOUBLING,
                                             o.ctl, 0, 0, 1, 0, 0, &o.cp, &meta);
            return colorize_and_refine(geo, W, H, fp, false, o.solver_mode, o.chart, Integrator::RK4_DOUBLING,
                                       o.ctl, 0, 0, 1, 0, 0, o.cp, sky, meta, false, nullptr);
        };
        struct Case { const char* name; CoordinateChart chart; RaySolverMode solver; DiskPalette palette; bool radiance, geometry; };
        const Case cases[]{
            {"BL", CoordinateChart::BL, RaySolverMode::STANDARD, DiskPalette::BLACKBODY, false, false},
            {"KS, Interstellar", CoordinateChart::KS, RaySolverMode::STANDARD, DiskPalette::INTERSTELLAR, false, false},
            {"semi-analytic", CoordinateChart::BL, RaySolverMode::SEMI_ANALYTIC, DiskPalette::BLACKBODY, false, false},
            {"elliptic", CoordinateChart::BL, RaySolverMode::ELLIPTIC_CLOSED, DiskPalette::BLACKBODY, false, false},
            {"radiance", CoordinateChart::KS, RaySolverMode::STANDARD, DiskPalette::BLACKBODY, true, false},
            {"GPU geometry, two layers", CoordinateChart::KS, RaySolverMode::STANDARD, DiskPalette::BLACKBODY, false, true}};
        for (const auto& c : cases) {
            RenderOptions o;
            o.chart = c.chart; o.solver_mode = c.solver; o.ctl.max_steps = 60000;
            o.cp.palette = c.palette; o.cp.radiance = c.radiance;
            if (c.geometry) { o.cp.gpu_geometry = true; o.cp.disk_opacity = .5; o.cp.disk_layers = 2; }
            Difference d[2];
            bool on_gpu = true;
            for (int k = 0; k < 2; ++k) {
                const auto& fp = k ? moving : rest;
                const auto gpu = render_image(W, H, fp, sky, o);
                const std::string backend = last_render_backend;
                if (backend == "cpu" && metal_device_is_paravirtual(device)) {
                    std::cout << "SKIP: the paravirtual GPU cannot run the kernel\n";
                    return 77;
                }
                on_gpu = on_gpu && backend == (c.geometry ? "gpu-metal-geo" : "gpu-metal");
                d[k] = compare(gpu, cpu_image(fp, o));
            }
            const auto still = cpu_image(rest, o), fast = cpu_image(moving, o);
            std::cout << "  " << c.name << ": at rest " << d[0].mean << " (" << 100*d[0].edges << "% edges), moving "
                      << d[1].mean << " (" << 100*d[1].edges << "%), effect " << compare(still, fast).edges*100 << "%\n";
            check(on_gpu, std::string(c.name) + ": runs on the GPU");
            check(d[1].mean < d[0].mean + .5 && d[1].edges < d[0].edges + .005,
                  std::string(c.name) + ": a moving camera sees what it does on the CPU");
        }
    }
    return failures != 0;
}
