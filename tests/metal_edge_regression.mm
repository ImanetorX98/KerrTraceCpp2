// Metal on the edge-on disk of docs/GPU-QUALITY-4K-2026-10-17.md (audit A6).
// At 4K, 18-21 pixels differed from the CPU by more than 48 levels, all on the
// near edge of the disk. Measured on 2026-12-08: every one of them is a ray
// whose outcome differs (direct image n = 0, crossing the plane at r ~ 19.99
// just inside r_out = 20, against the ring n = 1 a ray just outside goes on
// to), and every outcome difference lies within
// 0.15 px of a point where the CPU's own outcome changes (median 0.02 px).
// They are pixel centres on a discontinuity, not trajectory errors; the
// remedy is --ring-refine, not a smaller FP32 tolerance. This test keeps it so:
//   1. where the outcome agrees, no pixel differs by more than 48 levels and
//      the mean difference stays at FP32 noise;
//   2. every outcome difference is within 0.25 px of a CPU outcome change;
//   3. outcome differences stay a small fraction of the frame;
//   4. --ring-refine 4 on both lowers the worst difference. It cannot remove
//      it: the same thing happens one level down, to sub-rays 0.005-0.03 px
//      from the change, and one sub-ray in 16 is still ~50-90 levels after
//      the linear-light average. (A one-pixel margin around the refined set
//      was tried: at 4K it changed nothing, 15 pixels > 48 either way.)
#import <Metal/Metal.h>
#define KERRTRACE_NO_MAIN
#define OUT_DIR "."
#include "../main.cpp"

int main() {
    @autoreleasepool {
        if (!MTLCreateSystemDefaultDevice()) return 77;
        constexpr int W = 1280, H = 720;
        FrameParams frame; frame.a = .998; frame.theta = 84; frame.phi = 0;
        frame.r_obs = 60; frame.fov = 50; frame.disk_out = 20;
        BackgroundImage background;               // black sky: the error is the disk's
        IntegratorControls controls;
        ColorParams colors; colors.palette = DiskPalette::INTERSTELLAR;
        const auto chart = CoordinateChart::KS;

        auto gpu_render = [&](const ColorParams& c) {
            return render_image(W, H, frame, background, false, RaySolverMode::STANDARD, chart,
                                Integrator::RK4_DOUBLING, controls, 1, 1, 0, 0,
                                IntersectionMode::HERMITE, 0, false, false, false, c);
        };
        const auto gpu = gpu_render(colors);
        if (std::string(last_render_backend) != "gpu-metal") {
            std::cerr << "The Metal test must run on the GPU, not a CPU fallback\n";
            return 1;
        }
        ColorParams view = colors; view.ring_order_view = true;
        const auto gpu_view = gpu_render(view);

        KGeoMeta meta;
        const auto geo = trace_geodesics(W, H, frame, false, RaySolverMode::STANDARD, chart,
                                         Integrator::RK4_DOUBLING, controls, 0, 0, 1, 0, 0,
                                         &colors, &meta);
        const auto cpu = colorize_buffer(geo, W, H, colors, background, 1, frame.a,
                                         meta.r_isco, meta.r_disk_in, meta.r_disk_out);

        // Outcome keys: 0 sky, 1 horizon, 2 + n for a disk hit of order n (n <= 3).
        auto cpu_key = [](const GeoPixel& p) {
            return p.outcome == 1 ? 2 + std::min<int>(p.ring_order, 3) : p.outcome == 2 ? 1 : 0;
        };
        auto gpu_key = [](RGB c) {
            const int order[4][3] = {{235, 140, 40}, {40, 200, 235}, {230, 60, 200}, {255, 255, 255}};
            for (int n = 0; n < 4; ++n)
                if (c.r == order[n][0] && c.g == order[n][1] && c.b == order[n][2]) return 2 + n;
            return (c.r == 0 && c.g == 0 && c.b == 0) ? 1 : 0;
        };
        KNdSMetric g(1, frame.a, 0, 0);
        Camera cam(frame.r_obs, frame.theta, frame.phi, frame.fov, W, H);
        auto ray_key = [&](int x, int y, double ox, double oy) {
            const TraceResult t = trace_single_ks(cam.pixel_ray(x, y, g, ox, oy), g, meta.r_disk_in,
                                                  meta.r_disk_out, 1.05 * frame.r_obs,
                                                  Integrator::RK4_DOUBLING, controls, &colors);
            return t.out == Outcome::DISK_HIT ? 2 + std::min(t.ring_order, 3)
                 : t.out == Outcome::HORIZON ? 1 : 0;
        };

        int same_outcome_large = 0, differ = 0, far = 0, agree = 0;
        double agree_err = 0;
        double worst = 0;
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
            const int i = y * W + x;
            const int e = std::max({std::abs(int(gpu[i].r) - cpu[i].r), std::abs(int(gpu[i].g) - cpu[i].g),
                                    std::abs(int(gpu[i].b) - cpu[i].b)});
            const int kc = cpu_key(geo[i]), kg = gpu_key(gpu_view[i]);
            if (kc == kg) {
                same_outcome_large += e > 48;
                agree_err += (std::abs(int(gpu[i].r) - cpu[i].r) + std::abs(int(gpu[i].g) - cpu[i].g)
                              + std::abs(int(gpu[i].b) - cpu[i].b)) / 3.0;
                ++agree;
                continue;
            }
            ++differ;
            // Distance to the nearest sub-pixel offset where the CPU changes outcome.
            double d = 1;
            for (int s = 1; s <= 25 && d == 1; ++s) {
                const double o = 0.01 * s;
                if (ray_key(x, y, o, 0) != kc || ray_key(x, y, -o, 0) != kc ||
                    ray_key(x, y, 0, o) != kc || ray_key(x, y, 0, -o) != kc) d = o;
            }
            worst = std::max(worst, d);
            if (d > 0.25) {
                ++far;
                std::cout << "  far from any CPU outcome change: (" << x << "," << y << ") cpu "
                          << kc << " gpu " << kg << '\n';
            }
        }
        std::cout << "Metal edge-on " << W << "x" << H << ": outcome differs on " << differ
                  << " pixels (" << 100.0 * differ / (W * H) << "%), farthest from a CPU outcome change "
                  << worst << " px; same outcome: mean difference " << agree_err / agree
                  << " levels, > 48 levels on " << same_outcome_large << '\n';
        int worst_unrefined = 0;
        for (int i = 0; i < W * H; ++i)
            worst_unrefined = std::max({worst_unrefined, std::abs(int(gpu[i].r) - cpu[i].r),
                                        std::abs(int(gpu[i].g) - cpu[i].g), std::abs(int(gpu[i].b) - cpu[i].b)});
        int failures = 0;
        auto check = [&](bool ok, const char* what) {
            std::cout << (ok ? "[PASS] " : "[FAIL] ") << what << '\n';
            failures += !ok;
        };
        check(same_outcome_large == 0 && agree_err / agree < 0.05,
              "where the outcome agrees, the colour agrees (none > 48 levels, mean < 0.05)");
        check(far == 0, "every outcome difference sits within 0.25 px of a CPU outcome change");
        check(differ <= W * H / 2000, "outcome differences are under 0.05% of the frame");

        ColorParams refined = colors; refined.ring_refine = 4;
        const auto gpu_r = gpu_render(refined);
        const auto cpu_r = colorize_and_refine(geo, W, H, frame, false, RaySolverMode::STANDARD, chart,
                                               Integrator::RK4_DOUBLING, controls, 0, 0, 1, 0, 0,
                                               refined, background, meta, false, nullptr);
        int refined_large = 0, refined_worst = 0;
        for (int i = 0; i < W * H; ++i) {
            const int e = std::max({std::abs(int(gpu_r[i].r) - cpu_r[i].r), std::abs(int(gpu_r[i].g) - cpu_r[i].g),
                                    std::abs(int(gpu_r[i].b) - cpu_r[i].b)});
            refined_large += e > 48;
            refined_worst = std::max(refined_worst, e);
        }
        std::cout << "  worst difference: one ray per pixel " << worst_unrefined << " levels, --ring-refine 4 "
                  << refined_worst << " (" << refined_large << " pixels > 48)\n";
        check(refined_worst < worst_unrefined, "--ring-refine 4 lowers the worst GPU-CPU difference");
        std::cout << (failures ? "FAILED" : "ALL PASSED") << '\n';
        return failures ? 1 : 0;
    }
}
