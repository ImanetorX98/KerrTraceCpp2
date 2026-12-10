// A4: the geometry from the GPU, coloured on the CPU (--gpu-geometry).
// A frame that needs the CPU only to shade or to export (a .kgeo, Planck
// emission) used to run the whole CPU tracer. With --gpu-geometry Metal traces
// the rays and writes the GeoPixels, the CPU colours them.
//   1. such a frame runs on the GPU geometry, not on the CPU tracer;
//   2. its GeoPixels match the CPU's (FP64) away from hit/miss boundaries:
//      same outcome and ring order, r, redshift, disk azimuth and escape
//      direction close; the single-ray fields as the CPU writes them;
//   3. the image is the CPU colouring of that geometry;
//   4. without the flag, or where the GPU geometry cannot serve (ray bundles,
//      a semi-transparent disk), the frame stays on the CPU tracer.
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
double angle_diff(double a, double b) {
    const double d = std::remainder(a - b, 2 * M_PI);
    return std::abs(d);
}
}

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return 77;
        print_metal_device(device);
        constexpr int W = 96, H = 54;
        FrameParams frame; frame.a = .5; frame.theta = 80; frame.phi = 15;
        frame.r_obs = 40; frame.fov = 45; frame.disk_out = 12;
        BackgroundImage sky;
        IntegratorControls controls; controls.max_steps = 60000;
        auto render = [&](const ColorParams& cp, CoordinateChart chart, bool bundles,
                          std::vector<GeoPixel>* geo) {
            return render_image(W, H, frame, sky, bundles, RaySolverMode::STANDARD, chart,
                                Integrator::RK4_DOUBLING, controls, 1, 1, 0, 0,
                                IntersectionMode::HERMITE, 0, false, false, false, cp, geo);
        };

        for (auto chart : {CoordinateChart::BL, CoordinateChart::KS}) {
            const std::string name = chart == CoordinateChart::BL ? "BL" : "KS";
            for (int variant : {0, 1}) {
                ColorParams cp;
                cp.gpu_geometry = true;
                // 0: the .kgeo export; 1: stratified, whose see-through cells
                // the tracer must skip as the CPU does.
                if (variant == 1) { cp.palette = DiskPalette::STRATIFIED; cp.disk_sigma = 0.2; }
                const std::string what = name + (variant ? " stratified" : " blackbody");
                std::vector<GeoPixel> gpu;
                const auto image = render(cp, chart, false, &gpu);
                if (std::string(last_render_backend) == "cpu" && metal_device_is_paravirtual(device)) {
                    std::cout << "SKIP: the paravirtual GPU cannot run the kernel\n";
                    return 77;
                }
                check(std::string(last_render_backend) == "gpu-metal-geo",
                      what + ": a .kgeo export runs on the GPU geometry (got " +
                      last_render_backend + ")");
                if (gpu.size() != size_t(W) * H) { check(false, what + ": geometry returned"); continue; }

                KGeoMeta meta;
                const auto cpu = trace_geodesics(W, H, frame, false, RaySolverMode::STANDARD, chart,
                                                 Integrator::RK4_DOUBLING, controls, 0, 0, 1, 0, 0,
                                                 &cp, &meta);
                int compared = 0, outcome_wrong = 0, order_wrong = 0, fields_wrong = 0;
                double r_err = 0, g_err = 0, phi_err = 0, esc_err = 0;
                std::vector<double> r_errs, esc_errs;
                for (int y = 1; y < H - 1; ++y) for (int x = 1; x < W - 1; ++x) {
                    const int i = y * W + x;
                    // Skip a pixel next to a change of outcome or ring order:
                    // FP32 can move a marginal ray across it.
                    bool edge = false;
                    for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
                        const GeoPixel& n = cpu[i + dy * W + dx];
                        edge |= n.outcome != cpu[i].outcome || n.ring_order != cpu[i].ring_order;
                    }
                    if (edge) continue;
                    ++compared;
                    const GeoPixel& c = cpu[i];
                    const GeoPixel& g = gpu[i];
                    if (g.outcome != c.outcome) { ++outcome_wrong; continue; }
                    fields_wrong += g.magnif != 1.0f || g.coverage != 1.0f || g.fp_dr_a != 0.0f ||
                                    g.fp_dphi_b != 0.0f || g.sky_dth_a != 0.0f || g.second_hit != 0 ||
                                    g._pad[0] != 0 || g._pad[1] != c._pad[1];
                    if (c.outcome == 1) {
                        order_wrong += g.ring_order != c.ring_order;
                        r_errs.push_back(std::abs(g.r - c.r) / c.r);
                        r_err = std::max(r_err, r_errs.back());
                        g_err = std::max(g_err, double(std::abs(g.redshift - c.redshift)));
                        phi_err = std::max(phi_err, angle_diff(g.phi_disk, c.phi_disk));
                    } else if (c.outcome == 0) {
                        esc_errs.push_back(std::abs(double(g.theta_esc) - c.theta_esc) +
                                           angle_diff(g.phi_esc, c.phi_esc));
                        esc_err = std::max(esc_err, esc_errs.back());
                    }
                }
                auto median = [](std::vector<double> v) {
                    if (v.empty()) return 1.0;
                    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                    return v[v.size() / 2];
                };
                const double r_med = median(r_errs), esc_med = median(esc_errs);
                std::cout << "  " << what << ": " << compared << " pixels, outcome differs "
                          << outcome_wrong << ", ring order " << order_wrong << "; |dr|/r median "
                          << r_med << " max " << r_err << ", |dg| max " << g_err << ", |dphi| max "
                          << phi_err << ", escape median " << esc_med << " max " << esc_err << '\n';
                check(compared > W * H / 2 && outcome_wrong == 0 && order_wrong == 0,
                      what + ": same outcome and ring order as the CPU");
                // FP32: about 1e-4 typically (measured 5e-5 in r, 1.7e-4 rad in the
                // escape direction), up to 1e-3 next to the photon ring.
                check(r_med < 2e-4 && esc_med < 5e-4,
                      what + ": typical r and escape direction within FP32 error");
                check(r_err < 2e-3 && g_err < 2e-3 && phi_err < 1e-2 && esc_err < 3e-3,
                      what + ": worst r, redshift, azimuth and escape direction within FP32 error");
                check(fields_wrong == 0, what + ": single-ray fields written as the CPU writes them");

                KGeoMeta m{(uint32_t)W, (uint32_t)H, 1, frame.a, 0, 0, meta.r_isco, meta.r_isco,
                           frame.disk_out, frame.theta, frame.phi, frame.r_obs};
                const auto coloured = colorize_buffer(gpu, W, H, cp, sky, 1, frame.a, m.r_isco,
                                                      m.r_disk_in, m.r_disk_out);
                bool same = coloured.size() == image.size();
                for (size_t i = 0; same && i < image.size(); ++i)
                    same = coloured[i].r == image[i].r && coloured[i].g == image[i].g &&
                           coloured[i].b == image[i].b;
                check(same, what + ": the image is the CPU colouring of the GPU geometry");
            }

            // A shading feature only the CPU has, without an export.
            ColorParams planck; planck.gpu_geometry = true; planck.planck_emission = true;
            render(planck, chart, false, nullptr);
            check(std::string(last_render_backend) == "gpu-metal-geo",
                  name + ": Planck emission runs on the GPU geometry");

            // Where it cannot serve, or is not asked for: the CPU tracer.
            ColorParams off; off.planck_emission = true;
            render(off, chart, false, nullptr);
            check(std::string(last_render_backend) == "cpu", name + ": without the flag, the CPU");
            ColorParams translucent = planck; translucent.disk_opacity = 0.5;
            render(translucent, chart, false, nullptr);
            check(std::string(last_render_backend) == "cpu",
                  name + ": a semi-transparent disk stays on the CPU");
        }
        ColorParams bundled; bundled.gpu_geometry = true; bundled.planck_emission = true;
        render(bundled, CoordinateChart::BL, true, nullptr);
        check(std::string(last_render_backend) == "cpu", "ray bundles stay on the CPU");
    }
    std::cout << (failures ? "FAILED" : "ALL PASSED") << '\n';
    return failures ? 1 : 0;
}
