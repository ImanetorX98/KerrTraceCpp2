// A4: the geometry from the GPU, coloured on the CPU (--gpu-geometry).
// A frame that needs the CPU only to shade or to export (a .kgeo, Planck
// emission) used to run the whole CPU tracer. With --gpu-geometry Metal traces
// the rays and writes the GeoPixels, the CPU colours them.
//   1. such a frame runs on the GPU geometry, not on the CPU tracer;
//   2. its GeoPixels match the CPU's (FP64) away from hit/miss boundaries:
//      same outcome and ring order, r, redshift, disk azimuth and escape
//      direction close; the single-ray fields as the CPU writes them;
//   3. the image is the CPU colouring of that geometry;
//   4. a semi-transparent disk too: what lies behind the hit (sky or
//      horizon, and where the ray escapes) and, with two layers, the second
//      hit, as the CPU continues the ray through the disk;
//   5. without the flag, or with ray bundles, the frame stays on the CPU.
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
            RenderOptions renderOptions1;
            renderOptions1.use_bundles = bundles;
            renderOptions1.chart = chart;
            renderOptions1.ctl = controls;
            renderOptions1.cp = cp;
            renderOptions1.geo_out = geo;
            return render_image(W, H, frame, sky, renderOptions1);
        };

        for (auto chart : {CoordinateChart::BL, CoordinateChart::KS}) {
            const std::string name = chart == CoordinateChart::BL ? "BL" : "KS";
            for (int variant : {0, 1, 2, 3, 4}) {
                ColorParams cp;
                cp.gpu_geometry = true;
                // 0: the .kgeo export; 1: stratified, whose see-through cells
                // the tracer must skip as the CPU does; 2 and 3: a disk at
                // opacity 0.5, with one layer and with two.
                if (variant == 1) { cp.palette = DiskPalette::STRATIFIED; cp.disk_sigma = 0.2; }
                if (variant == 2 || variant == 3) cp.disk_opacity = 0.5;
                if (variant == 4) cp.disk_edge = 0.5;    // fading rims that meet in the middle
                if (variant == 3) cp.disk_layers = 2;
                const char* names[] = {" blackbody", " stratified", " opacity 0.5", " two layers", " fading rims"};
                const std::string what = name + names[variant];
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
                int behind_wrong = 0, second_wrong = 0, seconds = 0, behind_escapes = 0;
                double r_err = 0, g_err = 0, phi_err = 0, esc_err = 0, second_err = 0, behind_err = 0;
                std::vector<double> r_errs, esc_errs;
                for (int y = 1; y < H - 1; ++y) for (int x = 1; x < W - 1; ++x) {
                    const int i = y * W + x;
                    // Skip a pixel next to a change of outcome, ring order or
                    // what lies behind: FP32 can move a marginal ray across it.
                    bool edge = false;
                    for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
                        const GeoPixel& n = cpu[i + dy * W + dx];
                        const GeoPixel& m = cpu[i];
                        edge |= n.outcome != m.outcome || n.ring_order != m.ring_order ||
                                n._pad[1] != m._pad[1] || n.second_hit != m.second_hit ||
                                n.second_ring_order != m.second_ring_order;
                    }
                    if (edge) continue;
                    ++compared;
                    const GeoPixel& c = cpu[i];
                    const GeoPixel& g = gpu[i];
                    if (g.outcome != c.outcome) { ++outcome_wrong; continue; }
                    fields_wrong += g.magnif != 1.0f || g.coverage != 1.0f || g.fp_dr_a != 0.0f ||
                                    g.fp_dphi_b != 0.0f || g.sky_dth_a != 0.0f || g._pad[0] != 0;
                    // The CPU stops at the opaque middle, the GPU always goes on.
                    if (c.outcome == 1 && cp.disk_edge > 0 &&
                        kt::disk_alpha(c.r, meta.r_disk_in, meta.r_disk_out, cp) >= 1 - 1e-6) continue;
                    behind_wrong += g._pad[1] != c._pad[1];
                    second_wrong += g.second_hit != c.second_hit ||
                                    (c.second_hit && g.second_ring_order != c.second_ring_order);
                    if (c.second_hit && g.second_hit) {
                        ++seconds;
                        second_err = std::max({second_err, double(std::abs(g.second_r - c.second_r) / c.second_r),
                                               double(std::abs(g.second_redshift - c.second_redshift)),
                                               angle_diff(g.second_phi, c.second_phi)});
                    }
                    // The sky behind a semi-transparent hit is where the ray escapes.
                    if (c.outcome == 1 && kt::disk_translucent(cp) && c._pad[1] == 0 && g._pad[1] == 0) {
                        ++behind_escapes;
                        esc_errs.push_back(std::abs(double(g.theta_esc) - c.theta_esc) +
                                           angle_diff(g.phi_esc, c.phi_esc));
                        behind_err = std::max(behind_err, esc_errs.back());
                    }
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
                          << phi_err << ", escape median " << esc_med << " max " << esc_err
                          << "; behind differs " << behind_wrong << " (" << behind_escapes
                          << " escape behind the disk, max error " << behind_err << "), second hit differs " << second_wrong
                          << " (" << seconds << " second hits, max error " << second_err << ")\n";
                check(compared > W * H / 2 && outcome_wrong == 0 && order_wrong == 0,
                      what + ": same outcome and ring order as the CPU");
                // FP32: about 1e-4 typically (measured 5e-5 in r, 1.7e-4 rad in the
                // escape direction), up to 1e-3 next to the photon ring.
                check(r_med < 2e-4 && esc_med < 5e-4,
                      what + ": typical r and escape direction within FP32 error");
                check(r_err < 2e-3 && g_err < 2e-3 && phi_err < 1e-2 && esc_err < 3e-3,
                      what + ": worst r, redshift, azimuth and escape direction within FP32 error");
                check(fields_wrong == 0, what + ": single-ray fields written as the CPU writes them");
                check(behind_wrong == 0 && (variant < 2 || behind_escapes > 100),
                      what + ": what lies behind each hit as on the CPU");
                // Behind one layer the CPU restarts from a linearly interpolated
                // state on the plane; behind two, from the exact state before the
                // step. Its two answers for the same ray differ by up to 1e-2 (BL)
                // and 2e-2 (KS) here; the GPU integrates on without a restart.
                check(behind_err < (variant == 2 ? 2.5e-2 : 3e-3),
                      what + ": the escape behind the disk within the CPU's own restart error");
                check(second_wrong == 0 && (variant < 3 || seconds >= 5) && second_err < 3e-3,
                      what + ": the second hit as on the CPU");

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

            // Rays through the axis (a = 0, centre column of an odd width):
            // BL lost the disk above the shadow there.
            {
                constexpr int w = 33, h = 61;
                FrameParams axis = frame; axis.a = 0; axis.theta = 60; axis.fov = 40; axis.disk_out = 20;
                RenderOptions o;
                o.chart = chart; o.ctl = controls; o.cp.gpu_geometry = true;
                std::vector<GeoPixel> gpu;
                o.geo_out = &gpu;
                render_image(w, h, axis, sky, o);
                KGeoMeta meta;
                const auto ks = trace_geodesics(w, h, axis, false, RaySolverMode::STANDARD, CoordinateChart::KS,
                                                Integrator::RK4_DOUBLING, controls, 0, 0, 1, 0, 0, &o.cp, &meta);
                int wrong = 0, hits = 0; double worst = 0;
                for (int y = 0; y < h && gpu.size() == ks.size(); ++y) {
                    const GeoPixel& g = gpu[y * w + w / 2];
                    const GeoPixel& c = ks[y * w + w / 2];
                    if (g.outcome != c.outcome) { ++wrong; continue; }
                    if (c.outcome != 1) continue;
                    ++hits;
                    wrong += g.ring_order != c.ring_order;
                    worst = std::max({worst, double(std::abs(g.r - c.r) / c.r), angle_diff(g.phi_disk, c.phi_disk)});
                }
                std::cout << "  " << name << " through the axis: " << hits << " hits, " << wrong
                          << " wrong, worst " << worst << '\n';
                check(std::string(last_render_backend) == "gpu-metal-geo" && hits > 10 && wrong == 0 && worst < 1e-2,
                      name + ": the centre column through the axis matches the CPU in KS");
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
            ColorParams translucent; translucent.disk_opacity = 0.5;
            render(translucent, chart, false, nullptr);
            check(std::string(last_render_backend) == "cpu",
                  name + ": a semi-transparent disk without the flag, the CPU");
        }
        ColorParams bundled; bundled.gpu_geometry = true; bundled.planck_emission = true;
        render(bundled, CoordinateChart::BL, true, nullptr);
        check(std::string(last_render_backend) == "cpu", "ray bundles stay on the CPU");
    }
    std::cout << (failures ? "FAILED" : "ALL PASSED") << '\n';
    return failures ? 1 : 0;
}
