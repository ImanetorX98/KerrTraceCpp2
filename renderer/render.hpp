#pragma once
#include <atomic>
// Full render: phase 1 + phase 2 on the chosen backend.
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.

#include "phase1.hpp"
#include "colorize.hpp"
#ifdef KT_USE_KOKKOS
#include "kokkos_color.hpp"
#endif
#include "backend_select.hpp"
#include "wormhole_disks.hpp"

// ── Ring refinement ──────────────────────────────────────────
// Pixels where the ring order changes: an 8-neighbour has another outcome or
// order, and one of the two is a photon-ring image (n >= 1). The rings get
// thinner by ~e^pi per order, so from n = 2 on they are narrower than a pixel
// and one ray per pixel draws them as dotted lines; the rim of the direct image
// (n = 0 against the sky) is left to the bundle edge resampling.
// key: outcome (0 sky, 2 horizon, 3 sky B) negative failure code, or 4 + ring order for a disk hit.
static std::vector<uint32_t> ring_boundary_from_keys(const std::vector<int>& key, int W, int H) {
    auto order = [](int k) { return k >= 4 ? k - 4 : 0; };
    std::vector<uint32_t> out;
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        const int p = key[size_t(y)*W + x];
        bool edge = false;
        for (int dy = -1; dy <= 1 && !edge; ++dy) for (int dx = -1; dx <= 1 && !edge; ++dx) {
            const int qx = x + dx, qy = y + dy;
            if ((dx == 0 && dy == 0) || qx < 0 || qy < 0 || qx >= W || qy >= H) continue;
            const int q = key[size_t(qy)*W + qx];
            edge = p != q && (order(p) >= 1 || order(q) >= 1);
        }
        if (edge) out.push_back(uint32_t(y*W + x));
    }
    return out;
}

static std::vector<uint32_t> ring_boundary_pixels(const std::vector<GeoPixel>& geo, int W, int H) {
    std::vector<int> key(geo.size());
    for (size_t i = 0; i < geo.size(); ++i)
        key[i] = geo[i].outcome == 1 ? 4 + int(geo[i].ring_order)
               : geo[i].outcome >= GEO_STEP_LIMIT ? -int(geo[i].outcome) : int(geo[i].outcome);
    return ring_boundary_from_keys(key, W, H);
}

// Linear-light average of k*k colour samples per pixel, back to display values.
struct LinearAccumulator {
    double gamma;
    std::vector<double> acc;
    LinearAccumulator(size_t n, double g) : gamma(std::max(g, 1e-6)), acc(n * 3, 0.0) {}
    void add(size_t i, RGB c) {
        acc[3*i + 0] += std::pow(c.r / 255.0, gamma);
        acc[3*i + 1] += std::pow(c.g / 255.0, gamma);
        acc[3*i + 2] += std::pow(c.b / 255.0, gamma);
    }
    RGB mean(size_t i, int samples) const {
        auto back = [&](double l) {
            return (uint8_t)std::lround(255.0 * std::pow(clamp(l / samples, 0.0, 1.0), 1.0 / gamma));
        };
        return {back(acc[3*i]), back(acc[3*i + 1]), back(acc[3*i + 2])};
    }
};

// Phase 2 on the CPU, then --ring-refine: the boundary pixels are traced again
// on a k x k grid of sub-pixel offsets, each sub-ray coloured on its own, and
// the colours averaged in linear light (as --camera-spp does for whole frames).
// The .kgeo keeps the one central ray per pixel.
// The disk silhouette in bundle mode: pixels whose four-neighbourhood
// disagrees about whether the disk is there (as the phase-1 resampling chose).
static std::vector<uint32_t> bundle_edge_pixels(const std::vector<GeoPixel>& geo, int W, int H) {
    std::vector<uint32_t> edge;
    for (int py = 0; py < H; ++py) for (int px = 0; px < W; ++px) {
        const bool here = geo[size_t(py)*W + px].outcome == 1;
        bool differs = false;
        for (int k = 0; k < 4 && !differs; ++k) {
            static const int dxs[4] = {1,-1,0,0}, dys[4] = {0,0,1,-1};
            const int qx = px + dxs[k], qy = py + dys[k];
            if (qx < 0 || qy < 0 || qx >= W || qy >= H) continue;
            differs = (geo[size_t(qy)*W + qx].outcome == 1) != here;
        }
        if (differs) edge.push_back(uint32_t(py*W + px));
    }
    return edge;
}

// Colours of `pixels` traced again on a k x k grid of sub-pixel offsets, each
// sub-ray (or sub-beam) shaded on its own, averaged in linear light.
static void resample_in_colour(std::vector<RGB>& image, const std::vector<uint32_t>& pixels, int k,
                               int W, int H, const FrameParams& fp, bool use_bundles,
                               RaySolverMode solver_mode, CoordinateChart chart, Integrator intg,
                               const IntegratorControls& ctl, double ox0, double oy0,
                               double M_bh, double Q_bh, double Lam, const ColorParams& cp,
                               const BackgroundImage& bg, const KGeoMeta& meta,
                               const BackgroundImage* bg_b) {
    LinearAccumulator acc(pixels.size(), cp.gamma);
    for (int j = 0; j < k; ++j) for (int i = 0; i < k; ++i) {
        const double ox = ox0 + (i + 0.5) / k - 0.5, oy = oy0 + (j + 0.5) / k - 0.5;
        const auto sub = trace_geodesics(W, H, fp, use_bundles, solver_mode, chart, intg, ctl,
                                         ox, oy, M_bh, Q_bh, Lam, &cp, nullptr, false, &pixels);
        const auto rgb = colorize_buffer(sub, int(sub.size()), 1, cp, bg, M_bh, fp.a, meta.r_isco,
                                         meta.r_disk_in, meta.r_disk_out, false, bg_b);
        for (size_t n = 0; n < pixels.size(); ++n) acc.add(n, rgb[n]);
    }
    for (size_t n = 0; n < pixels.size(); ++n) image[pixels[n]] = acc.mean(n, k * k);
}

// --radiance: the same resampling, averaging light samples instead of colours.
static void resample_in_light(std::vector<LightSample>& light, const std::vector<uint32_t>& pixels,
                              int k, int W, int H, const FrameParams& fp, bool use_bundles,
                              RaySolverMode solver_mode, CoordinateChart chart, Integrator intg,
                              const IntegratorControls& ctl, double ox0, double oy0,
                              double M_bh, double Q_bh, double Lam, const ColorParams& cp,
                              const BackgroundImage& bg, const KGeoMeta& meta,
                              const BackgroundImage* bg_b) {
    std::vector<LightSample> acc(pixels.size());
    for (int j = 0; j < k; ++j) for (int i = 0; i < k; ++i) {
        const double ox = ox0 + (i + 0.5) / k - 0.5, oy = oy0 + (j + 0.5) / k - 0.5;
        const auto sub = trace_geodesics(W, H, fp, use_bundles, solver_mode, chart, intg, ctl,
                                         ox, oy, M_bh, Q_bh, Lam, &cp, nullptr, false, &pixels);
        const auto l = colorize_light(sub, int(sub.size()), 1, cp, bg, M_bh, fp.a, meta.r_isco,
                                      meta.r_disk_in, meta.r_disk_out, bg_b);
        for (size_t n = 0; n < pixels.size(); ++n) acc[n].add(l[n], 1.0 / (k * k));
    }
    for (size_t n = 0; n < pixels.size(); ++n) light[pixels[n]] = acc[n];
}

// With --radiance, light_out (if given) receives the frame's light samples,
// for --camera-spp and the reference to average.
static std::vector<RGB> colorize_and_refine(
    const std::vector<GeoPixel>& geo, int W, int H, const FrameParams& fp, bool use_bundles,
    RaySolverMode solver_mode, CoordinateChart chart, Integrator intg,
    const IntegratorControls& ctl, double ox0, double oy0,
    double M_bh, double Q_bh, double Lam, const ColorParams& cp, const BackgroundImage& bg,
    const KGeoMeta& meta, bool debug_elliptic, const BackgroundImage* bg_b,
    std::vector<LightSample>* light_out = nullptr)
{
#ifdef KT_USE_KOKKOS
    if (ctl.kokkos_rays && (use_bundles || cp.ring_refine > 1) && !debug_elliptic && !cp.ring_order_view) {
        auto refine = [&](const kt::KsShading& shader, const kt::SkyTexture& texture,
                          std::vector<RGB>& image) {
            const Camera camera(fp.r_obs,fp.theta,fp.phi,fp.fov,W,H);
            const KNdSMetric metric(M_bh,fp.a,Q_bh,Lam,fp.disk_sense);
            const KndsFrameSetup setup{camera,metric,meta.r_disk_in,meta.r_disk_out,
                camera.r_obs*1.05,ctl,ox0,oy0,&cp,false};
            // Preserve CPU precedence where the two boundary sets overlap.
            if (use_bundles && cp.bundle_filter && cp.bundle_edge_grid > 1)
                kt::refine_boundaries(bundle_edge_pixels(geo,W,H),setup,chart,solver_mode,intg,
                    true,shader,texture,cp.bundle_edge_grid,false,image,light_out);
            if (cp.ring_refine > 1)
                kt::refine_boundaries(ring_boundary_pixels(geo,W,H),setup,chart,solver_mode,intg,
                    use_bundles,shader,texture,cp.ring_refine,true,image,light_out);
        };
        return kt::colorize_ks(geo,W,H,cp,bg,meta,light_out,nullptr,use_bundles,refine);
    }
    if (ctl.kokkos_rays && !debug_elliptic && !cp.ring_order_view && !use_bundles &&
        cp.ring_refine <= 1)
        return kt::colorize_ks(geo, W, H, cp, bg, meta, light_out,
            fp.spacetime == Spacetime::DNEG_WORMHOLE ? bg_b : nullptr);
#endif
    if (cp.radiance && !debug_elliptic && !cp.ring_order_view && !cp.ring_tint) {
        std::vector<LightSample> light = colorize_light(geo, W, H, cp, bg, M_bh, fp.a, meta.r_isco,
                                                        meta.r_disk_in, meta.r_disk_out, bg_b);
        if (use_bundles && cp.bundle_filter && cp.bundle_edge_grid > 1 && !cp.bundle_edge_geometry) {
            const auto edge = bundle_edge_pixels(geo, W, H);
            if (!edge.empty())
                resample_in_light(light, edge, cp.bundle_edge_grid, W, H, fp, use_bundles, solver_mode,
                                  chart, intg, ctl, ox0, oy0, M_bh, Q_bh, Lam, cp, bg, meta, bg_b);
        }
        if (cp.ring_refine > 1) {
            const auto pixels = ring_boundary_pixels(geo, W, H);
            if (!pixels.empty())
                resample_in_light(light, pixels, cp.ring_refine, W, H, fp, use_bundles, solver_mode,
                                  chart, intg, ctl, ox0, oy0, M_bh, Q_bh, Lam, cp, bg, meta, bg_b);
        }
        std::vector<RGB> image(light.size());
        for (size_t i = 0; i < light.size(); ++i) image[i] = display_light(light[i], cp);
        if (light_out) *light_out = std::move(light);
        return image;
    }
    std::vector<RGB> image = colorize_buffer(geo, W, H, cp, bg, M_bh, fp.a, meta.r_isco,
                                             meta.r_disk_in, meta.r_disk_out, debug_elliptic, bg_b);
    // Bundle edge resampling (DNGR A.3.1), colour by colour (E2b).
    if (use_bundles && cp.bundle_filter && cp.bundle_edge_grid > 1 && !cp.bundle_edge_geometry
        && !debug_elliptic && !cp.ring_order_view) {
        const auto edge = bundle_edge_pixels(geo, W, H);
        std::cerr << "Edge resampling: " << edge.size() << " pixels ("
                  << std::fixed << std::setprecision(2) << 100.0 * double(edge.size()) / double(W*H)
                  << "% of frame), " << cp.bundle_edge_grid << "x" << cp.bundle_edge_grid
                  << " beams each, shaded one by one\n";
        if (!edge.empty())
            resample_in_colour(image, edge, cp.bundle_edge_grid, W, H, fp, use_bundles, solver_mode,
                               chart, intg, ctl, ox0, oy0, M_bh, Q_bh, Lam, cp, bg, meta, bg_b);
    }
    const int k = cp.ring_refine;
    if (k <= 1 || debug_elliptic || cp.ring_order_view) return image;
    const std::vector<uint32_t> pixels = ring_boundary_pixels(geo, W, H);
    std::cerr << "Ring refinement: " << pixels.size() << " pixels ("
              << std::fixed << std::setprecision(2) << 100.0 * double(pixels.size()) / double(W*H)
              << "% of frame), " << k << "x" << k << " rays each\n";
    if (pixels.empty()) return image;
    resample_in_colour(image, pixels, k, W, H, fp, use_bundles, solver_mode, chart, intg, ctl,
                       ox0, oy0, M_bh, Q_bh, Lam, cp, bg, meta, bg_b);
    return image;
}

#if defined(USE_METAL)
// --gpu-geometry: the shader's write_geo fills these words of a GeoPixel.
static_assert(offsetof(GeoPixel, r) == 4 && offsetof(GeoPixel, redshift) == 8 &&
              offsetof(GeoPixel, magnif) == 12 && offsetof(GeoPixel, phi_disk) == 16 &&
              offsetof(GeoPixel, theta_esc) == 20 && offsetof(GeoPixel, phi_esc) == 24 &&
              offsetof(GeoPixel, fp_dr_a) == 28 && offsetof(GeoPixel, coverage) == 44 &&
              offsetof(GeoPixel, sky_dth_a) == 48 && offsetof(GeoPixel, second_r) == 64 &&
              offsetof(GeoPixel, second_hit) == 76,
              "GeoPixel layout differs from write_geo in tracer.metal");

// --ring-refine on Metal. The ring-order view gives the outcome and order of
// every pixel as exact flat colours (one extra frame); the boundary is found
// as on the CPU, and those pixels only are traced again at each of the k x k
// sub-pixel offsets, then averaged in linear light.
static void metal_refine_rings(std::vector<RGB>& image, const KNdSParams_C& kpc,
                               const CameraParams_C& cpc, int k, int W, int H,
                               const uint8_t* bg_ptr, int bg_w, int bg_h,
                               const std::vector<float>& cells, const ColorParams& cp,
                               std::vector<LightSample>* frame_light, const float* bg_light) {
    CameraParams_C view = cpc;
    view.ring_order_view = 1;
    view.ring_tint = 0;
    const auto flat = metal_render(kpc, view, nullptr, 0, 0, cells);
    // The view's flat colours (colorize.hpp / disk_color_abgr), packed as ABGR.
    auto abgr = [](uint32_t r, uint32_t g, uint32_t b) { return (b << 16) | (g << 8) | r; };
    const uint32_t order_code[4] = {abgr(235, 140, 40), abgr(40, 200, 235),
                                    abgr(230, 60, 200), abgr(255, 255, 255)};
    std::vector<int> key(flat.size());
    for (size_t i = 0; i < flat.size(); ++i) {
        const uint32_t c = flat[i] & 0x00FFFFFFu;
        key[i] = c == 0 ? 2 : 0;                     // horizon black, else sky
        for (int n = 0; n < 4; ++n) if (c == order_code[n]) key[i] = 4 + n;
    }
    const auto pixels = ring_boundary_from_keys(key, W, H);
    std::cerr << "Ring refinement (Metal): " << pixels.size() << " pixels ("
              << std::fixed << std::setprecision(2) << 100.0 * double(pixels.size()) / double(W*H)
              << "% of frame), " << k << "x" << k << " rays each\n";
    if (pixels.empty()) return;
    if (frame_light) {   // --radiance: average the sub-rays' light, display once
        std::vector<LightSample> acc(pixels.size());
        std::vector<float> l;
        for (int j = 0; j < k; ++j) for (int i = 0; i < k; ++i) {
            CameraParams_C sub = cpc;
            sub.pixel_offset_x = cpc.pixel_offset_x + float((i + 0.5) / k - 0.5);
            sub.pixel_offset_y = cpc.pixel_offset_y + float((j + 0.5) / k - 0.5);
            metal_render_pixels(kpc, sub, pixels, bg_ptr, bg_w, bg_h, cells, &l, bg_light);
            for (size_t n = 0; n < pixels.size(); ++n) {
                LightSample s;
                s.disk = {l[6*n], l[6*n + 1], l[6*n + 2]};
                s.sky[0] = l[6*n + 3]; s.sky[1] = l[6*n + 4]; s.sky[2] = l[6*n + 5];
                acc[n].add(s, 1.0 / (k * k));
            }
        }
        for (size_t n = 0; n < pixels.size(); ++n) {
            (*frame_light)[pixels[n]] = acc[n];
            image[pixels[n]] = display_light(acc[n], cp);
        }
        return;
    }
    LinearAccumulator acc(pixels.size(), cpc.gamma);
    for (int j = 0; j < k; ++j) for (int i = 0; i < k; ++i) {
        CameraParams_C sub = cpc;
        sub.pixel_offset_x = cpc.pixel_offset_x + float((i + 0.5) / k - 0.5);
        sub.pixel_offset_y = cpc.pixel_offset_y + float((j + 0.5) / k - 0.5);
        const auto px32 = metal_render_pixels(kpc, sub, pixels, bg_ptr, bg_w, bg_h, cells, nullptr, bg_light);
        for (size_t n = 0; n < pixels.size(); ++n)
            acc.add(n, {uint8_t(px32[n]), uint8_t(px32[n] >> 8), uint8_t(px32[n] >> 16)});
    }
    for (size_t n = 0; n < pixels.size(); ++n) image[pixels[n]] = acc.mean(n, k * k);
}
#endif

// ── Full render (trace + colorize, for animation / single frame) ──
static const char* ray_backend_label(const IntegratorControls& ctl) {
#ifdef KT_USE_KOKKOS
    if (ctl.kokkos_rays) {
        const char* space = Kokkos::DefaultExecutionSpace::name();
        if (std::strcmp(space, "Cuda") == 0) return "gpu-cuda-kokkos";
        if (std::strcmp(space, "OpenMP") == 0) return "cpu-kokkos-openmp";
        if (std::strcmp(space, "Serial") == 0) return "cpu-kokkos-serial";
        return "kokkos";
    }
#else
    (void)ctl;
#endif
    return "cpu";
}

static thread_local const char* last_render_backend = "cpu";

// Output buffers and the optional second sky are borrowed for this call.
struct RenderOptions {
    bool use_bundles = false;
    RaySolverMode solver_mode = RaySolverMode::STANDARD;
    CoordinateChart chart = CoordinateChart::KS;
    Integrator intg = Integrator::RK4_DOUBLING;
    IntegratorControls ctl = {};
    int camera_spp = 1;
    double M_bh = 1.0;
    double Q_bh = 0.0;
    double Lam = 0.0;
    IntersectionMode intersection_mode = IntersectionMode::HERMITE;
    int metal_kernel_mode = 0;
    bool gpu_fp64 = false;
    bool elliptic_fallback_black = false;
    bool anti_fireflies = false;
    ColorParams cp = {};
    std::vector<GeoPixel>* geo_out = nullptr;
    KGeoMeta* geo_meta_out = nullptr;   // what geo_out was traced with, for a .kgeo
    double beam = 0.0;                  // --beam: FWHM at the hole's distance, units of length; needs radiance
    bool debug_elliptic = false;
    double pixel_offset_x = 0.0;
    double pixel_offset_y = 0.0;
    const BackgroundImage* bg_b = nullptr;
    std::vector<LightSample>* light_out = nullptr;
};

static std::vector<RGB> render_image(int W, int H, const FrameParams& fp,
                                     const BackgroundImage& bg, const RenderOptions& options)
{
    const auto& use_bundles = options.use_bundles;
    const auto& solver_mode = options.solver_mode;
    const auto& chart = options.chart;
    const auto& intg = options.intg;
    const auto& ctl = options.ctl;
    const auto& camera_spp = options.camera_spp;
    const auto& M_bh = options.M_bh;
    const auto& Q_bh = options.Q_bh;
    const auto& Lam = options.Lam;
    const auto& intersection_mode = options.intersection_mode;
    const auto& metal_kernel_mode = options.metal_kernel_mode;
    const auto& gpu_fp64 = options.gpu_fp64;
    const auto& elliptic_fallback_black = options.elliptic_fallback_black;
    const auto& anti_fireflies = options.anti_fireflies;
    ColorParams cp = options.cp;
    cp.disk_time = fp.disk_time;
    const auto& geo_out = options.geo_out;
    const auto& debug_elliptic = options.debug_elliptic;
    const auto& pixel_offset_x = options.pixel_offset_x;
    const auto& pixel_offset_y = options.pixel_offset_y;
    const auto& bg_b = options.bg_b;
    const auto& light_out = options.light_out;
    last_render_backend = ray_backend_label(ctl);
    if (options.beam > 0.0) {
        auto sharp = options;
        std::vector<LightSample> light;
        sharp.beam = 0.0;
        sharp.light_out = &light;
        auto image = render_image(W, H, fp, bg, sharp);
        if (light.size() != image.size()) return image;   // a diagnostic view: no light
        blur_light(light, W, H, options.beam / fp.r_obs * std::max(1, W - 1) / (fp.fov * M_PI / 180.0));
        for (size_t i = 0; i < image.size(); ++i) image[i] = display_light(light[i], cp);
        if (light_out) *light_out = std::move(light);
        return image;
    }
    if (camera_spp > 1) {
        static std::atomic<bool> warned_geo_with_multisample{false};
        if (geo_out && !warned_geo_with_multisample.exchange(true, std::memory_order_relaxed)) {
            std::cerr << "Info: camera-spp>1 uses jittered multi-pass sampling and disables .kgeo export for this frame.\n";
        }

        const auto build_offsets = [](int spp) {
            std::vector<std::pair<double, double>> offsets;
            if (spp <= 1) {
                offsets.emplace_back(0.0, 0.0);
                return offsets;
            }
            if (spp == 2) {
                // Python KerrTrace "meridian_supersample"-style horizontal offsets.
                offsets.emplace_back(-0.35, 0.0);
                offsets.emplace_back(+0.35, 0.0);
                return offsets;
            }
            if ((spp % 2) == 1) offsets.emplace_back(0.0, 0.0);
            const std::pair<double, double> pair_seed[] = {
                {0.35, 0.00},
                {0.00, 0.35},
                {0.25, 0.25},
                {0.45, 0.20},
                {0.20, 0.45},
                {0.40, 0.00},
                {0.00, 0.40}
            };
            for (const auto& p : pair_seed) {
                if ((int)offsets.size() + 2 > spp) break;
                offsets.emplace_back(+p.first, +p.second);
                offsets.emplace_back(-p.first, -p.second);
            }
            if ((int)offsets.size() < spp) {
                constexpr double golden = 2.39996322972865332; // golden angle
                int n = 0;
                while ((int)offsets.size() < spp) {
                    const double r = 0.49 * std::sqrt((double)(n + 1) / (double)(spp + 1));
                    const double a = golden * (double)(n + 1);
                    const double x = r * std::cos(a);
                    const double y = r * std::sin(a);
                    offsets.emplace_back(x, y);
                    if ((int)offsets.size() < spp) offsets.emplace_back(-x, -y);
                    ++n;
                }
            }
            offsets.resize((size_t)spp);
            return offsets;
        };

        const auto to_linear = [](double c, double gamma) {
            const double x = clamp(c, 0.0, 1.0);
            return std::pow(x, gamma);
        };
        const auto to_display = [](double l, double gamma) {
            const double x = clamp(l, 0.0, 1.0);
            return std::pow(x, 1.0 / gamma);
        };

        auto subpixel = [&](const std::pair<double, double>& off, std::vector<LightSample>* light) {
            auto pass = options;
            pass.camera_spp = 1;
            pass.geo_out = nullptr;
            pass.light_out = light;
            pass.pixel_offset_x += off.first;
            pass.pixel_offset_y += off.second;
            return render_image(W, H, fp, bg, pass);
        };
        const auto offsets = build_offsets(camera_spp);
        const double gamma_eff = std::max(cp.gamma, 1e-6);
        if (cp.radiance) {
            // Average light, then display once.
            std::vector<LightSample> sum((size_t)W * (size_t)H), pass_light;
            for (const auto& off : offsets) {
                subpixel(off, &pass_light);
                if (pass_light.size() != sum.size()) break;   // a diagnostic view: no light
                for (size_t i = 0; i < sum.size(); ++i) sum[i].add(pass_light[i], 1.0 / offsets.size());
            }
            if (pass_light.size() == sum.size()) {
                std::vector<RGB> out(sum.size());
                for (size_t i = 0; i < sum.size(); ++i) out[i] = display_light(sum[i], cp);
                if (light_out) *light_out = std::move(sum);
                return out;
            }
        }
        auto accum = kt::host_scratch<double>("Supersample RGB", size_t(W) * size_t(H) * 3);
        const char* first_backend = nullptr;
        bool mixed_backends = false;
        for (size_t sidx = 0; sidx < offsets.size(); ++sidx) {
            const auto& off = offsets[sidx];
            auto pass = subpixel(off, nullptr);
            if (!first_backend) first_backend = last_render_backend;
            else mixed_backends = mixed_backends || std::strcmp(first_backend, last_render_backend) != 0;
            for (int i = 0; i < W * H; ++i) {
                const size_t j = (size_t)i * 3ull;
                accum[j + 0] += to_linear((double)pass[i].r / 255.0, gamma_eff);
                accum[j + 1] += to_linear((double)pass[i].g / 255.0, gamma_eff);
                accum[j + 2] += to_linear((double)pass[i].b / 255.0, gamma_eff);
            }
        }
        const double inv_n = 1.0 / (double)offsets.size();
        std::vector<RGB> out(W * H, {0, 0, 0});
        for (int i = 0; i < W * H; ++i) {
            const size_t j = (size_t)i * 3ull;
            out[i].r = (uint8_t)std::lround(255.0 * to_display(accum[j + 0] * inv_n, gamma_eff));
            out[i].g = (uint8_t)std::lround(255.0 * to_display(accum[j + 1] * inv_n, gamma_eff));
            out[i].b = (uint8_t)std::lround(255.0 * to_display(accum[j + 2] * inv_n, gamma_eff));
        }
        last_render_backend = mixed_backends ? "mixed" : first_backend;
        return out;
    }

    const BackendRequest backend_rq{fp.spacetime, chart, solver_mode, intg, use_bundles,
                                    Q_bh, Lam, gpu_fp64, geo_out != nullptr, fp.camera_moves(), fp.wh_teo,
                                    fp.camera_roll != 0};
    const bool wormhole_on_metal = !ctl.kokkos_rays && metal_wormhole(backend_rq);
    if (fp.spacetime==Spacetime::DNEG_WORMHOLE &&
        (fp.wh_disks[0].enabled || fp.wh_disks[1].enabled || fp.camera_moves())) {
        if (ctl.kokkos_rays || geo_out)
            throw std::invalid_argument("Wormhole disks and a moving camera require CPU rendering without geometry export");
        if (!wormhole_on_metal)
            return render_wormhole_disks(W,H,fp,ctl,pixel_offset_x,pixel_offset_y,bg,bg_b,cp,light_out);
    }
#if defined(USE_METAL)
    if (wormhole_on_metal) {
        try {
            auto image = render_wormhole_disks(W,H,fp,ctl,pixel_offset_x,pixel_offset_y,bg,bg_b,cp,light_out,true);
            last_render_backend = "gpu-metal";
            return image;
        } catch (const std::exception& error) {
            std::cerr << "Info: Metal failed (" << error.what() << "); using CPU.\n";
            return render_wormhole_disks(W,H,fp,ctl,pixel_offset_x,pixel_offset_y,bg,bg_b,cp,light_out);
        }
    }
#endif
    (void)metal_kernel_mode;
    (void)intersection_mode;
    (void)gpu_fp64;
    (void)elliptic_fallback_black;
    (void)anti_fireflies;
#if defined(USE_METAL)
    const MetalPlan plan = plan_metal(backend_rq, cp);
    const CoordinateChart chart_gpu = plan.chart;
    const bool ks_chart_supported = plan.ks_chart_supported;
    const bool gpu_chart_ok = plan.chart_ok;
    const RaySolverMode gpu_solver_mode = plan.solver;
    const bool solver_gpu_supported = plan.solver_supported;
    const bool base_can_use_gpu = plan.base_can_use_gpu;
    const bool metal_fp64_supported = false; // Current Metal kernel path is FP32 only.
    const bool alpha_composite_cpu_only = kt::disk_translucent(cp);
    const char* cpu_reason = plan.cpu_reason;
    const bool can_use_gpu = plan.can_use_gpu;
    const bool gpu_geometry = plan.gpu_geometry;
    if (gpu_geometry) {
        static std::atomic<bool> warned_gpu_geometry{false};
        if (!warned_gpu_geometry.exchange(true, std::memory_order_relaxed))
            std::cerr << "Info: --gpu-geometry: Metal traces the rays in FP32, the CPU colours"
                         " and exports them.\n";
    } else if (cpu_reason) {
        std::cerr << "Info: Metal using CPU: " << cpu_reason << ".\n";
    }

    if (alpha_composite_cpu_only) {
        static std::atomic<bool> warned_alpha_composite_cpu{false};
        if (!warned_alpha_composite_cpu.exchange(true, std::memory_order_relaxed)) {
            std::cerr << "Info: a translucent disk (--disk-opacity, --disk-edge) needs true alpha compositing behind the disk; "
                         "using CPU path for parity.\n";
        }
    }

    if (can_use_gpu || gpu_geometry) {
        KNdSMetric g(M_bh, fp.a, Q_bh, Lam, fp.disk_sense);
        const double r_isco = g.r_isco();
        const double flux_ref = disk_flux_reference(r_isco, fp.disk_out,
                                                       disk_orbit_spin(fp.a, cp.disk_sense), cp);
        const Camera cam = frame_camera(fp, g, W, H);
        // --radiance on the GPU: the shader also writes each pixel's light.
        const bool radiance_on = cp.radiance && !cp.ring_order_view && !cp.ring_tint && !gpu_geometry;
        KNdSParams_C kpc{(float)M_bh,(float)fp.a,(float)Q_bh,(float)Lam,
                         (float)g.r_horizon(),(float)r_isco,(float)fp.disk_out};
        CameraParams_C cpc{(float)cam.r_obs,(float)cam.theta_obs,(float)cam.phi_obs,(float)cam.fov_h,
                           W,H,(chart_gpu==CoordinateChart::KS)?1:0,metal_solver_mode_code(gpu_solver_mode),
                           (intg==Integrator::DOPRI5)?1:0,
                           use_bundles ? 1 : 0,
                           metal_kernel_mode_code(static_cast<MetalKernelMode>(metal_kernel_mode)),
                           intersection_mode_code(intersection_mode),
                           elliptic_fallback_black ? 1 : 0,
                           anti_fireflies ? 1 : 0,
                           std::max(1, ctl.max_steps),
                           (float)std::max(ctl.step_init, 1e-6),
                           (float)std::max(ctl.tol, 1e-9),
                           (float)pixel_offset_x,
                           (float)pixel_offset_y,
                           (float)cp.exposure,
                           (float)cp.gamma,
                           (float)cp.disk_brightness,
                           (float)cp.disk_opacity,
                           static_cast<int>(cp.palette),
                           static_cast<int>(cp.radial_profile),
                           (float)cp.interstellar_omega0,
                           (float)cp.interstellar_p,
                           (float)cp.interstellar_inner_falloff_scale,
                           (float)cp.interstellar_band_strength,
                           (float)cp.interstellar_band_frequency,
                           (float)cp.interstellar_band_warp,
                           (float)cp.interstellar_turbulence_strength,
                           (float)cp.interstellar_hdr_intensity,
                           (float)cp.interstellar_softness_in_scale,
                           (float)cp.interstellar_softness_out_scale,
                           (float)cp.interstellar_edge_transparency,
                           (float)cp.interstellar_outer_r,
                           (float)cp.interstellar_outer_g,
                           (float)cp.interstellar_outer_b,
                           (float)cp.interstellar_time,
                           cp.page_thorne_gaussian_taper ? 1 : 0,
                           (float)cp.page_thorne_taper_sigma_scale,
                           (float)flux_ref,
                           (float)cp.inner_emission_floor,
                           (float)cp.inner_emission_floor_width,
                           cp.doppler_enabled ? 1 : 0,
                           cp.radial_term_zero_torque ? 1 : 0,
                           cp.radial_term_r3_decay ? 1 : 0,
                           cp.radial_term_relativistic ? 1 : 0,
                           cp.radial_term_b_denom ? 1 : 0,
                           cp.interstellar_inner_glow ? 1 : 0,
                           cp.interstellar_physical_profile ? 1 : 0,
                           (float)cp.temp_scale, (float)cp.doppler_exp,
                           cp.temp_redshift_clamp ? 1 : 0, (float)cp.temp_redshift_floor,
                           (float)g.static_observer_ut(cam.r_obs, cam.theta_obs),
                           (float)cp.interstellar_inner_taper_scale,
                           (float)cp.temp_exponent,
                           (float)cp.interstellar_ramp_exponent,
                           cp.ring_order_view ? 1 : 0,
                           cp.ring_tint ? 1 : 0,
                           bg.mirror ? 1 : 0,
                           cp.disk_rings, cp.disk_sectors,
                           (float)cp.disk_sigma, (float)cp.disk_hue_offset,
                           (float)cp.nasa_gain,
                           fp.disk_sense,
                           radiance_on ? 1 : 0,
                           bg.hdr ? 1 : 0,
                           (float)bg.sky_exposure,
                           gpu_geometry ? 1 : 0,
                           kt::disk_layer_count(cp),
                           (float)cp.disk_edge,
                           (float)cam.velocity[0], (float)cam.velocity[1], (float)cam.velocity[2], 1.0f};
        const uint8_t* bg_ptr = bg.px.empty() ? nullptr : bg.px.data();
        const int bg_w = bg.px.empty() ? 0 : bg.w;
        const int bg_h = bg.px.empty() ? 0 : bg.h;
        try {
            const std::vector<float> cells = cp.palette == DiskPalette::STRATIFIED
                ? stratified_cell_table(cp) : std::vector<float>{};
            std::vector<float> light;
            const float* bg_light = bg.hdr && !bg.light.empty() ? bg.light.data() : nullptr;
            if (gpu_geometry) {
                std::vector<uint32_t> words;
                metal_render(kpc, cpc, bg_ptr, bg_w, bg_h, cells, nullptr, bg_light, &words);
                static_assert(sizeof(GeoPixel) == 20 * sizeof(uint32_t), "GeoPixel is 20 shader words");
                if (words.size() != size_t(W) * size_t(H) * 20)
                    throw std::runtime_error("Metal returned an incomplete geometry buffer");
                std::vector<GeoPixel> geo(size_t(W) * size_t(H));
                std::memcpy(geo.data(), words.data(), words.size() * sizeof(uint32_t));
                apply_camera_doppler(geo, cam, W, pixel_offset_x, pixel_offset_y);
                const KGeoMeta meta{(uint32_t)W, (uint32_t)H, M_bh, fp.a, Q_bh, Lam,
                                    r_isco, r_isco, fp.disk_out, fp.theta, fp.phi, fp.r_obs};
                auto image = colorize_and_refine(geo, W, H, fp, use_bundles, solver_mode, chart,
                                                 intg, ctl, pixel_offset_x, pixel_offset_y,
                                                 M_bh, Q_bh, Lam, cp, bg, meta, debug_elliptic,
                                                 bg_b, light_out);
                if (options.geo_meta_out) *options.geo_meta_out = meta;
                if (geo_out) *geo_out = std::move(geo);
                last_render_backend = "gpu-metal-geo";
                return image;
            }
            auto px32 = metal_render(kpc, cpc, bg_ptr, bg_w, bg_h, cells,
                                     radiance_on ? &light : nullptr, bg_light);
            if (px32.size() != size_t(W)*size_t(H))
                throw std::runtime_error("Metal returned an incomplete pixel buffer");
            std::vector<RGB> image(px32.size());
            for (size_t i=0; i<image.size(); ++i)
                image[i] = {uint8_t(px32[i]), uint8_t(px32[i] >> 8), uint8_t(px32[i] >> 16)};
            // --radiance: one sample per pixel is already the colour above; the
            // light is kept for whatever averages next (refinement, --camera-spp).
            std::vector<LightSample> frame_light;
            if (radiance_on && light.size() == px32.size() * 6) {
                frame_light.resize(px32.size());
                for (size_t i = 0; i < px32.size(); ++i) {
                    frame_light[i].disk = {light[6*i], light[6*i + 1], light[6*i + 2]};
                    for (int c = 0; c < 3; ++c) frame_light[i].sky[c] = light[6*i + 3 + c];
                }
            }
            if (cp.ring_refine > 1 && !cp.ring_order_view)
                metal_refine_rings(image, kpc, cpc, cp.ring_refine, W, H, bg_ptr, bg_w, bg_h, cells,
                                   cp, frame_light.empty() ? nullptr : &frame_light, bg_light);
            if (light_out && !frame_light.empty()) *light_out = std::move(frame_light);
            last_render_backend = "gpu-metal";
            return image;
        } catch (const std::exception& error) {
            std::cerr << "Info: Metal failed (" << error.what() << "); using CPU.\n";
        }
    }

    static std::atomic<bool> warned_metal_fallback{false};
    static std::atomic<bool> warned_metal_fp64_fallback{false};
    if (!warned_metal_fallback.exchange(true, std::memory_order_relaxed)) {
        if (gpu_fp64 && base_can_use_gpu && !metal_fp64_supported) {
            if (!warned_metal_fp64_fallback.exchange(true, std::memory_order_relaxed)) {
                std::cerr << "Info: --gpu-fp64 requested, but Metal GPU integration currently runs in FP32;"
                          << " using CPU fallback (double precision).\n";
            }
        } else if (use_bundles && !gpu_chart_ok && chart_gpu == CoordinateChart::KS)
            std::cerr << "Info: Metal ray bundles on KS currently support Lambda=0 only; using CPU fallback for --bundles.\n";
        else if (use_bundles && gpu_solver_mode != RaySolverMode::STANDARD)
            std::cerr << "Info: Metal ray bundles currently support standard solver only; using CPU fallback for --bundles.\n";
        else if (use_bundles)
            std::cerr << "Info: Metal ray bundles fallback to CPU for this configuration.\n";
        else if (gpu_solver_mode == RaySolverMode::STANDARD &&
                 (std::abs(Q_bh) > 1e-15 || std::abs(Lam) > 1e-15))
            std::cerr << "Info: Metal standard kernel currently supports Kerr only (Q=0, Lambda=0); using CPU fallback.\n";
        else if (!solver_gpu_supported)
            std::cerr << "Info: solver mode '" << solver_mode_name(gpu_solver_mode)
                      << "' on Metal is not available for this chart/metric; using CPU fallback.\n";
        else if (chart_gpu == CoordinateChart::KS && !ks_chart_supported)
            std::cerr << "Info: KS chart on GPU currently supports Lambda=0 only; using CPU fallback.\n";
        else
            std::cerr << "Info: Metal backend using CPU fallback.\n";
    }
    KGeoMeta meta;
    auto geo = trace_geodesics(W, H, fp, use_bundles, solver_mode, chart, intg, ctl,
                               pixel_offset_x, pixel_offset_y,
                               M_bh, Q_bh, Lam, &cp, &meta, debug_elliptic);
    auto image = colorize_and_refine(geo, W, H, fp, use_bundles, solver_mode, chart, intg, ctl,
                               pixel_offset_x, pixel_offset_y, M_bh, Q_bh, Lam, cp, bg,
                               meta, debug_elliptic, bg_b, light_out);
    if (options.geo_meta_out) *options.geo_meta_out = meta;
    if (geo_out) *geo_out = std::move(geo);
    return image;

#elif defined(USE_CUDA)
    static std::atomic<bool> warned_cuda_fp64_default{false};
    static std::atomic<bool> warned_cuda_fp64_strict{false};
    if (gpu_fp64) {
        if (!warned_cuda_fp64_strict.exchange(true, std::memory_order_relaxed)) {
            std::cerr << "Info: CUDA FP64 strict mode enabled (--gpu-fp64): "
                         "native double kernel + capability check.\n";
        }
    } else if (!warned_cuda_fp64_default.exchange(true, std::memory_order_relaxed)) {
        std::cerr << "Info: CUDA backend uses native double precision by default. "
                     "Use --gpu-fp64 for strict capability checking/reporting.\n";
    }
    const CudaPlan plan = plan_cuda(backend_rq, cp);
    const CoordinateChart chart_gpu = plan.chart;
    const bool gpu_metric_ok = plan.metric_ok;
    const bool ks_chart_supported = (std::abs(Lam) <= 1e-15);
    if (plan.cpu_reason) std::cerr << "Info: CUDA using CPU: " << plan.cpu_reason << ".\n";
    if (plan.can_use_gpu) {
        KNdSMetric g(M_bh, fp.a, Q_bh, Lam, fp.disk_sense);
        const double r_isco = g.r_isco();
        Camera cam(fp.r_obs, fp.theta, fp.phi, fp.fov, W, H);
        KNdSParams_CUDA metric{M_bh,fp.a,Q_bh,Lam,g.r_horizon(),r_isco,fp.disk_out,fp.disk_sense};
        CameraParams_CUDA camera{cam.r_obs,cam.theta_obs,cam.phi_obs,cam.fov_h,
            W,H,chart_gpu==CoordinateChart::KS?1:0,ctl.max_steps,
            intersection_mode_code(intersection_mode),ctl.step_init,ctl.tol,
            pixel_offset_x,pixel_offset_y};
        try {
            auto geo = cuda_trace(metric, camera, gpu_fp64);
            report_trace_failures(geo);
            auto image = colorize_buffer(geo,W,H,cp,bg,M_bh,fp.a,r_isco,r_isco,fp.disk_out,
                                         debug_elliptic,bg_b);
            if (options.geo_meta_out)
                *options.geo_meta_out = {(uint32_t)W, (uint32_t)H, M_bh, fp.a, Q_bh, Lam,
                                         r_isco, r_isco, fp.disk_out, fp.theta, fp.phi, fp.r_obs};
            if (geo_out) *geo_out = std::move(geo);
            last_render_backend = "gpu-cuda";
            return image;
        } catch (const std::exception& error) {
            std::cerr << "Info: CUDA failed (" << error.what() << "); using CPU.\n";
        }
    }

    static std::atomic<bool> warned_cuda_fallback{false};
    if (!warned_cuda_fallback.exchange(true, std::memory_order_relaxed)) {
        if (use_bundles)
            std::cerr << "Info: CUDA backend does not support ray bundles yet; using CPU fallback for --bundles.\n";
        else if (solver_mode != RaySolverMode::STANDARD)
            std::cerr << "Info: solver mode '" << solver_mode_name(solver_mode)
                      << "' on CUDA currently falls back to CPU.\n";
        else if (!gpu_metric_ok)
            std::cerr << "Info: CUDA standard kernel currently supports Kerr only (Q=0, Lambda=0); using CPU fallback.\n";
        else if (chart_gpu == CoordinateChart::KS && !ks_chart_supported)
            std::cerr << "Info: KS chart on GPU currently supports Lambda=0 only; using CPU fallback.\n";
        else
            std::cerr << "Info: CUDA backend using CPU fallback.\n";
    }
    KGeoMeta meta;
    auto geo = trace_geodesics(W, H, fp, use_bundles, solver_mode, chart, intg, ctl,
                               pixel_offset_x, pixel_offset_y,
                               M_bh, Q_bh, Lam, &cp, &meta, debug_elliptic);
    auto image = colorize_and_refine(geo, W, H, fp, use_bundles, solver_mode, chart, intg, ctl,
                               pixel_offset_x, pixel_offset_y, M_bh, Q_bh, Lam, cp, bg,
                               meta, debug_elliptic, bg_b, light_out);
    if (options.geo_meta_out) *options.geo_meta_out = meta;
    if (geo_out) *geo_out = std::move(geo);
    return image;

#else
    // CPU: two-phase
    KGeoMeta meta;
    auto geo = trace_geodesics(W, H, fp, use_bundles, solver_mode, chart, intg, ctl,
                               pixel_offset_x, pixel_offset_y,
                               M_bh, Q_bh, Lam, &cp, &meta, debug_elliptic);
    auto image = colorize_and_refine(geo, W, H, fp, use_bundles, solver_mode, chart, intg, ctl,
                               pixel_offset_x, pixel_offset_y, M_bh, Q_bh, Lam, cp, bg,
                               meta, debug_elliptic, bg_b, light_out);
    if (options.geo_meta_out) *options.geo_meta_out = meta;
    if (geo_out) *geo_out = std::move(geo);
    return image;
#endif
}

// Reference for filters (audit E2): the frame traced with one ray at each of
// n x n points on a regular grid inside every pixel, averaged in linear light
// as --camera-spp and --ring-refine average (gamma decoded, after the tone map:
// the palettes return tone-mapped colours, and the sky is a photograph that is
// never tone mapped, so a radiance average would need radiance from both).
[[maybe_unused]] static std::vector<RGB> render_reference_grid(int n, int W, int H, const FrameParams& fp,
                                              const BackgroundImage& bg, RenderOptions options) {
    const auto& cp = options.cp;
    auto sample = [&](int i, int j, std::vector<LightSample>* light) {
        options.pixel_offset_x = (i + 0.5) / n - 0.5;
        options.pixel_offset_y = (j + 0.5) / n - 0.5;
        options.light_out = light;
        return render_image(W, H, fp, bg, options);
    };
    if (cp.radiance) {   // the reference of the radiance pipeline averages light
        std::vector<LightSample> sum(size_t(W) * size_t(H)), l;
        for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
            sample(i, j, &l);
            for (size_t k = 0; k < sum.size() && k < l.size(); ++k) sum[k].add(l[k], 1.0 / (n * n));
        }
        std::vector<RGB> out(sum.size());
        for (size_t k = 0; k < sum.size(); ++k) out[k] = display_light(sum[k], cp);
        return out;
    }
    LinearAccumulator acc(size_t(W) * size_t(H), cp.gamma);
    for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
        const auto pass = sample(i, j, nullptr);
        for (size_t k = 0; k < pass.size(); ++k) acc.add(k, pass[k]);
    }
    std::vector<RGB> out(size_t(W) * size_t(H));
    for (size_t k = 0; k < out.size(); ++k) out[k] = acc.mean(k, n * n);
    return out;
}
