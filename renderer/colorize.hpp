#pragma once
// Phase 2: GeoPixel buffer to RGB image.
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.

#include "parallel.hpp"
#include "palettes.hpp"
#include "background.hpp"

// Each worker owns its output rows. Avoid launching a team for small tiles.
template<class ShadePixel>
static void colorize_pixels(int width, int height, ShadePixel shade) {
    if (height < 4 || size_t(width) * height < 4096) {
        for (int i = 0; i < width * height; ++i) shade(i);
        return;
    }
    parallel_rows(height, [&](int row) {
        const int end = (row + 1) * width;
        for (int i = row * width; i < end; ++i) shade(i);
    });
}

static std::vector<FootprintSample> make_footprint_pattern(int rings, double sigma) {
    std::vector<FootprintSample> pattern;
    const int n_rings = std::max(0, rings);
    const double sig = std::max(1e-3, sigma);
    pattern.push_back({0.0, 0.0, 1.0});
    for (int ring = 1; ring <= n_rings; ++ring) {
        const double rad = double(ring) / double(n_rings);
        const int n_pts = 6 * ring;                  // denser rings further out
        const double w = std::exp(-0.5 * (rad*rad) / (sig*sig));
        for (int k = 0; k < n_pts; ++k) {
            const double ang = 2.0 * M_PI * (double(k) + 0.5*double(ring % 2))
                             / double(n_pts);
            pattern.push_back({rad * std::cos(ang), rad * std::sin(ang), w});
        }
    }
    double tot = 0.0;
    for (const FootprintSample& fs : pattern) tot += fs.w;
    if (tot > 0.0) for (FootprintSample& fs : pattern) fs.w /= tot;
    return pattern;
}

// --ring-tint: a disk colour moved towards a hue per ring order (n = 1 icy
// blue, n >= 2 violet) at the same Rec. 709 luminance, so the brightness of
// the image is untouched and only the photon-ring images stand out. n = 0
// is returned as it is.
static KT_RAY_INLINE RGB ring_tint_colour(RGB c, int ring_order) {
    if (ring_order < 1) return c;
    const double tint1[3] = {0.55, 0.82, 1.00}, tint2[3] = {0.88, 0.55, 1.00};
    const double* t = (ring_order == 1) ? tint1 : tint2;
    const double lum = 0.2126*c.r + 0.7152*c.g + 0.0722*c.b;
    const double tl  = 0.2126*t[0] + 0.7152*t[1] + 0.0722*t[2];
    const double s = 0.85;   // how much of the hue is replaced
    auto mix = [&](uint8_t v, double tv) {
        return (uint8_t)kt::palette_clamp((1.0 - s)*v + s*tv*lum/tl + 0.5, 0.0, 255.0);
    };
    return {mix(c.r, t[0]), mix(c.g, t[1]), mix(c.b, t[2])};
}

static KT_RAY_INLINE double sky_linear(uint8_t v, double gamma) { return ::pow(v / 255.0, gamma); }

// The sky seen by a moving camera. A photograph has no spectrum: its light is taken
// as that of a black body at 6500 K, which a Doppler factor D turns into one at
// D x 6500 K, dimmer or brighter included. The gain is the ratio of the two Planck
// laws at the wavelengths of the three channels (610, 550 and 465 nm).
static KT_RAY_INLINE void sky_doppler_gain(double doppler, double* gain) {
    const double x[]{3.6287, 4.0246, 4.7602};   // hc/(lambda k 6500 K)
    for (int i=0;i<3;++i) gain[i] = doppler==1 ? 1 : ::expm1(x[i])/::expm1(x[i]/doppler);
}

// Phase 2: GeoPixel buffer → RGB image
// --white-hole: the light of a shadow pixel, a black body at white_hole_temp in
// the frame of the matter flowing out, seen at g * T with I ~ g^4 (bolometric);
// g from the tracers (renderer/white_hole.hpp). glow is the brightness at g = 2.
static KT_RAY_INLINE Light white_hole_light(double g, const ColorParams& cp) {
    if (!(g > 0.0)) return {0.0, 0.0, 0.0};
    const RGB c = blackbody(cp.white_hole_temp * g);
    const double I = kt::palette_max(0.0, cp.white_hole_glow) * ::pow(g / 2.0, 4.0);
    return {c.r / 255.0 * I, c.g / 255.0 * I, c.b / 255.0 * I};
}

static KT_RAY_INLINE RGB failure_color(uint8_t code) {
    return code == GEO_STEP_LIMIT ? RGB{255,0,255} : RGB{255,0,0};
}

static std::vector<RGB> colorize_buffer(
    const std::vector<GeoPixel>& geo, int W, int H,
    const ColorParams& cp,
    const BackgroundImage& bg,
    double M_bh, double a_bh, double r_isco,
    double r_disk_in, double r_disk_out,
    bool debug_elliptic = false,
    const BackgroundImage* bg_b = nullptr)  // Universe B background (wormhole)
{
    std::vector<RGB> image(size_t(W)*size_t(H), {0,0,0});
    const auto pixels = kt::host_view(geo.data(), geo.size());
    const auto rgb = kt::host_view(image.data(), image.size());
    // From here on the palettes need the spin only for the flux profile, and
    // there as the orbit sees it.
    a_bh = disk_orbit_spin(a_bh, cp.disk_sense);
    const double flux_ref = disk_flux_reference(r_isco, r_disk_out, a_bh, cp);

    if (debug_elliptic) {
        // Color by elliptic solver tag stored in _pad[0]:
        //   NONE(0)=green   INIT_SEPARABLE_CONSTS(1)=white   THETA_CROSSING_SOLVE(2)=cyan
        //   RADIAL_MAP_INIT(3)=red   DIRECT_RADIAL_INVALID(4)=yellow   DIRECT_OUTSIDE_DISK(5)=blue
        static const RGB debug_colors[] = {
            {  0, 220,   0},  // 0 NONE           = elliptic success  → green
            {255, 255, 255},  // 1 INIT_SEP_CONSTS                    → white
            {  0, 220, 220},  // 2 THETA_CROSSING                     → cyan
            {220,   0,   0},  // 3 RADIAL_MAP_INIT                    → red  (dominant)
            {220, 220,   0},  // 4 DIRECT_RADIAL_INVALID              → yellow
            { 60,  60, 220},  // 5 DIRECT_OUTSIDE_DISK                → blue
        };
        for (int i = 0; i < W*H; ++i) {
            const auto code = trace_status(pixels[i]);
            if (code >= GEO_STEP_LIMIT) { rgb[i] = failure_color(code); continue; }
            const uint8_t tag = pixels[i]._pad[0];
            rgb[i] = (tag < 6) ? debug_colors[tag] : RGB{128, 0, 128};
        }
        return image;
    }

    if (cp.ring_order_view) {
        // Disk pixels by ring order: 0 direct image = orange, 1 = cyan,
        // 2 = magenta, 3+ = white. Sky dark grey, horizon black.
        static const RGB order_colors[] = {
            {235, 140,  40}, { 40, 200, 235}, {230,  60, 200}, {255, 255, 255}};
        long counts[4] = {0, 0, 0, 0};
        for (int i = 0; i < W*H; ++i) {
            const GeoPixel& p = pixels[i];
            if (trace_status(p) >= GEO_STEP_LIMIT) { rgb[i] = failure_color(trace_status(p)); continue; }
            if (p.outcome == 1) {
                const int n = std::min<int>(p.ring_order, 3);
                rgb[i] = order_colors[n];
                ++counts[n];
            } else {
                rgb[i] = (p.outcome == 2) ? RGB{0, 0, 0} : RGB{28, 28, 34};
            }
        }
        std::cerr << "Ring orders (disk pixels): n=0 " << counts[0] << ", n=1 " << counts[1]
                  << ", n=2 " << counts[2] << ", n>=3 " << counts[3] << "\n";
        return image;
    }

    // For an escaping ray the footprint fields hold (dtheta, dphi) on the
    // celestial sphere, so the background can be averaged over the area the
    // pixel really sees instead of point-sampled at its centre.
    const auto pattern = cp.bundle_filter
        ? make_footprint_pattern(cp.bundle_filter_rings, cp.bundle_filter_sigma)
        : std::vector<FootprintSample>{};
    auto sample_sky = [&](const BackgroundImage& img, const GeoPixel& p) -> RGB {
        double gain[3];
        sky_doppler_gain(camera_doppler(p), gain);
        const bool has_fp =
            cp.bundle_filter &&
            (std::abs(p.sky_dth_a) + std::abs(p.sky_dph_a) +
             std::abs(p.sky_dth_b) + std::abs(p.sky_dph_b)) > 0.0f &&
            std::isfinite(p.sky_dth_a) && std::isfinite(p.sky_dph_a) &&
            std::isfinite(p.sky_dth_b) && std::isfinite(p.sky_dph_b);
        if (img.hdr) {   // an HDR sky is light: the disk's tone map, not a photo
            double l[3];
            if (!has_fp) img.sample_light(p.theta_esc, p.phi_esc, l);
            else img.sample_light_footprint(p.theta_esc, p.phi_esc, p.sky_dth_a, p.sky_dph_a,
                                            p.sky_dth_b, p.sky_dph_b,
                                            pattern, l);
            return light_to_display(Light{gain[0]*l[0], gain[1]*l[1], gain[2]*l[2]}, cp);
        }
        const RGB c = !has_fp ? img.sample(p.theta_esc, p.phi_esc)
            : img.sample_footprint(p.theta_esc, p.phi_esc, p.sky_dth_a, p.sky_dph_a,
                                   p.sky_dth_b, p.sky_dph_b, pattern);
        if (camera_doppler(p) == 1.0) return c;
        const double gam = std::max(cp.gamma, 1e-6);
        const auto shifted = [&](uint8_t v, double k) {
            return uint8_t(std::lround(255.0*std::pow(clamp(k*sky_linear(v, gam), 0.0, 1.0), 1.0/gam)));
        };
        return {shifted(c.r, gain[0]), shifted(c.g, gain[1]), shifted(c.b, gain[2])};
    };

    colorize_pixels(W, H, [&](int i) {
        const GeoPixel& p = pixels[i];
        if (trace_status(p) >= GEO_STEP_LIMIT) { rgb[i] = failure_color(trace_status(p)); return; }
        if (p.outcome == 1) {
            RGB disk_col{};
            // Evaluates the chosen palette at one point of the disk. Sampling the
            // footprint means calling this several times; the palettes are pure
            // functions of (r, phi) plus per-pixel scalars, so the filter lives
            // out here and none of them had to change.
            auto shade_at = [&](double rr, double pp, double red) -> RGB {
                return light_to_display(kt::palette_light(rr, pp, red, r_disk_in, r_disk_out,
                                                          M_bh, a_bh, r_isco, cp, flux_ref), cp);
            };

            const bool has_footprint =
                cp.bundle_filter &&
                (std::abs(p.fp_dr_a) + std::abs(p.fp_dr_b) +
                 std::abs(p.fp_dphi_a) + std::abs(p.fp_dphi_b)) > 0.0f &&
                std::isfinite(p.fp_dr_a) && std::isfinite(p.fp_dphi_a) &&
                std::isfinite(p.fp_dr_b) && std::isfinite(p.fp_dphi_b);

            if (!has_footprint) {
                disk_col = shade_at(p.r, p.phi_disk, p.redshift);
            } else {
                // Half the edge vectors: the footprint spans one pixel, so the
                // offsets from its centre reach half a pixel each way.
                const double ha_r = 0.5*double(p.fp_dr_a),  ha_p = 0.5*double(p.fp_dphi_a);
                const double hb_r = 0.5*double(p.fp_dr_b),  hb_p = 0.5*double(p.fp_dphi_b);
                double acc_r = 0.0, acc_g = 0.0, acc_b = 0.0;
                for (const FootprintSample& fs : pattern) {
                    const double rr = p.r        + fs.s*ha_r + fs.t*hb_r;
                    const double pp = p.phi_disk + fs.s*ha_p + fs.t*hb_p;
                    const RGB c = shade_at(rr, pp, p.redshift);
                    acc_r += fs.w * c.r; acc_g += fs.w * c.g; acc_b += fs.w * c.b;
                }
                disk_col = { (uint8_t)clamp(acc_r + 0.5, 0.0, 255.0),
                             (uint8_t)clamp(acc_g + 0.5, 0.0, 255.0),
                             (uint8_t)clamp(acc_b + 0.5, 0.0, 255.0) };
            }

            if (cp.ring_tint) disk_col = ring_tint_colour(disk_col, p.ring_order);

            const double cov = (cp.bundle_filter && std::isfinite(p.coverage))
                             ? clamp(double(p.coverage), 0.0, 1.0) : 1.0;
            const double alpha = kt::disk_alpha(p.r, r_disk_in, r_disk_out, cp) * cov;
            if (alpha >= 1.0 - 1e-9) {
                rgb[i] = disk_col;
            } else {
                RGB behind{0,0,0};
                const uint8_t behind_code = p._pad[1];
                if (behind_code == 0) {
                    if (!bg.px.empty()) behind = sample_sky(bg, p);
                } else if (behind_code == 3) {
                    const BackgroundImage& bgB = (bg_b && !bg_b->px.empty()) ? *bg_b : bg;
                    if (!bgB.px.empty()) behind = sample_sky(bgB, p);
                }
                const double ia = 1.0 - alpha;
                double br = behind.r, bgc = behind.g, bb = behind.b;
                if (p.second_hit) {
                    // The disk again behind the first hit (C4c): one more layer of
                    // the same opacity over what lies behind it.
                    RGB c2 = shade_at(p.second_r, p.second_phi, p.second_redshift);
                    if (cp.ring_tint) c2 = ring_tint_colour(c2, p.second_ring_order);
                    const double a2 = kt::disk_alpha(p.second_r, r_disk_in, r_disk_out, cp);
                    br  = a2 * c2.r + (1.0 - a2) * br;
                    bgc = a2 * c2.g + (1.0 - a2) * bgc;
                    bb  = a2 * c2.b + (1.0 - a2) * bb;
                }
                rgb[i] = {
                    (uint8_t)clamp(alpha * disk_col.r + ia * br, 0.0, 255.0),
                    (uint8_t)clamp(alpha * disk_col.g + ia * bgc, 0.0, 255.0),
                    (uint8_t)clamp(alpha * disk_col.b + ia * bb, 0.0, 255.0),
                };
            }
        } else if (p.outcome == 2 && cp.white_hole) {
            rgb[i] = light_to_display(white_hole_light(p.redshift, cp), cp);
        } else if (p.outcome == 3) {
            // Universe B — use secondary background if provided, else bg
            const BackgroundImage& bgB = (bg_b && !bg_b->px.empty()) ? *bg_b : bg;
            if (!bgB.px.empty())
                rgb[i] = sample_sky(bgB, p);
        } else if (p.outcome == 0 && !bg.px.empty())
            rgb[i] = sample_sky(bg, p);
    });
    return image;
}

// ── Radiance pipeline (--radiance, audit E2) ─────────────────
// A sample before display: the disk's light before the tone map (palette
// units, exposure not applied) and the sky's light in display-linear units
// ((value / 255)^gamma). The sky is a photograph, already display-referred,
// so it is never tone mapped; the two are kept apart until the end.
// Averaging and compositing work on these, so a pixel half on a bright ring
// and half on black keeps the ring's tone-mapped brightness instead of
// halving the tone-mapped colour.
struct LightSample {
    Light disk{0.0, 0.0, 0.0};
    double sky[3] = {0.0, 0.0, 0.0};
    KT_RAY_INLINE void add(const LightSample& o, double w) {
        disk.r += w * o.disk.r; disk.g += w * o.disk.g; disk.b += w * o.disk.b;
        for (int k = 0; k < 3; ++k) sky[k] += w * o.sky[k];
    }
};

// Display colour of a light sample. A pure disk sample is exactly what the
// palette would have returned, a pure sky sample the sky's own colour.
static KT_RAY_INLINE RGB display_light(const LightSample& s, const ColorParams& cp) {
    const bool no_disk = s.disk.r == 0.0 && s.disk.g == 0.0 && s.disk.b == 0.0;
    const bool no_sky = s.sky[0] == 0.0 && s.sky[1] == 0.0 && s.sky[2] == 0.0;
    if (no_sky) return light_to_display(s.disk, cp);
    const double g = kt::palette_max(cp.gamma, 1e-6);
    auto ch = [&](double d, double sky) {
        if (no_disk) return (uint8_t)::lround(255.0 * ::pow(kt::palette_clamp(sky, 0.0, 1.0), 1.0 / g));
        double x = d * cp.exposure;
        x = x / (1.0 + x);
        return (uint8_t)(255.0 * ::pow(kt::palette_clamp(x + sky, 0.0, 1.0), 1.0 / g));
    };
    return {ch(s.disk.r, s.sky[0]), ch(s.disk.g, s.sky[1]), ch(s.disk.b, s.sky[2])};
}

// Phase 2 in light: what colorize_buffer does for normal shading, without the
// intermediate rounding, returning samples to average before display.
static std::vector<LightSample> colorize_light(
    const std::vector<GeoPixel>& geo, int W, int H, const ColorParams& cp,
    const BackgroundImage& bg, double M_bh, double a_bh, double r_isco,
    double r_disk_in, double r_disk_out, const BackgroundImage* bg_b = nullptr)
{
    std::vector<LightSample> out(size_t(W) * size_t(H));
    const auto pixels = kt::host_view(geo.data(), geo.size());
    const auto light = kt::host_view(out.data(), out.size());
    a_bh = disk_orbit_spin(a_bh, cp.disk_sense);
    const double flux_ref = disk_flux_reference(r_isco, r_disk_out, a_bh, cp);
    const double gam = std::max(cp.gamma, 1e-6);
    const auto pattern = cp.bundle_filter
        ? make_footprint_pattern(cp.bundle_filter_rings, cp.bundle_filter_sigma)
        : std::vector<FootprintSample>{};
    auto sky_of = [&](const BackgroundImage& img, const GeoPixel& p, double w, LightSample& s) {
        if (img.px.empty() || w <= 0.0) return;
        double gain[3];
        sky_doppler_gain(camera_doppler(p), gain);
        const bool has_fp0 =
            cp.bundle_filter &&
            (std::abs(p.sky_dth_a) + std::abs(p.sky_dph_a) +
             std::abs(p.sky_dth_b) + std::abs(p.sky_dph_b)) > 0.0f &&
            std::isfinite(p.sky_dth_a) && std::isfinite(p.sky_dph_a) &&
            std::isfinite(p.sky_dth_b) && std::isfinite(p.sky_dph_b);
        if (img.hdr) {   // HDR sky: light, tone mapped together with the disk
            double l[3];
            if (!has_fp0) img.sample_light(p.theta_esc, p.phi_esc, l);
            else img.sample_light_footprint(p.theta_esc, p.phi_esc, p.sky_dth_a, p.sky_dph_a,
                                            p.sky_dth_b, p.sky_dph_b,
                                            pattern, l);
            s.disk.r += w * gain[0] * l[0]; s.disk.g += w * gain[1] * l[1]; s.disk.b += w * gain[2] * l[2];
            return;
        }
        const bool has_fp =
            cp.bundle_filter &&
            (std::abs(p.sky_dth_a) + std::abs(p.sky_dph_a) +
             std::abs(p.sky_dth_b) + std::abs(p.sky_dph_b)) > 0.0f &&
            std::isfinite(p.sky_dth_a) && std::isfinite(p.sky_dph_a) &&
            std::isfinite(p.sky_dth_b) && std::isfinite(p.sky_dph_b);
        const RGB c = !has_fp ? img.sample(p.theta_esc, p.phi_esc)
            : img.sample_footprint(p.theta_esc, p.phi_esc, p.sky_dth_a, p.sky_dph_a,
                                   p.sky_dth_b, p.sky_dph_b,
                                   pattern);
        s.sky[0] += w * gain[0] * sky_linear(c.r, gam);
        s.sky[1] += w * gain[1] * sky_linear(c.g, gam);
        s.sky[2] += w * gain[2] * sky_linear(c.b, gam);
    };
    const BackgroundImage& bgB = (bg_b && !bg_b->px.empty()) ? *bg_b : bg;
    colorize_pixels(W, H, [&](int i) {
        const GeoPixel& p = pixels[i];
        LightSample& s = light[i];
        if (trace_status(p) >= GEO_STEP_LIMIT) {
            s.sky[0] = 1.0;
            s.sky[2] = trace_status(p) == GEO_STEP_LIMIT ? 1.0 : 0.0;
            return;
        }
        if (p.outcome == 1) {
            auto light_at = [&](double rr, double pp, double red) -> Light {
                return kt::palette_light(rr, pp, red, r_disk_in, r_disk_out,
                                         M_bh, a_bh, r_isco, cp, flux_ref);
            };
            const bool has_footprint =
                cp.bundle_filter &&
                (std::abs(p.fp_dr_a) + std::abs(p.fp_dr_b) +
                 std::abs(p.fp_dphi_a) + std::abs(p.fp_dphi_b)) > 0.0f &&
                std::isfinite(p.fp_dr_a) && std::isfinite(p.fp_dphi_a) &&
                std::isfinite(p.fp_dr_b) && std::isfinite(p.fp_dphi_b);
            Light L1{0.0, 0.0, 0.0};
            if (!has_footprint) {
                L1 = light_at(p.r, p.phi_disk, p.redshift);
            } else {
                const double ha_r = 0.5*double(p.fp_dr_a), ha_p = 0.5*double(p.fp_dphi_a);
                const double hb_r = 0.5*double(p.fp_dr_b), hb_p = 0.5*double(p.fp_dphi_b);
                for (const FootprintSample& fs : pattern) {
                    const Light l = light_at(p.r + fs.s*ha_r + fs.t*hb_r,
                                             p.phi_disk + fs.s*ha_p + fs.t*hb_p, p.redshift);
                    L1.r += fs.w * l.r; L1.g += fs.w * l.g; L1.b += fs.w * l.b;
                }
            }
            const double cov = (cp.bundle_filter && std::isfinite(p.coverage))
                             ? clamp(double(p.coverage), 0.0, 1.0) : 1.0;
            const double alpha = kt::disk_alpha(p.r, r_disk_in, r_disk_out, cp) * cov;
            // Optically thin gas: the crossings add up and hide nothing.
            const bool thin = cp.palette == DiskPalette::RADIO;
            const double w1 = thin ? 2.0 * alpha : alpha;
            s.disk = {w1 * L1.r, w1 * L1.g, w1 * L1.b};
            if (alpha < 1.0 - 1e-9) {
                double behind = thin ? 1.0 : 1.0 - alpha;
                if (p.second_hit) {
                    const double a2 = kt::disk_alpha(p.second_r, r_disk_in, r_disk_out, cp);
                    const Light L2 = light_at(p.second_r, p.second_phi, p.second_redshift);
                    const double w2 = thin ? 2.0 * a2 : behind * a2;
                    s.disk.r += w2 * L2.r; s.disk.g += w2 * L2.g; s.disk.b += w2 * L2.b;
                    if (!thin) behind *= 1.0 - a2;
                }
                const uint8_t code = p._pad[1];
                if (code == 0) sky_of(bg, p, behind, s);
                else if (code == 3) sky_of(bgB, p, behind, s);
            }
        } else if (p.outcome == 2 && cp.white_hole) {
            const Light L = white_hole_light(p.redshift, cp);
            s.disk.r += L.r; s.disk.g += L.g; s.disk.b += L.b;
        } else if (p.outcome == 3) {
            sky_of(bgB, p, 1.0, s);
        } else if (p.outcome == 0) {
            sky_of(bg, p, 1.0, s);
        }
    });
    return out;
}

// What a telescope with a Gaussian beam sees: `fwhm` in pixels, on light, so that a
// bright thin ring keeps its flux. Outside the frame there is nothing.
static void blur_light(std::vector<LightSample>& light, int W, int H, double fwhm) {
    const double sigma = fwhm / 2.3548200450309493;
    const int reach = int(std::ceil(4.0 * sigma));
    if (!(sigma > 0.0) || light.size() != size_t(W) * size_t(H)) return;
    std::vector<double> weight(size_t(reach) + 1);
    double sum = 0.0;
    for (int k = 0; k <= reach; ++k) {
        weight[k] = std::exp(-0.5 * k * k / (sigma * sigma));
        sum += k ? 2.0 * weight[k] : weight[k];
    }
    for (double& w : weight) w /= sum;
    std::vector<LightSample> across(light.size());
    const auto pass = [&](const std::vector<LightSample>& from, std::vector<LightSample>& to, bool rows) {
        parallel_rows(H, [&](int y) {
            for (int x = 0; x < W; ++x) {
                LightSample s;
                const int at = rows ? x : y, end = rows ? W : H;
                for (int j = std::max(0, at - reach); j <= std::min(end - 1, at + reach); ++j)
                    s.add(from[rows ? size_t(y) * W + j : size_t(j) * W + x], weight[size_t(std::abs(j - at))]);
                to[size_t(y) * W + x] = s;
            }
        });
    };
    pass(light, across, true);
    pass(across, light, false);
}
