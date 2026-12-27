#pragma once
#include "palette_params.hpp"
#include "ray_inline.hpp"
#include <cmath>
#include <type_traits>

// Per-sample math only. Host tables and frame normalization live in palettes.hpp.
static_assert(std::is_trivially_copyable<ColorParams>::value, "Palette controls must copy by value");
namespace kt {
KT_RAY_INLINE double palette_min(double a, double b) { return b < a ? b : a; }
KT_RAY_INLINE double palette_max(double a, double b) { return a < b ? b : a; }
KT_RAY_INLINE double palette_clamp(double v, double lo, double hi) {
    return v < lo ? lo : v > hi ? hi : v;
}
} // namespace kt

static KT_RAY_INLINE double doppler_luma_scale_inverted(double redshift, double exp) {
    // Physical g: >1 on approaching side (left for a>0), <1 on receding side.
    // Use g directly — no 2-g mirror needed.
    return ::pow(kt::palette_clamp(redshift, 0.01, 10.0), exp);
}

static KT_RAY_INLINE double doppler_luma_scale(double redshift, const ColorParams& cp) {
    return cp.doppler_enabled ? doppler_luma_scale_inverted(redshift, cp.doppler_exp) : 1.0;
}

static KT_RAY_INLINE RGB blackbody(double T) {
    T=kt::palette_clamp(T,800.0,4e4);
    double t=::log10(T/800.0)/::log10(4e4/800.0);
    double R,G,B;
    if(t<0.25){R=1;G=t/0.25*0.4;B=0;}
    else if(t<0.5){double f=(t-0.25)/0.25;R=1;G=0.4+f*0.4;B=f*0.3;}
    else if(t<0.75){double f=(t-0.5)/0.25;R=1;G=0.8+f*0.2;B=0.3+f*0.5;}
    else{double f=(t-0.75)/0.25;R=1-f*0.2;G=1;B=0.8+f*0.2;}
    return {(uint8_t)(kt::palette_clamp(R,0.0,1.0)*255),
            (uint8_t)(kt::palette_clamp(G,0.0,1.0)*255),
            (uint8_t)(kt::palette_clamp(B,0.0,1.0)*255)};
}

static KT_RAY_INLINE double page_thorne_flux_raw(double r, double r_isco,
                                   const ColorParams& cp) {
    if (r <= r_isco) return 0.0;
    const double x = ::sqrt(r_isco / r);
    const double zero_torque = cp.radial_term_zero_torque
        ? kt::palette_clamp(1.0 - x, 0.0, 1.0)
        : 1.0;
    const double r3_decay = cp.radial_term_r3_decay
        ? (1.0 / kt::palette_max(r * r * r, 1.0e-12))
        : 1.0;
    double flux = zero_torque * r3_decay;
    if (cp.page_thorne_gaussian_taper) {
        const double dr = kt::palette_max(0.0, r - r_isco);
        const double sigma = kt::palette_max(1.0e-6, cp.page_thorne_taper_sigma_scale * r_isco);
        const double taper = 1.0 - ::exp(-0.5 * (dr / sigma) * (dr / sigma));
        flux *= taper;
    }
    return kt::palette_max(0.0, flux);
}

// `a` is the spin as the disk's orbit sees it (disk_orbit_spin): > 0 for a
// prograde orbit, < 0 for a retrograde one. All the colour code passes it so.
static KT_RAY_INLINE double physical_nt_flux_proxy_raw(double r, double r_isco, double a,
                                         const ColorParams& cp) {
    if (r <= r_isco) return 0.0;
    const double r_safe = kt::palette_max(r, r_isco * 1.0005);
    const double r2 = r_safe * r_safe;
    const double r3 = r2 * r_safe;
    const double r32 = kt::palette_max(r_safe * ::sqrt(kt::palette_max(r_safe, 1.0e-12)), 1.0e-12);
    const double a2 = a * a;
    const double orbit_spin = a;

    const double A = 1.0 - 2.0 / kt::palette_max(r_safe, 1.0e-12) + a2 / kt::palette_max(r2, 1.0e-12);
    const double B = 1.0 - 3.0 / kt::palette_max(r_safe, 1.0e-12) + 2.0 * orbit_spin / r32;
    const double C = 1.0 - 4.0 * orbit_spin / r32 + 3.0 * a2 / kt::palette_max(r2, 1.0e-12);

    const double zero_torque = cp.radial_term_zero_torque
        ? kt::palette_clamp(1.0 - ::sqrt(kt::palette_clamp(r_isco / kt::palette_max(r_safe, 1.0e-12), 0.0, 1.0)), 0.0, 1.0)
        : 1.0;
    const double relativistic = cp.radial_term_relativistic
        ? ::sqrt(kt::palette_clamp(C / kt::palette_max(A, 1.0e-6), 0.02, 50.0))
        : 1.0;
    const double inv_r3 = cp.radial_term_r3_decay
        ? (1.0 / kt::palette_max(r3, 1.0e-12))
        : 1.0;
    const double inv_B = cp.radial_term_b_denom
        ? (1.0 / kt::palette_max(B, 0.02))
        : 1.0;
    double flux = zero_torque * relativistic * inv_r3 * inv_B;
    if (cp.nt_gaussian_taper) {
        const double dr = kt::palette_max(0.0, r_safe - r_isco);
        const double sigma = kt::palette_max(1.0e-6, cp.nt_taper_sigma_scale * r_isco);
        const double taper = 1.0 - ::exp(-0.5 * (dr / sigma) * (dr / sigma));
        flux *= taper;
    }
    return kt::palette_max(0.0, flux);
}

static KT_RAY_INLINE double disk_flux_raw(double r, double r_isco, double a, const ColorParams& cp) {
    if (cp.radial_profile == DiskRadialProfile::PHYSICAL_NT)
        return physical_nt_flux_proxy_raw(r, r_isco, a, cp);
    return page_thorne_flux_raw(r, r_isco, cp);
}

static KT_RAY_INLINE double inner_emission_floor_value(double r,
                                         double r_in,
                                         double r_out,
                                         const ColorParams& cp) {
    const double floor0 = kt::palette_max(0.0, cp.inner_emission_floor);
    if (floor0 <= 0.0) return 0.0;
    const double span = kt::palette_max(r_out - r_in, 1.0e-12);
    const double width = kt::palette_max(1.0e-6, cp.inner_emission_floor_width * span);
    const double t = kt::palette_max(0.0, (r - r_in) / width);
    // Smoothly fades the floor away from ISCO to avoid a hard luminous ring.
    return floor0 * ::exp(-t * t);
}

// Reinhard tonemapping with variable gamma
static KT_RAY_INLINE double tonemap(double x, double exposure, double gamma) {
    x = x * exposure;
    x = x / (1.0 + x);
    return ::pow(kt::palette_clamp(x, 0.0, 1.0), 1.0/gamma);
}

// What a palette computes before the tone map: relative intensity per channel
// (exposure not yet applied). light_to_display is the one place it becomes a
// display colour -- the palettes used to do this themselves, so averaging and
// compositing could only work on tone-mapped colours (audit E2).
struct Light { double r, g, b; };
static KT_RAY_INLINE RGB light_to_display(const Light& L, const ColorParams& cp) {
    return {(uint8_t)(tonemap(L.r, cp.exposure, cp.gamma) * 255),
            (uint8_t)(tonemap(L.g, cp.exposure, cp.gamma) * 255),
            (uint8_t)(tonemap(L.b, cp.exposure, cp.gamma) * 255)};
}

// HSV → RGB (all values in [0,1])
static KT_RAY_INLINE RGB hsv_to_rgb(double h, double s, double v) {
    h = h - ::floor(h);  // wrap to [0,1)
    const double hh = h * 6.0;
    const int    hi = (int)hh;
    const double f  = hh - hi;
    const double p  = v * (1.0 - s);
    const double q  = v * (1.0 - s * f);
    const double t  = v * (1.0 - s * (1.0 - f));
    double rr, gg, bb;
    switch (hi % 6) {
        case 0: rr=v; gg=t; bb=p; break;
        case 1: rr=q; gg=v; bb=p; break;
        case 2: rr=p; gg=v; bb=t; break;
        case 3: rr=p; gg=q; bb=v; break;
        case 4: rr=t; gg=p; bb=v; break;
        default:rr=v; gg=p; bb=q; break;
    }
    return {(uint8_t)(rr*255+0.5), (uint8_t)(gg*255+0.5), (uint8_t)(bb*255+0.5)};
}

// Deterministic per-cell hash in [0,1) using a sin-based scramble. The argument
// reaches ~4e4 rad, where the low digits of the sine -- the hash -- differ
// between float and double, so the native FP32 backend does not evaluate it: it reads the
// values from stratified_cell_table.
static KT_RAY_INLINE double cell_hash(int cell_id, double salt_a, double salt_b) {
    double v = ::sin((double)cell_id * salt_a + salt_b) * 43758.5453;
    return v - ::floor(v);
}

static KT_RAY_INLINE bool stratified_disk_tile_transparent(double r, double phi,
                                             double r_in, double r_out,
                                             const ColorParams& cp) {
    const int    NR    = cp.disk_rings   > 0 ? cp.disk_rings   : 1;
    const int    NS    = cp.disk_sectors > 0 ? cp.disk_sectors : 1;
    const double sigma = cp.disk_sigma   > 0 ? cp.disk_sigma   : 0.5;
    const double span_r = kt::palette_max(r_out - r_in, 1e-12);

    const double r_norm   = kt::palette_clamp((r - r_in) / span_r, 0.0, 1.0);
    const double phi_wrap = ::fmod(phi, 2.0 * 3.14159265358979323846);
    const double phi_norm = (phi_wrap < 0.0 ? phi_wrap + 2.0 * 3.14159265358979323846 : phi_wrap) / (2.0 * 3.14159265358979323846);
    const double ring_pos = r_norm * NR;
    const double sec_pos  = phi_norm * NS;

    const double inv2sig2 = 1.0 / (2.0 * sigma * sigma);
    const int    SEARCH   = (int)::ceil(3.0 * sigma) + 1;

    double w_total = 0.0;
    double w_opaque = 0.0;

    for (int ri = -SEARCH; ri <= NR + SEARCH; ++ri) {
        const double dr = ring_pos - (double)ri;
        if (dr * dr * inv2sig2 > 16.0) continue;
        const int ri_clamped = ri < 0 ? 0 : ri >= NR ? NR - 1 : ri;

        for (int si_raw = -SEARCH; si_raw <= NS + SEARCH; ++si_raw) {
            double ds = sec_pos - (double)si_raw;
            ds = ds - ::floor((ds + NS * 0.5) / NS) * NS;
            const double dist2 = dr * dr + ds * ds;
            const double w = ::exp(-dist2 * inv2sig2);
            if (w < 1e-6) continue;

            const int si_clamped = ((si_raw % NS) + NS) % NS;
            const int cell_id = ri_clamped * NS + si_clamped;
            const double h3 = cell_hash(cell_id, 419.2, 371.9);

            w_total += w;
            if (h3 >= 0.30) w_opaque += w;
        }
    }

    if (w_total < 1e-9) return true;
    const double opacity = w_opaque / w_total;
    return opacity < 1e-3;
}

// Stratified disk coloring (legacy "interstellar"):
// n_rings concentric bands × n_sectors azimuthal slices, each assigned
// a deterministic warm color (red/orange/yellow, some transparent).
// Colors are Gaussian-blended across cell boundaries so there are no hard edges.
// Physical modulation (redshift, selected radial emissivity profile) applied on top.
static KT_RAY_INLINE Light disk_light_stratified(double r, double phi,
                                  double red,
                                  double r_in, double r_out,
                                  double M, double a, double r_isco,
                                  const ColorParams& cp,
                                  double flux_ref) {
    (void)M;
    const int    NR    = cp.disk_rings   > 0 ? cp.disk_rings   : 1;
    const int    NS    = cp.disk_sectors > 0 ? cp.disk_sectors : 1;
    const double sigma = cp.disk_sigma   > 0 ? cp.disk_sigma   : 0.5;

    // Normalize position to cell-index space
    const double r_norm   = kt::palette_clamp((r - r_in) / (r_out - r_in), 0.0, 1.0);
    const double phi_norm = (phi - ::floor(phi / (2.0*3.14159265358979323846)) * (2.0*3.14159265358979323846)) / (2.0*3.14159265358979323846); // [0,1)
    const double ring_pos = r_norm * NR;
    const double sec_pos  = phi_norm * NS;

    // Gaussian accumulation over nearby cells
    double acc_r = 0.0, acc_g = 0.0, acc_b = 0.0, w_total = 0.0;
    const double inv2sig2 = 1.0 / (2.0 * sigma * sigma);
    const int    SEARCH   = (int)::ceil(3.0 * sigma) + 1;

    for (int ri = -SEARCH; ri <= NR + SEARCH; ++ri) {
        const double dr = ring_pos - (double)ri;
        if (dr * dr * inv2sig2 > 16.0) continue;  // early cull
        const int ri_clamped = ri < 0 ? 0 : ri >= NR ? NR-1 : ri;

        for (int si_raw = -SEARCH; si_raw <= NS + SEARCH; ++si_raw) {
            // Sector distance with wrap-around
            double ds = sec_pos - (double)si_raw;
            // Wrap ds to [-NS/2, NS/2]
            ds = ds - ::floor((ds + NS * 0.5) / NS) * NS;
            const double dist2 = dr * dr + ds * ds;
            const double w = ::exp(-dist2 * inv2sig2);
            if (w < 1e-4) continue;

            const int si_clamped = ((si_raw % NS) + NS) % NS;
            const int cell_id = ri_clamped * NS + si_clamped;

            // Three independent hashes per cell
            const double h1 = cell_hash(cell_id, 127.1, 311.7);
            const double h2 = cell_hash(cell_id, 269.5, 183.3);
            const double h3 = cell_hash(cell_id, 419.2, 371.9);

            // ~30% of cells are transparent (gaps in the disk)
            if (h3 < 0.30) continue;

            // Warm accretion palette: hue in [0, 0.14] → deep red through yellow
            const double hue = ::fmod(h1 * 0.14 + cp.disk_hue_offset, 1.0);
            const double sat = 0.70 + h2 * 0.30;
            const double val = 0.50 + h1 * 0.50;

            const RGB c = hsv_to_rgb(hue, sat, val);
            acc_r += w * c.r;
            acc_g += w * c.g;
            acc_b += w * c.b;
            w_total += w;
        }
    }

    if (w_total < 1e-6) return {0.0, 0.0, 0.0};  // transparent region

    // Physical intensity modulation (same as blackbody path)
    const double flux = disk_flux_raw(r, r_isco, a, cp);
    const double safe_ref = kt::palette_max(1.0e-12, flux_ref);
    double I = flux / safe_ref;
    I = kt::palette_max(I, inner_emission_floor_value(r, r_isco, r_out, cp));
    I *= doppler_luma_scale(red, cp);
    I *= kt::palette_max(0.0, cp.disk_brightness);

    const double norm = w_total * 255.0;
    return {acc_r / norm * I, acc_g / norm * I, acc_b / norm * I};
}
static KT_RAY_INLINE RGB disk_colour_stratified(double r, double phi,
                                  double red,
                                  double r_in, double r_out,
                                  double M, double a, double r_isco,
                                  const ColorParams& cp,
                                  double flux_ref) {
    return light_to_display(disk_light_stratified(r, phi, red, r_in, r_out, M, a, r_isco, cp, flux_ref), cp);
}

static KT_RAY_INLINE double smoothstep_range(double edge0, double edge1, double x) {
    if (edge1 <= edge0) return (x >= edge1) ? 1.0 : 0.0;
    const double t = kt::palette_clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

static KT_RAY_INLINE double fract01(double x) {
    return x - ::floor(x);
}

// Pre-v0.3 lattice hash, kept behind --legacy-noise to reproduce older frames.
// The result is the low digits of 43758*sin(...), so it hangs on the last bits of
// the sine: float and double disagree on ~80% of lattice points, and the Metal
// disk got different veins and edges from the CPU one.
static KT_RAY_INLINE double hash2d(double x, double y, double seed) {
    return fract01(::sin(x * 127.1 + y * 311.7 + seed) * 43758.5453123);
}

// PCG output permutation (Jarzynski & Olano 2020). Integer arithmetic only, so
// lattice_hash_f in tracer.metal returns the same bits as this function.
static KT_RAY_INLINE uint32_t pcg_hash(uint32_t v) {
    const uint32_t s = v * 747796405u + 2891336453u;
    const uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

// x, y and seed are integer-valued (lattice corners and the fbm seeds). The top
// 24 bits become a value in [0,1) that a float holds exactly.
static KT_RAY_INLINE double lattice_hash(double x, double y, double seed) {
    const uint32_t ix = (uint32_t)(int32_t)x;
    const uint32_t iy = (uint32_t)(int32_t)y;
    const uint32_t is = (uint32_t)(int32_t)seed;
    const uint32_t h = pcg_hash(ix + pcg_hash(iy + pcg_hash(is)));
    return (double)(h >> 8) * (1.0 / 16777216.0);
}

static KT_RAY_INLINE double value_noise2d(double x, double y, double seed) {
    const double ix = ::floor(x);
    const double iy = ::floor(y);
    const double fx = x - ix;
    const double fy = y - iy;

    const double ux = fx * fx * (3.0 - 2.0 * fx);
    const double uy = fy * fy * (3.0 - 2.0 * fy);

    const double n00 = hash2d(ix + 0.0, iy + 0.0, seed);
    const double n10 = hash2d(ix + 1.0, iy + 0.0, seed);
    const double n01 = hash2d(ix + 0.0, iy + 1.0, seed);
    const double n11 = hash2d(ix + 1.0, iy + 1.0, seed);

    const double nx0 = n00 + (n10 - n00) * ux;
    const double nx1 = n01 + (n11 - n01) * ux;
    return nx0 + (nx1 - nx0) * uy;
}

// Tileable variants: the lattice index is wrapped modulo an integer period, so
// the noise is exactly periodic in that axis. Needed because the disk textures
// are functions of the azimuth, which has a branch cut: phi_disk jumps by 2*pi
// down one column of the image (x = 637 in a 1280-wide frame at phi_obs = 0),
// and untiled lattice noise reads a completely unrelated value across it. That
// was the vertical seam through the disk.
static KT_RAY_INLINE double value_noise2d_tiled(double x, double y, double seed,
                                  int per_x, int per_y, bool legacy) {
    const double ix = ::floor(x), iy = ::floor(y);
    const double fx = x - ix,        fy = y - iy;
    const double ux = fx * fx * (3.0 - 2.0 * fx);
    const double uy = fy * fy * (3.0 - 2.0 * fy);

    auto wrap = [](double v, int per) {
        if (per <= 0) return v;
        const double p = double(per);
        double m = ::fmod(v, p);
        if (m < 0.0) m += p;
        return m;
    };
    auto H = [&](double gx, double gy) {
        const double wx = wrap(gx, per_x), wy = wrap(gy, per_y);
        return legacy ? hash2d(wx, wy, seed) : lattice_hash(wx, wy, seed);
    };

    const double n00 = H(ix, iy),       n10 = H(ix + 1.0, iy);
    const double n01 = H(ix, iy + 1.0), n11 = H(ix + 1.0, iy + 1.0);
    const double nx0 = n00 + (n10 - n00) * ux;
    const double nx1 = n01 + (n11 - n01) * ux;
    return nx0 + (nx1 - nx0) * uy;
}

// Each octave doubles the frequency, so its period in lattice cells doubles too.
static KT_RAY_INLINE double fbm2d_tiled(double x, double y, double seed, int octaves,
                          int per_x, int per_y, bool legacy) {
    double sum = 0.0, amp = 0.5, freq = 1.0, norm = 0.0;
    for (int i = 0; i < octaves; ++i) {
        const int px = (per_x > 0) ? int(::lround(per_x * freq)) : 0;
        const int py = (per_y > 0) ? int(::lround(per_y * freq)) : 0;
        sum += amp * value_noise2d_tiled(x * freq, y * freq, seed + 17.0 * i, px, py, legacy);
        norm += amp;
        freq *= 2.0;
        amp *= 0.5;
    }
    return (norm > 0.0) ? (sum / norm) : 0.0;
}

static KT_RAY_INLINE double fbm2d(double x, double y, double seed, int octaves = 5) {
    double sum = 0.0;
    double amp = 0.5;
    double freq = 1.0;
    double norm = 0.0;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * value_noise2d(x * freq, y * freq, seed + 17.0 * i);
        norm += amp;
        freq *= 2.0;
        amp *= 0.5;
    }
    return (norm > 0.0) ? (sum / norm) : 0.0;
}

static KT_RAY_INLINE double interstellar_disk_soft_mask(double r, double phi,
                                          double r_in, double r_out,
                                          const ColorParams& cp) {
    const double phi_norm = fract01(phi / (2.0 * 3.14159265358979323846));
    const double t = cp.interstellar_time;

    // phi_norm already wraps into [0,1); the noise must wrap with it, or the
    // disk's inner and outer edges step at the branch cut.
    const double edgeInNoise = 2.0 * fbm2d_tiled(phi_norm * 3.0, t * 0.10, 11.0, 4, 3, 0, cp.legacy_noise_hash) - 1.0;
    const double edgeOutNoise = 2.0 * fbm2d_tiled(phi_norm * 2.0, t * 0.07, 29.0, 4, 2, 0, cp.legacy_noise_hash) - 1.0;

    const double rin_local = r_in * (1.0 + 0.03 * edgeInNoise);
    const double rout_local = r_out * (1.0 + 0.06 * edgeOutNoise);
    const double rout_safe = kt::palette_max(rout_local, rin_local + 1e-4);

    const double softness_in = kt::palette_max(1e-6, cp.interstellar_softness_in_scale * r_in);
    const double softness_out = kt::palette_max(1e-6, cp.interstellar_softness_out_scale * r_out);

    const double inner_mask = smoothstep_range(rin_local, rin_local + softness_in, r);
    const double outer_mask = 1.0 - smoothstep_range(rout_safe - softness_out, rout_safe, r);
    return kt::palette_clamp(inner_mask * outer_mask, 0.0, 1.0);
}

// Where r sits on the Interstellar colour ramp: 0 at r_in, 1 at r_out. With
// q > 0 it is the drop of a temperature T ~ r^-q, (1 - (r/r_in)^-q) normalised
// to its value at r_out; with q = 0, the linear fraction of the disk width.
static KT_RAY_INLINE double interstellar_ramp_position(double r, double r_in, double r_out,
                                         const ColorParams& cp) {
    const double x = kt::palette_clamp((r - r_in) / kt::palette_max(r_out - r_in, 1e-12), 0.0, 1.0);
    const double q = cp.interstellar_ramp_exponent;
    if (!(q > 0.0)) return x;
    const double rr = kt::palette_max(r / kt::palette_max(r_in, 1e-12), 1.0);
    const double span = 1.0 - ::pow(kt::palette_max(r_out / kt::palette_max(r_in, 1e-12), 1.0 + 1e-9), -q);
    return kt::palette_clamp((1.0 - ::pow(rr, -q)) / span, 0.0, 1.0);
}

// DiskFlow::RENEW: three copies of the texture, each sheared for one lifetime about the
// middle of it, when it is whole, and seen with the weight (1+cos)/3, zero when it is
// replaced by another turned at random. Three weights a third of a life apart add up
// to 1, and their squares to 1/2: neither the light nor the contrast pulsates.
struct DiskPatch { double weight, age, turn; };
static KT_RAY_INLINE DiskPatch disk_patch(int k, double time, double life) {
    const double x = time/life+k/3., birth = ::floor(x), t = x-birth-0.5;
    const double seed = ::sin(12.9898*birth+78.233*k)*43758.5453;
    return {(1+::cos(2*M_PI*t))/3, t*life, 2*M_PI*(seed-::floor(seed))};
}

// How far the gas at r has carried the texture, for the time `age` or (RIGID) at the pace
// of the middle of the disk. `a` is the spin as the orbit sees it. In the picture a
// disk of positive sense goes towards -phi: the rays run forwards in time from the
// camera, a time-reversed world (see kt::RayCamera::velocity).
static KT_RAY_INLINE double disk_orbit_pace(double r, double M, double a) {
    return ::sqrt(M) / (r * ::sqrt(r) + a * ::sqrt(M));
}
static KT_RAY_INLINE double disk_texture_turn(double r, double r_in, double r_out, double M, double a,
                                              double age, const ColorParams& cp) {
    const double at = cp.disk_flow == DiskFlow::RIGID ? ::sqrt(r_in * r_out) : r;
    return (cp.disk_sense < 0 ? 1.0 : -1.0) * disk_orbit_pace(at, M, a) * age;
}

// Interstellar cinematic disk coloring (artist-driven):
// annulus mask + radial emissivity + differential rotation advection +
// stretched turbulence + logarithmic radial bands + warm HDR palette.
static KT_RAY_INLINE Light disk_light_interstellar(double r, double phi,
                                    double red,
                                    double r_in, double r_out,
                                    double M, double a, double r_isco,
                                    const ColorParams& cp,
                                    double flux_ref,
                                    double turn = 0.0) {
    (void)M;

    const double t = cp.interstellar_time;

    const double omega0 = cp.interstellar_omega0;
    const double omega = omega0 * ::pow(kt::palette_max(r / kt::palette_max(r_in, 1e-12), 1e-6), -1.5);
    // The texture turns with the disk: towards -phi for an explicit sense -1
    // (the legacy corotating disk always turned it towards +phi).
    const double phit = phi - (cp.disk_sense < 0 ? -omega : omega) * t - turn;

    const double mask = interstellar_disk_soft_mask(r, phi, r_in, r_out, cp);
    if (mask <= 1e-6) return {0.0, 0.0, 0.0};

    const double p = kt::palette_max(0.1, cp.interstellar_p);
    const double inner_falloff = kt::palette_max(1e-6, cp.interstellar_inner_falloff_scale * r_in);
    // Physical: Novikov-Thorne flux normalised to its peak, the same quantity the
    // blackbody and stratified paths use. Artistic: bare power law, kept as an option.
    const double radial = cp.interstellar_physical_profile
        ? disk_flux_raw(r, r_isco, a, cp) / kt::palette_max(1.0e-12, flux_ref)
        : ::pow(kt::palette_max(r / kt::palette_max(r_in, 1e-12), 1e-6), -p);
    const double inner_glow = cp.interstellar_inner_glow
        ? ::exp(-(r - r_in) / inner_falloff)
        : 1.0;
    const double profile = radial * inner_glow;

    // The angular coordinate is wrapped and scaled to a whole number of noise
    // cells per revolution: 2*pi*8 = 50.3 becomes 50 and 2*pi*25 = 157.1 becomes
    // 157, so the texture tiles with essentially the same visual scale as before.
    const double phit_w = fract01(phit / (2.0 * 3.14159265358979323846));
    const double n1 = 2.0 * fbm2d_tiled(r * 1.2, phit_w * 50.0, 41.0, 5, 0, 50, cp.legacy_noise_hash) - 1.0;
    const double n2 = 2.0 * fbm2d_tiled(r * 5.0, phit_w * 157.0 + 2.0 * n1, 73.0, 4, 0, 157, cp.legacy_noise_hash) - 1.0;
    const double turb_str = cp.interstellar_turbulence_strength;
    const double turbulence = 0.75 + turb_str * (0.35 * n1 + 0.12 * n2);

    const double band_strength = cp.interstellar_band_strength;
    const double band_frequency = cp.interstellar_band_frequency;
    const double band_warp = cp.interstellar_band_warp;
    const double bands = 1.0 + band_strength *
        ::sin(band_frequency * ::log(kt::palette_max(r / kt::palette_max(r_in, 1e-12), 1e-6)) + band_warp * n1);

    // Thermal palette: inner warm-white -> orange -> deep red/brown.
    const double inner_r = 1.0, inner_g = 0.82, inner_b = 0.45;
    const double mid_r   = 1.0, mid_g   = 0.32, mid_b   = 0.06;
    const double out_r   = kt::palette_clamp(cp.interstellar_outer_r, 0.0, 1.0),
                 out_g   = kt::palette_clamp(cp.interstellar_outer_g, 0.0, 1.0),
                 out_b   = kt::palette_clamp(cp.interstellar_outer_b, 0.0, 1.0);

    const double xc = interstellar_ramp_position(r, r_in, r_out, cp);
    const double t1 = smoothstep_range(0.08, 0.38, xc);
    double cr = inner_r + (mid_r - inner_r) * t1;
    double cg = inner_g + (mid_g - inner_g) * t1;
    double cb = inner_b + (mid_b - inner_b) * t1;
    const double t2 = smoothstep_range(0.35, 1.0, xc);
    cr += (out_r - cr) * t2;
    cg += (out_g - cg) * t2;
    cb += (out_b - cb) * t2;


    // Gaussian taper from inner edge to suppress bright ring at r_in.
    const double inner_taper_sigma = kt::palette_max(1e-6, cp.interstellar_inner_taper_scale * r_in);
    const double dr_in = kt::palette_max(0.0, r - r_in);
    const double inner_taper = 1.0 - ::exp(-0.5 * (dr_in / inner_taper_sigma) * (dr_in / inner_taper_sigma));

    double intensity = mask * profile * turbulence * bands * inner_taper;
    // doppler_luma_scale_inverted already mirrors red → pass raw red, not 2-red.
    intensity *= doppler_luma_scale(red, cp);
    intensity *= cp.interstellar_hdr_intensity;
    intensity *= kt::palette_max(0.0, cp.disk_brightness);
    if (cp.radial_ring_taper) {
        const double r0  = cp.radial_ring_taper_use_isco ? r_isco : cp.radial_ring_taper_r0;
        const double sig = kt::palette_max(1e-6, cp.radial_ring_taper_sigma);
        intensity *= ::exp(-::fabs(r - r0) / sig);
    }
    if (cp.zero_torque_taper && r_isco > 0.0 && r > r_isco) {
        intensity *= 1.0 - ::sqrt(r_isco / r);
    }
    intensity = kt::palette_max(intensity, 0.0);

    return {cr * intensity, cg * intensity, cb * intensity};
}
static KT_RAY_INLINE RGB disk_colour_interstellar(double r, double phi,
                                    double red,
                                    double r_in, double r_out,
                                    double M, double a, double r_isco,
                                    const ColorParams& cp,
                                    double flux_ref) {
    return light_to_display(disk_light_interstellar(r, phi, red, r_in, r_out, M, a, r_isco, cp, flux_ref), cp);
}

// NASA Goddard-style accretion disk (Schnittman 2019 visualization).
// Orange-amber palette, no Doppler (artistic symmetric choice), strong bands.
static KT_RAY_INLINE Light disk_light_interstellar_nasa(double r, double phi,
                                         double red,
                                         double r_in, double r_out,
                                         double r_isco,
                                         const ColorParams& cp,
                                    double turn = 0.0) {
    const double x = kt::palette_clamp((r - r_in) / kt::palette_max(r_out - r_in, 1e-12), 0.0, 1.0);
    const double t = cp.interstellar_time;

    const double mask = interstellar_disk_soft_mask(r, phi, r_in, r_out, cp);
    if (mask <= 1e-6) return {0.0, 0.0, 0.0};

    // Keplerian differential rotation advection (same as INTERSTELLAR).
    const double omega = cp.interstellar_omega0 *
        ::pow(kt::palette_max(r / kt::palette_max(r_in, 1e-12), 1e-6), -1.5);
    // The texture turns with the disk: towards -phi for an explicit sense -1
    // (the legacy corotating disk always turned it towards +phi).
    const double phit = phi - (cp.disk_sense < 0 ? -omega : omega) * t - turn;

    // Power-law only: no exponential inner_glow so the outer disk stays visible.
    // The NASA render shows significant emission out to large r.
    const double p = kt::palette_max(0.1, cp.interstellar_p);
    const double profile = ::pow(kt::palette_max(r / kt::palette_max(r_in, 1e-12), 1e-6), -p);

    // Low turbulence: NASA viz has smooth, regular banding without swirling.
    // Same azimuthal wrap as the Interstellar palette: 2*pi*5 = 31.4 cells per
    // revolution becomes 31, so the texture closes on itself at the phi branch
    // cut. v0.2.29 tiled the shared soft mask and the Interstellar turbulence but
    // missed this one, which is why the seam survived in NASA frames.
    const double phit_w = fract01(phit / (2.0 * 3.14159265358979323846));
    const double n1 = 2.0 * fbm2d_tiled(r * 0.7, phit_w * 31.0, 41.0, 3, 0, 31, cp.legacy_noise_hash) - 1.0;
    const double turb_str = cp.interstellar_turbulence_strength;
    const double turbulence = 0.88 + turb_str * 0.18 * n1;

    // Strong, regular logarithmic bands – dominant visual of NASA render.
    const double band_strength  = cp.interstellar_band_strength;
    const double band_frequency = cp.interstellar_band_frequency;
    const double band_warp      = cp.interstellar_band_warp;
    const double bands = 1.0 + band_strength *
        ::sin(band_frequency * ::log(kt::palette_max(r / kt::palette_max(r_in, 1e-12), 1e-6))
                 + band_warp * n1);

    // NASA orange-amber palette: warm-orange core → vivid orange → deep orange-red.
    // Match Schnittman (2019) NASA Goddard visualization: saturated, no white inner.
    const double inner_r = 1.00, inner_g = 0.30, inner_b = 0.02;  // vivid orange
    const double mid_r   = 0.90, mid_g   = 0.17, mid_b   = 0.008; // deep orange
    const double out_r   = 0.55, out_g   = 0.09, out_b   = 0.003; // burnt orange-red

    const double t1 = smoothstep_range(0.04, 0.25, x);
    double cr = inner_r + (mid_r - inner_r) * t1;
    double cg = inner_g + (mid_g - inner_g) * t1;
    double cb = inner_b + (mid_b - inner_b) * t1;
    const double t2 = smoothstep_range(0.22, 0.80, x);
    cr += (out_r - cr) * t2;
    cg += (out_g - cg) * t2;
    cb += (out_b - cb) * t2;


    const double inner_taper_sigma = kt::palette_max(1e-6, cp.interstellar_inner_taper_scale * r_in);
    const double dr_in = kt::palette_max(0.0, r - r_in);
    const double inner_taper = 1.0 - ::exp(-0.5 * (dr_in / inner_taper_sigma) * (dr_in / inner_taper_sigma));

    // Relativistic beaming, on unless explicitly switched off. This palette used
    // to drop it unconditionally -- the factor was not even a parameter of the
    // function, so --doppler silently did nothing here and the disk came out
    // uniformly bright with no approaching side. A symmetric disk is an artistic
    // choice, so it is now --disk-nasa-symmetric rather than the default.
    double intensity = mask * profile * turbulence * bands * inner_taper;
    intensity *= doppler_luma_scale(red, cp);
    intensity *= kt::palette_max(0.0, cp.nasa_gain);
    intensity *= cp.interstellar_hdr_intensity;
    intensity *= kt::palette_max(0.0, cp.disk_brightness);
    if (cp.radial_ring_taper) {
        const double r0  = cp.radial_ring_taper_use_isco ? r_isco : cp.radial_ring_taper_r0;
        const double sig = kt::palette_max(1e-6, cp.radial_ring_taper_sigma);
        intensity *= ::exp(-::fabs(r - r0) / sig);
    }
    if (cp.zero_torque_taper && r_isco > 0.0 && r > r_isco) {
        intensity *= 1.0 - ::sqrt(r_isco / r);
    }
    intensity = kt::palette_max(intensity, 0.0);

    return {cr * intensity, cg * intensity, cb * intensity};
}
static KT_RAY_INLINE RGB disk_colour_interstellar_nasa(double r, double phi,
                                         double red,
                                         double r_in, double r_out,
                                         double r_isco,
                                         const ColorParams& cp) {
    return light_to_display(disk_light_interstellar_nasa(r, phi, red, r_in, r_out, r_isco, cp), cp);
}

// Millimetre-wave light of hot, optically thin gas, as in the pictures of the Event
// Horizon Telescope. The patches are lognormal, of mean about 1. The colour stands
// for brightness alone: orange, turning to white through the tone map.
static KT_RAY_INLINE Light disk_light_radio(double r, double phi, double red,
                                    double r_in, const ColorParams& cp, double turn = 0.0) {
    const double x = kt::palette_max(r / kt::palette_max(r_in, 1e-12), 1.0);
    const double phi_w = fract01((phi - turn) / (2.0 * 3.14159265358979323846));
    const double n = (fbm2d_tiled(6.0 * ::log(x), 6.0 * phi_w, 41.0, 4, 0, 6, false) - 0.5) / 0.16;
    const double s = 0.8 * cp.interstellar_turbulence_strength;
    double I = 10.0 * kt::palette_max(0.0, cp.disk_brightness) * ::pow(x, -cp.radio_p) * ::exp(s * n - 0.5 * s * s);
    if (cp.doppler_enabled) I *= ::pow(kt::palette_clamp(red, 0.0, 10.0), 3.0 + cp.radio_alpha);
    return {I, 0.30 * I, 0.045 * I};
}

// Blackbody colour temperature: 6500 K at r = 6M for g = 1, times (6M/r)^exponent
// (3/4 by default, see ColorParams::temp_exponent) and the redshift g.
static KT_RAY_INLINE double disk_colour_temperature(double r, double M, double g, const ColorParams& cp) {
    return 6500.0 * cp.temp_scale * ::pow(6.0*M/kt::palette_max(r, 1e-12), cp.temp_exponent) * g;
}

// The effective temperature of a thin disk follows its flux: sigma T^4 = F.
static KT_RAY_INLINE double disk_flux_temperature(double flux, double g, const ColorParams& cp) {
    return cp.disk_temperature * ::sqrt(::sqrt(kt::palette_max(flux, 0.0))) * g;
}

static KT_RAY_INLINE Light disk_light(double r, double red,
                       double M, double a, double r_isco, double r_disk_out,
                       const ColorParams& cp,
                       double flux_ref) {
    // Physical g: >1 on approaching side → hotter temperature there, and no floor
    // on the cold side. blackbody() already clamps T to [800, 40000] K, so a very
    // small g simply lands on the deepest red the ramp has rather than producing
    // a degenerate colour. Measured at a=0.998, theta=82, r_obs=60: g reaches
    // 0.0295 and 4.72% of disk pixels sat below the old 0.2 floor (7.29% at
    // theta=88, r_obs=30; only 0.34% at a=0.9). Where it bit, at r ~ 1.6M, it
    // turned (255,0,0) into (255,119,13).
    const double red_phys = cp.temp_redshift_clamp
        ? kt::palette_clamp(red, cp.temp_redshift_floor, 5.0)
        : kt::palette_max(red, 0.0);
    const double flux = disk_flux_raw(r, r_isco, a, cp);
    const double safe_ref = kt::palette_max(1.0e-12, flux_ref);
    double T = cp.disk_temperature > 0.0
        ? disk_flux_temperature(flux / safe_ref, red_phys, cp)
        : disk_colour_temperature(r, M, red_phys, cp);
    double I = flux / safe_ref;
    I = kt::palette_max(I, inner_emission_floor_value(r, r_isco, r_disk_out, cp));
    I *= doppler_luma_scale(red, cp);
    I *= kt::palette_max(0.0, cp.disk_brightness);
    if (cp.planck_emission && T > 0.0) {
        // Weight intensity by Planck B(T,λ=550nm) / B(T_ref,λ=550nm).
        // hc/kλ for λ=550nm ≈ 26145 K.  Hotter regions brightened, cooler suppressed.
        const double hc_kl = 26145.0;
        auto b_planck = [&](double t) -> double {
            const double x = hc_kl / kt::palette_max(t, 200.0);
            return 1.0 / ::expm1(kt::palette_min(x, 700.0));
        };
        const double T_ref_planck = kt::palette_max(200.0, 6500.0 * cp.temp_scale);
        const double b_ref = b_planck(T_ref_planck);
        if (b_ref > 1.0e-30)
            I *= kt::palette_max(0.0, b_planck(T) / b_ref);
    }
    if (cp.radial_ring_taper) {
        const double r0  = cp.radial_ring_taper_use_isco ? r_isco : cp.radial_ring_taper_r0;
        const double sig = kt::palette_max(1e-6, cp.radial_ring_taper_sigma);
        I *= ::exp(-::fabs(r - r0) / sig);
    }
    if (cp.zero_torque_taper && r_isco > 0.0 && r > r_isco) {
        I *= 1.0 - ::sqrt(r_isco / r);
    }
    auto c = blackbody(T);
    return {c.r/255.0*I, c.g/255.0*I, c.b/255.0*I};
}
static KT_RAY_INLINE RGB disk_colour(double r, double red,
                       double M, double a, double r_isco, double r_disk_out,
                       const ColorParams& cp,
                       double flux_ref) {
    return light_to_display(disk_light(r, red, M, a, r_isco, r_disk_out, cp, flux_ref), cp);
}

// Truncated-Gaussian sample pattern over the pixel's footprint on the disk.
//
// DNGR §2.2(iii) adds up the emission from within the whole ellipse the bundle
// covers, and A.3.1 modulates it with a truncated Gaussian, both to suppress
// moire on extended sources and to stop a feature flickering as it crosses the
// pixel grid. Sampling only the centre, which is what a single ray does, is the
// thing that produces the aliasing.
//
// The pattern is a centre sample plus concentric rings in footprint coordinates
// (s, t) in [-1, 1]^2, mapped to the disk by the two edge vectors. Weights are
// exp(-d^2 / 2 sigma^2) truncated at the footprint edge, so a sample never
// reaches beyond the region the pixel actually sees.

namespace kt {
// Opacity of a disk whose rims fade over the fraction `edge` of its width: 1 in
// the middle, 0 at r = rin and r = rout. A rim that no longer shines but still
// blocks the light behind it draws dark sheets with hard edges.
KT_RAY_INLINE double disk_rim_fade(double r, double rin, double rout, double edge) {
    if (!(edge > 0.)) return 1.;
    const double width = edge*(rout-rin);
    return smoothstep_range(0,width,r-rin)*smoothstep_range(0,width,rout-r);
}

// The disk's opacity where a ray meets it. Below 1 the ray goes on behind it.
KT_RAY_INLINE double disk_alpha(double r, double rin, double rout, const ColorParams& cp) {
    // Radio gas is transparent: 1/2 makes the ray go on, and colorize_light doubles it back.
    return (cp.palette == DiskPalette::RADIO ? .5 : palette_clamp(cp.disk_opacity,0.,1.))
        *disk_rim_fade(r,rin,rout,cp.disk_edge);
}

KT_RAY_INLINE bool disk_translucent(const ColorParams& cp) {
    return cp.disk_opacity < 1.-1e-9 || cp.disk_edge > 0. || cp.palette == DiskPalette::RADIO;
}

// How many disk hits a ray records. Behind a faded rim there may be the disk
// again, and leaving it out would show the sky through it.
KT_RAY_INLINE int disk_layer_count(const ColorParams& cp) {
    const int least = cp.disk_edge > 0. || cp.palette == DiskPalette::RADIO ? 2 : 1;
    return cp.disk_layers > least ? cp.disk_layers : least;
}

KT_RAY_INLINE bool disk_gap(double r, double phi, double rin, double rout, const ColorParams& cp) {
    // An invisible rim must not use up one of the two layers.
    if (cp.disk_edge > 0. && disk_rim_fade(r,rin,rout,cp.disk_edge) < 1e-3) return true;
    if (cp.palette == DiskPalette::STRATIFIED)
        return stratified_disk_tile_transparent(r, phi, rin, rout, cp);
    if (cp.palette == DiskPalette::INTERSTELLAR || cp.palette == DiskPalette::INTERSTELLAR_NASA)
        return interstellar_disk_soft_mask(r, phi, rin, rout, cp)
            < palette_max(0., cp.interstellar_edge_transparency);
    return false;
}

KT_RAY_INLINE Light palette_light_untinted(double rr, double pp, double red,
                                  double r_disk_in, double r_disk_out, double M_bh,
                                  double a_bh, double r_isco, const ColorParams& cp, double flux_ref,
                                  double turn = 0.0) {

    if (cp.palette == DiskPalette::STRATIFIED)
        return disk_light_stratified(rr, pp, red, r_disk_in, r_disk_out,
                                     M_bh, a_bh, r_isco, cp, flux_ref);
    if (cp.palette == DiskPalette::INTERSTELLAR)
        return disk_light_interstellar(rr, pp, red, r_disk_in, r_disk_out,
                                       M_bh, a_bh, r_isco, cp, flux_ref, turn);
    if (cp.palette == DiskPalette::RADIO) return disk_light_radio(rr, pp, red, r_disk_in, cp, turn);
    if (cp.palette == DiskPalette::INTERSTELLAR_NASA)
        return disk_light_interstellar_nasa(rr, pp, red, r_disk_in, r_disk_out,
                                            r_isco, cp, turn);
    return disk_light(rr, red, M_bh, a_bh, r_isco, r_disk_out, cp, flux_ref);
}

KT_RAY_INLINE Light palette_light(double rr, double pp, double red,
                                  double r_disk_in, double r_disk_out, double M_bh,
                                  double a_bh, double r_isco, const ColorParams& cp, double flux_ref) {
    const auto aged = [&](double age, double turn) {
        return palette_light_untinted(rr, pp, red, r_disk_in, r_disk_out, M_bh, a_bh, r_isco, cp, flux_ref,
            turn + (cp.disk_moves ? disk_texture_turn(rr, r_disk_in, r_disk_out, M_bh, a_bh, age, cp) : 0.0));
    };
    Light c{0.0, 0.0, 0.0};
    if (cp.disk_moves && cp.disk_flow == DiskFlow::RENEW) {
        const double life = 2.0 * 3.14159265358979323846 / disk_orbit_pace(r_disk_in, M_bh, a_bh);
        for (int k = 0; k < 3; ++k) {
            const DiskPatch patch = disk_patch(k, cp.disk_time, life);
            const Light one = aged(patch.age, patch.turn);
            c.r += patch.weight * one.r; c.g += patch.weight * one.g; c.b += patch.weight * one.b;
        }
    } else c = aged(cp.disk_time, 0.0);
    if (cp.disk_temperature > 0. && cp.palette != DiskPalette::BLACKBODY && cp.palette != DiskPalette::RADIO) {
        const double F = disk_flux_raw(rr, r_isco, a_bh, cp)/palette_max(1e-12, flux_ref);
        const RGB tint = blackbody(disk_flux_temperature(F, palette_max(red, 0.), cp));
        c.r *= tint.r/255.; c.g *= tint.g/255.; c.b *= tint.b/255.;
    }
    return c;
}
} // namespace kt
