#pragma once
// ============================================================
//  metal_renderer.hpp — C++ interface to the Metal GPU backend
//
//  Include this header from C++ translation units.
//  The implementation is in metal_renderer.mm (Objective-C++).
//
//  Prerequisites (macOS only):
//    - Xcode command-line tools
//    - Link: -framework Metal -framework Foundation -framework CoreGraphics
// ============================================================
#include <cstdint>
#include <vector>

struct KNdSParams_C {
    float M, a, Q, Lambda;
    float r_horizon, r_isco, r_disk_out;
};

struct CameraParams_C {
    float r_obs, theta_obs, phi_obs, fov_h;
    int   width, height;
    int   chart; // 0 = BL, 1 = KS
    int   solver_mode; // 0 = standard, 1 = semi-analytic, 2 = elliptic-closed
    int   integrator_mode; // 0 = RK4-doubling, 1 = DOPRI5
    int   use_bundles; // 0 = single ray, 1 = ray-bundle (GPU finite-difference bundle)
    int   metal_kernel_mode; // 0 = auto, 1 = unified(legacy), 2 = single, 3 = bundle
    int   intersection_mode; // 0 = linear, 1 = hermite
    int   elliptic_fallback_black; // 0 = normal fallback, 1 = fallback pixels forced to black
    int   anti_fireflies; // 0 = off, 1 = robust anti-fireflies filter (ray-bundle path)
    int   max_steps; // hard cap on adaptive integration iterations per ray
    float step_init; // initial affine step size
    float integrator_tol; // adaptive integrator tolerance
    float pixel_offset_x; // subpixel X offset in pixel units
    float pixel_offset_y; // subpixel Y offset in pixel units
    float exposure; // tonemap exposure
    float gamma; // tonemap gamma
    float disk_brightness; // common disk brightness multiplier
    float disk_opacity; // not read by the shader: opacity < 1 runs on the CPU
    int   disk_palette; // 0=blackbody, 1=stratified, 2=interstellar, 3=interstellar NASA
    int   disk_radial_profile; // 0=page_thorne, 1=physical_nt
    float interstellar_omega0;
    float interstellar_p;
    float interstellar_inner_falloff_scale;
    float interstellar_band_strength;
    float interstellar_band_frequency;
    float interstellar_band_warp;
    float interstellar_turbulence_strength;
    float interstellar_hdr_intensity;
    float interstellar_softness_in_scale;
    float interstellar_softness_out_scale;
    float interstellar_edge_transparency;
    float interstellar_outer_r;
    float interstellar_outer_g;
    float interstellar_outer_b;
    float interstellar_time;
    int   page_thorne_gaussian_taper; // 0 = off, 1 = on
    float page_thorne_taper_sigma_scale; // sigma = scale * r_isco
    float disk_flux_ref; // normalization reference for selected radial profile
    float inner_emission_floor; // optional normalized flux floor at ISCO (0=off)
    float inner_emission_floor_width; // fade width as fraction of (r_out-r_isco)
    int   enable_doppler; // 0 = disable Doppler boost, 1 = enable
    int   radial_term_zero_torque; // 0 = off, 1 = on
    int   radial_term_r3_decay; // 0 = off, 1 = on
    int   radial_term_relativistic; // 0 = off, 1 = on (physical NT only)
    int   radial_term_b_denom; // 0 = off, 1 = on (physical NT only)
    int   interstellar_inner_glow; // 0 = off (physical), 1 = artistic exponential decay
    int   interstellar_physical_profile; // 1 = Novikov-Thorne flux, 0 = artistic power law
    float temp_scale;
    float doppler_exp;
    int   temp_redshift_clamp;
    float temp_redshift_floor;
    float observer_ut;
    float interstellar_inner_taper_scale;
    float temp_exponent;              // blackbody T ~ (6M/r)^temp_exponent
    float interstellar_ramp_exponent; // colour ramp by T ~ r^-q; 0 = linear
    int   ring_order_view;            // 1 = flat colour per photon-ring order
    int   ring_tint;                  // 1 = recolour n >= 1 images at the same luminance
    int   bg_mirror;                  // 1 = background mirrored in longitude (--bg-mirror)
    int   disk_rings;                 // stratified: radial cells
    int   disk_sectors;               // stratified: azimuthal cells
    float disk_sigma;                 // stratified: Gaussian blend width, in cells
    float disk_hue_offset;            // stratified: hue offset [0,1)
    float nasa_gain;                  // NASA palette exposure gain
    int   disk_sense;                 // disk orbit: +1 / -1, 0 = corotating (legacy)
    int   radiance;                   // 1 = also write PixelLight (--radiance)
    int   sky_hdr;                    // 1 = the background texture holds linear light
    float sky_exposure;               // scale of that light (--sky-exposure)
    int   geo_export;                 // 1 = write GeoPixel records only (--gpu-geometry)
    int   disk_layers;                // disk hits a semi-transparent disk records (--disk-layers)
    float disk_edge;                  // width fraction of the fading rims (--disk-edge)
    float velocity_r, velocity_theta, velocity_phi;   // the camera's, see kt::RayCamera
    float camera_doppler;             // set per pixel by the shader (move_camera)
};

/// Floating-point mode the shader is compiled in (audit B1, --metal-math).
/// SAFE keeps every operation separate (no fused multiply-add, no
/// reassociation): the default until December 2026, about ten times slower.
/// RELAXED, the default, allows those and keeps NaN and infinity, which the
/// tracers test with isfinite; the geometry matches SAFE's error against the
/// CPU. FAST also assumes finite values. KERR_METAL_PRECISE_MATH=1 / 0 still
/// selects SAFE / FAST when no mode was set.
enum class MetalMath { SAFE = 0, RELAXED = 1, FAST = 2 };
void metal_set_math(MetalMath mode);
MetalMath metal_math();
const char* metal_math_name(MetalMath mode);

/// Renders the image on the default Metal GPU device.
/// Returns the RGBA pixel buffer (width × height × 4 bytes, ABGR order).
/// Throws std::runtime_error if Metal is unavailable.
/// Renders only the listed pixels (flat indices into the width x height frame),
/// with the single-ray kernel; returns their colours in list order (ABGR).
/// Used by ring refinement, once per sub-pixel offset in cp.pixel_offset_*.
std::vector<uint32_t> metal_render_pixels(
    const KNdSParams_C&  kp,
    const CameraParams_C& cp,
    const std::vector<uint32_t>& pixels,
    const uint8_t* bg_rgb = nullptr,
    int bg_w = 0,
    int bg_h = 0,
    const std::vector<float>& stratified_cells = {},
    std::vector<float>* light = nullptr,    // --radiance: 6 floats per listed pixel
    const float* bg_light = nullptr);       // HDR sky: linear RGB, bg_w x bg_h

std::vector<uint32_t> metal_render(
    const KNdSParams_C&  kp,
    const CameraParams_C& cp,
    const uint8_t* bg_rgb = nullptr, // RGB8 data, row-major
    int bg_w = 0,
    int bg_h = 0,
    // Stratified palette cells (stratified_cell_table): h1, h2, coloured flag.
    const std::vector<float>& stratified_cells = {},
    // --radiance (cp.radiance = 1): per pixel disk light rgb, sky light rgb.
    std::vector<float>* light = nullptr,
    // An HDR sky (cp.sky_hdr = 1): its linear RGB, bg_w x bg_h, as a half-float texture.
    const float* bg_light = nullptr,
    // --gpu-geometry (cp.geo_export = 1): per pixel the 80-byte GeoPixel
    // (render_data.hpp) as 20 words; the colour buffer is then left black.
    std::vector<uint32_t>* geo = nullptr);

// ── The DNEG wormhole's rays (wormhole.metal) ─────────────────
// Twins of the structs in that file.
struct WormholeDisk_C { float inner, outer, edge, opacity, nx, ny, nz; int enabled; };
struct WormholeParams_C {
    float rho, a, M_lens, mass;
    float J, far_b, scale, dx;
    int   drag_n;
    float l_obs, escape_radius, tol, step_init;
    int   max_steps;
    WormholeDisk_C disk[2];
};
struct WormholeStart_C { float p_l, E, L, phi, st, ct, K, q, e_theta, e_phi; };
struct WormholeHit_C { float l, theta, phi, p_theta; };
/// outcome 0: sky of A, 1: sky of B, 2: stopped by the disks, 3: not resolved.
struct WormholePath_C { int outcome, hits; float theta, phi; WormholeHit_C hit[8]; };

/// Traces `starts` and returns what each ray met. `drag`: omega and slope at each
/// node of DnegDrag, empty without spin. FAST math counts as RELAXED
/// here. The result lives until the next call. Throws std::runtime_error if Metal cannot run it.
const WormholePath_C* metal_trace_wormhole(const WormholeParams_C& params, const std::vector<float>& drag,
                                           const std::vector<WormholeStart_C>& starts);
