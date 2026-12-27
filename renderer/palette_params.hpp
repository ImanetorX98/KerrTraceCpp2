#pragma once
// Phase-2 colour controls: RGB, palettes, ColorParams.
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.

#include <cstdint>

// ── Colour ────────────────────────────────────────────────────
struct RGB { uint8_t r, g, b; };

// ── Colorization parameters (Phase 2 controls) ───────────────
enum class DiskPalette { BLACKBODY, STRATIFIED, INTERSTELLAR, INTERSTELLAR_NASA, RADIO };
// What becomes of a disk's texture, which the gas shears as the inner rings overtake the
// outer ones. WIND: nothing, it winds up. RENEW: patches fade out and new ones in, as
// turbulence does. RIGID: it turns as one piece.
enum class DiskFlow : uint8_t { WIND, RENEW, RIGID };
enum class DiskRadialProfile { PAGE_THORNE, PHYSICAL_NT };

struct ColorParams {
    double exposure    = 1.0;   // intensity multiplier before tonemapping
    double gamma       = 2.2;   // gamma correction exponent
    double temp_scale  = 1.0;   // disk blackbody temperature scale
    // Blackbody colour temperature T = 6500 K * temp_scale * (6M/r)^temp_exponent * g.
    // 3/4 is the thin-disk law (T^4 ~ F ~ r^-3 away from the inner edge); frames
    // made before 2026-11 used 1/2 (--disk-temp-exponent 0.5).
    double temp_exponent = 0.75;
    // Interstellar colour ramp (warm white -> orange -> outer colour): placed by a
    // temperature T ~ r^-q, so the white stays near the inner edge. 0 = the old
    // linear ramp in radius (--disk-interstellar-ramp-exponent 0).
    double interstellar_ramp_exponent = 0.75;
    // A redshifted blackbody is still a blackbody, at T_obs = g * T_emit, so the
    // colour temperature should follow g all the way down. The old code floored g
    // at 0.2 before that multiplication, which rendered the innermost, most
    // redshifted ring orange instead of deep red. Off by default; opt in to
    // reproduce older frames.
    // Exposure gain for the NASA palette alone. Its levels were calibrated when
    // that palette dropped the relativistic beaming altogether; switching the
    // beaming on in v0.2.28 multiplied the disk by g^4, whose median over the
    // disk runs 0.28 (edge-on, near-extremal) to 0.43 (mild), and the palette
    // went dark. This gain restores the overall level so the beaming shows up as
    // contrast rather than as an overall dimming. It is an exposure calibration,
    // not a physical term: the ratio between any two pixels is untouched.
    // Set to 10 by preference: 5.5 restores the pre-beaming level exactly on an
    // edge-on near-extremal scene, and 10 goes brighter than that on purpose.
    // Nothing clips -- the Reinhard curve compresses the highlights -- but on a
    // mild-redshift view it lands well above the old level; use --disk-nasa-gain
    // to dial it back there.
    double nasa_gain = 10.0;
    bool   temp_redshift_clamp = false;
    double temp_redshift_floor = 0.2;
    double disk_brightness = 1.0; // common accretion-disk brightness multiplier
    double disk_opacity = 1.0; // common disk opacity [0,1], shared by all palettes
    // Disk layers a ray composites when the disk is semi-transparent (C4c):
    // 1 = the first hit over the sky (default, as before 2026-12), 2 = also the
    // next hit behind it (the ring seen through the disk), opt-in for images.
    // The disk itself is opaque by default (disk_opacity = 1): one layer.
    int    disk_layers = 1;
    // Fraction of the disk's width over which its opacity fades to zero at each
    // rim, 0 = sharp rims. Same rule as WormholeDisk::edge. The rims are then
    // translucent, so a ray records at least two layers.
    double disk_edge = 0.0;
    // Temperature in K of the disk's brightest ring, 0 = the palette's own colours.
    // T = disk_temperature (F/F_peak)^(1/4) g, as for the wormhole's disks: the
    // Blackbody palette takes it as its temperature, the others as a tint.
    double disk_temperature = 0.0;
    // Interstellar/NASA texture noise: false = integer lattice hash (same bits on
    // CPU and Metal), true = the pre-v0.3 sin hash, CPU only, for older frames.
    bool   legacy_noise_hash = false;
    // Sense of the disk's orbit (audit C2): +1 towards +phi, -1 towards -phi,
    // 0 = corotating with the hole (legacy). Copy of FrameParams::disk_sense,
    // which the geometry uses; the colour phase needs it for the flux profile.
    int    disk_sense = 0;
    // Diagnostic view: colour each disk pixel by its ring order (0 direct image,
    // 1 first photon ring, 2, 3+) instead of shading it. Needs CPU geometry.
    bool   ring_order_view = false;
    // Diagnostic: shade normally, then recolour the photon-ring images
    // (n = 1 icy blue, n >= 2 violet) at the same luminance. Needs CPU geometry.
    bool   ring_tint = false;
    // Ring refinement: pixels on a boundary between ring orders are traced again
    // with ring_refine x ring_refine rays and their colours averaged (linear).
    // 1 = off. Sub-pixel rings (n >= 2) then come out continuous instead of dotted.
    int    ring_refine = 1;
    DiskPalette palette    = DiskPalette::BLACKBODY;
    int    disk_rings      = 7;    // number of radial rings in stratified mode
    int    disk_sectors    = 14;   // number of azimuthal sectors in stratified mode
    double disk_sigma      = 0.5;  // Gaussian blend width (in cell units) in stratified mode
    double disk_hue_offset = 0.0;  // hue offset added to each cell [0,1)
    DiskRadialProfile radial_profile = DiskRadialProfile::PAGE_THORNE;
    bool   radial_term_zero_torque = true;   // (1 - sqrt(r_isco/r))
    bool   radial_term_r3_decay = true;      // 1/r^3
    bool   radial_term_relativistic = true;  // sqrt(C/A), Physical NT proxy only
    bool   radial_term_b_denom = true;       // 1/B, Physical NT proxy only
    bool   page_thorne_gaussian_taper = false; // optional ad-hoc inner taper near ISCO
    double page_thorne_taper_sigma_scale = 0.3; // sigma = scale * r_isco when taper is enabled
    bool   nt_gaussian_taper = false;       // same Gaussian taper applied to NT profile
    double nt_taper_sigma_scale = 0.8;      // wider default than PT (0.3)
    bool   planck_emission = false;          // weight intensity by Planck B(T,550nm)/B(T_ref,550nm)
    double inner_emission_floor = 0.0; // optional normalized flux floor at ISCO (0=off)
    double inner_emission_floor_width = 0.25; // floor fade width as fraction of (r_out-r_in)
    bool   doppler_enabled = true; // relativistic Doppler boosting toggle
    double doppler_exp     = 4.0;  // beaming exponent: 4=physical, <4=softer effect
    bool   zero_torque_taper = false; // multiply intensity by (1-sqrt(r_isco/r)): zero at ISCO, physical inner BC
    // Average the disk emission over the bundle's footprint instead of sampling
    // its centre. This is what the ray bundle is actually for -- DNGR §2.2(iii)
    // integrates the emission over the ellipse, and A.3.1 uses the beam shape to
    // adapt the resampling filter against moire. On by default when bundles are.
    bool   bundle_filter        = true;
    int    bundle_edge_grid     = 3;    // n x n beams per boundary pixel (A.3.1)
    // How those beams are combined (audit E2b). false: each beam is shaded on
    // its own -- disk with its footprint and coverage, or sky -- and the colours
    // averaged in linear light, in phase 2. true (--bundle-edge-geometry): the
    // pre-2026-12 way, the beams' geometry averaged in phase 1 and shaded once,
    // which mixes redshifts that the g^4 beaming does not mix linearly.
    bool   bundle_edge_geometry = false;
    // --radiance (audit E2): average and composite light before the tone map
    // (LightSample, colorize_light) instead of tone-mapped colours. Pixels made
    // of one sample are unchanged; averaged ones keep bright thin features
    // bright. CPU and Metal (which writes each pixel's light for the host to
    // average); the ring diagnostics keep the colour path.
    bool   radiance = false;
    // --gpu-geometry (audit A4): when a frame needs the CPU only to shade or to
    // export (.kgeo, Planck, tapers), Metal traces the rays in FP32 and writes
    // the GeoPixels, the CPU colours them. Off: the CPU traces in FP64, as before.
    bool   gpu_geometry = false;
    // --white-hole: the shadow is light coming out of the past horizon, from
    // matter flowing out of the white hole (renderer/white_hole.hpp), a black
    // body at white_hole_temp in its own frame, seen at g * T. Brightness
    // white_hole_glow at the centre of a non-rotating one seen from afar (g = 2).
    bool   white_hole = false;
    double white_hole_temp = 4500.0;
    double white_hole_glow = 1.0;
    int    bundle_filter_rings  = 2;    // sample rings inside the footprint
    double bundle_filter_sigma  = 0.5;  // Gaussian sigma in footprint radii

    // Interstellar cinematic mode (artist-friendly controls)
    double interstellar_omega0                = 1.0;
    double interstellar_p                     = 2.2;
    // Artistic exponential brightness decay, OFF by default: no thin-disk model
    // contains one. With scale 0.7*r_in and a near-extremal spin (r_isco~1.24M)
    // it decays over ~0.87M while the disk extends to tens of M, killing the
    // outer disk by ~1e7 where Novikov-Thorne asks for ~50x.
    // Radial profile: physical Novikov-Thorne flux by default. The artistic
    // power law (r/r_in)^-p is available but is not a disk model: the physical
    // flux is r^-3 (1 - sqrt(r_isco/r)), which rises from the inner edge before
    // decaying, and whose log-slope is bounded by 3.
    bool   interstellar_physical_profile      = true;
    bool   interstellar_inner_glow            = false;
    double interstellar_inner_falloff_scale   = 0.7;   // multiplied by r_in; only used when inner_glow is on
    double interstellar_band_strength         = 0.18;
    double interstellar_band_frequency        = 20.0;
    double interstellar_band_warp             = 2.0;
    double interstellar_turbulence_strength   = 1.0;
    double interstellar_hdr_intensity         = 4.0;
    double interstellar_softness_in_scale     = 0.08;  // multiplied by r_in
    double interstellar_softness_out_scale    = 0.15;  // multiplied by r_out
    double interstellar_edge_transparency   = 0.02;  // mask cutoff: low-opacity edge rays pass through
    double interstellar_outer_r               = 0.16;
    double interstellar_outer_g               = 0.045;
    double interstellar_outer_b               = 0.018;
    double interstellar_time                  = 0.0;
    // --disk-time, --disk-flow: the texture (Interstellar, NASA, Radio) carried by the
    // gas on its circular orbits for disk_time, in units of M: patches become stripes.
    bool   disk_moves = false;
    double disk_time  = 0.0;
    DiskFlow disk_flow = DiskFlow::WIND;
    // Radio palette: hot, optically thin gas at millimetre wavelengths. Emissivity
    // (r/r_in)^-radio_p with spectrum nu^-radio_alpha, so a ray gathers
    // g^(3+alpha) at each crossing, and the crossings add up.
    double radio_p     = 6.0;
    double radio_alpha = 1.0;
    double interstellar_inner_taper_scale     = 0.15; // Gaussian rise from inner edge: σ = scale * r_in
    // General radial ring taper: multiplies intensity by exp(-|r-r0|/sigma) [all palettes]
    bool   radial_ring_taper          = false;
    bool   radial_ring_taper_use_isco = false; // if true, r0 = r_ISCO at render time
    double radial_ring_taper_r0       = 6.0;   // center radius [M] (ignored when use_isco)
    double radial_ring_taper_sigma    = 2.0;   // falloff width [M]
};
