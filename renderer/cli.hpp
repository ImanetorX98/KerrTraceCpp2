#pragma once
// Command-line interface, single frames and animation.
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.

#include "provenance.hpp"
#include "verify.hpp"
#include "camera_path.hpp"
#include "motion_blur.hpp"
#include "film_clock.hpp"
#include <numeric>
#include "../tools/kgeo_npy.hpp"

// ── File I/O ──────────────────────────────────────────────────
static void write_png(const char* path, const std::vector<RGB>& img, int W, int H) {
    if (W <= 0 || H <= 0 || checked_pixel_count(uint32_t(W), uint32_t(H)) != img.size())
        throw std::runtime_error("PNG dimensions do not match the pixel buffer");
    if (!stbi_write_png(path, W, H, 3,
                        reinterpret_cast<const unsigned char*>(img.data()), W*3))
        throw std::runtime_error(std::string("Cannot write PNG file: ") + path);
}

// ── Interpolation helpers (animation) ────────────────────────
static double smooth_step(double t) { return t*t*(3.0-2.0*t); }
static double lerp_angle(double a, double b, double t) {
    double d=b-a;
    while(d> 180.0) d-=360.0;
    while(d<-180.0) d+=360.0;
    return a+d*t;
}

// ── main ──────────────────────────────────────────────────────
static int run_cli(int argc, char** argv) {
    if (verify::requested(argc, argv)) return verify::command(argc, argv);

    // ── Resolution ───────────────────────────────────────────
    bool use_bundles=false, preview=false, hd_preview=false;
    bool res_720p=false, res_2k=false, res_4k=false;
    bool elliptic_fallback_black=false;
    bool anti_fireflies=false;
    bool debug_elliptic=false;
    int  custom_w=0, custom_h=0;
    Integrator intg=Integrator::RK4_DOUBLING;
    bool explicit_integrator = false, explicit_tol = false;
    IntegratorControls int_ctl{};
    int camera_spp = 1;
    bool gpu_fp64 = false;
    CoordinateChart chart=CoordinateChart::KS;
    RaySolverMode solver_mode=RaySolverMode::STANDARD;
    IntersectionMode intersection_mode=IntersectionMode::HERMITE;
    int metal_kernel_mode=0; // 0=auto, 1=unified, 2=single, 3=bundle (Metal only)
    std::string bg_path;
    double sky_exposure = 1.0;   // --sky-exposure: scale of an HDR (.hdr) sky's light
    bool bg_mirror = false;   // --bg-mirror: background mirrored in longitude

    // ── Single-frame / base params ───────────────────────────
    double arg_a=0.5, arg_disk_out=12.0, arg_theta=80.0, arg_phi=0.0, arg_r_obs=-1e300;
    int    arg_disk_sense = 0;   // --disk-sense: +1 / -1 fixed orbit sense, 0 corotating (legacy)
    bool   arg_r_obs_set = false;
    double arg_Q=0.0, arg_Lam=0.0, arg_fov=30.0;

    // ── Wormhole params ───────────────────────────────────────
    Spacetime arg_spacetime = Spacetime::KNDS;
    WormholeDisk wh_disks[2];
    double wh_mouth_b[3]{};
    double wh_mass = 0;
    bool wh_circular = false, wh_derived_flux = false;
    double wh_edge = 0;
    bool wh_mouth_given = false, wh_tilt_given[2]{};
    bool wh_teo = false, wh_spherical = false, spin_given = false;
    double wh_spin = 0;
    double arg_wh_rho    = 1.0;   // throat areal radius ρ
    double arg_wh_a      = 0.01;  // half tunnel length a
    double arg_wh_M      = 1.0;   // lensing parameter M
    double arg_wh_look   = 0.0;   // boresight rotation (deg): 0=toward wormhole, 90=perpendicular
    double arg_wh_sky    = 1.0e4; // |l| of the two celestial spheres
    std::string bg_b_path;        // Universe B background path (--bg-b)

    // ── Colorization params ───────────────────────────────────
    ColorParams cp;  // defaults: exposure=1, gamma=2.2, temp_scale=1
    double cli_disk_brightness = cp.disk_brightness;
    double cli_disk_opacity    = cp.disk_opacity;
    int    cli_disk_rings      = cp.disk_rings;
    int    cli_disk_sectors    = cp.disk_sectors;
    double cli_disk_sigma      = cp.disk_sigma;
    double cli_disk_hue_offset = cp.disk_hue_offset;
    DiskRadialProfile cli_disk_radial_profile = cp.radial_profile;
    double cli_interstellar_omega0              = cp.interstellar_omega0;
    double cli_interstellar_p                   = cp.interstellar_p;
    double cli_interstellar_inner_falloff_scale = cp.interstellar_inner_falloff_scale;
    bool   cli_interstellar_inner_glow = cp.interstellar_inner_glow;
    bool   cli_interstellar_physical_profile = cp.interstellar_physical_profile;
    double cli_interstellar_band_strength       = cp.interstellar_band_strength;
    double cli_interstellar_band_frequency      = cp.interstellar_band_frequency;
    double cli_interstellar_band_warp           = cp.interstellar_band_warp;
    double cli_interstellar_turbulence_strength = cp.interstellar_turbulence_strength;
    double cli_interstellar_hdr_intensity       = cp.interstellar_hdr_intensity;
    double cli_interstellar_softness_in_scale   = cp.interstellar_softness_in_scale;
    double cli_interstellar_softness_out_scale  = cp.interstellar_softness_out_scale;
    double cli_interstellar_edge_transparency = cp.interstellar_edge_transparency;
    double cli_interstellar_outer_r             = cp.interstellar_outer_r;
    double cli_interstellar_outer_g             = cp.interstellar_outer_g;
    double cli_interstellar_outer_b             = cp.interstellar_outer_b;
    double cli_interstellar_time                = cp.interstellar_time;
    bool   cli_pt_gaussian_taper                = cp.page_thorne_gaussian_taper;
    double cli_pt_taper_sigma_scale             = cp.page_thorne_taper_sigma_scale;
    bool   cli_nt_gaussian_taper                = cp.nt_gaussian_taper;
    double cli_nt_taper_sigma_scale             = cp.nt_taper_sigma_scale;
    bool   cli_planck_emission                  = cp.planck_emission;
    double cli_inner_emission_floor             = cp.inner_emission_floor;
    double cli_inner_emission_floor_width       = cp.inner_emission_floor_width;
    bool   cli_doppler_enabled                  = cp.doppler_enabled;
    bool   cli_radial_term_zero_torque          = cp.radial_term_zero_torque;
    bool   cli_radial_term_r3_decay             = cp.radial_term_r3_decay;
    bool   cli_radial_term_relativistic         = cp.radial_term_relativistic;
    bool   cli_radial_term_b_denom              = cp.radial_term_b_denom;

    // ── Two-phase modes ───────────────────────────────────────
    bool        geo_only    = false;
    std::string geo_file;         // path for .kgeo output (geo_only) or input (color_only)
    std::string npy_prefix;       // --npy: also write <prefix>.npy + <prefix>.json (kgeo_npy.hpp)
    bool        color_only  = false;

    // ── Bake mode ─────────────────────────────────────────────
    bool        bake_mode   = false;

    // ── Animation params ──────────────────────────────────────
    bool anim_mode=false, anim_ease=false, anim_keep_frames=false;
    bool anim_resume=false, anim_no_encode=false;
    int  anim_frames=60, anim_fps=30, anim_crf=18;
    double anim_orbits=0.0;
    std::string anim_output, anim_frames_dir, camera_path_file;
    bool anim_frames_given=false, wh_carried=false;
    double camera_beta[3]{}, camera_top_speed=0;
    int blur_samples=0;       // --motion-blur; 0: not given
    bool blur_auto=false;     // --motion-blur auto: blur_samples chosen frame by frame
    std::optional<DiskFlow> disk_flow;   // --wh-disk-flow
    double disk_time=0;       // --disk-time, --wh-disk-time: the texture's age at the start, units of M
    bool wh_texture=false, bh_texture=false;   // which of the two disks those options named
    double camera_roll=0, beam=0;
    double time_scale=0;      // --time-scale, units of M per second of film; 0: not given
    double shutter=-1;        // --shutter, in frames
    std::string arg_out_dir;   // --out-dir

    std::optional<double> anim_theta_start, anim_theta_end;
    std::optional<double> anim_phi_start, anim_phi_end;
    std::optional<double> anim_r_start, anim_r_end;
    std::optional<double> anim_a_start, anim_a_end;
    std::optional<double> anim_disk_out_start, anim_disk_out_end;

    for (int i=1;i<argc;++i) {
        std::string arg(argv[i]);

        // Resolution
        if (arg=="--bundles")  use_bundles=true;
        if (arg=="--dopri5" || arg=="--rk4") {
            explicit_integrator = true;
            intg = arg=="--dopri5" ? Integrator::DOPRI5 : Integrator::RK4_DOUBLING;
        }
        if (arg=="--kokkos-rays") int_ctl.kokkos_rays = true;
        if (arg=="--max-steps" && i+1<argc) int_ctl.max_steps = std::max(1, std::stoi(argv[++i]));
        if ((arg=="--step-init" || arg=="--step-size") && i+1<argc) int_ctl.step_init = std::stod(argv[++i]);
        if ((arg=="--integrator-tol" || arg=="--tol") && i+1<argc) {
            explicit_tol = true;
            int_ctl.tol = std::stod(argv[++i]);
        }
        if ((arg=="--camera-spp" || arg=="--spp") && i+1<argc) camera_spp = std::max(1, std::stoi(argv[++i]));
        if (arg=="--semi-analytic" || arg=="--elliptic") solver_mode=RaySolverMode::SEMI_ANALYTIC;
        if (arg=="--elliptic-closed") solver_mode=RaySolverMode::ELLIPTIC_CLOSED;
        if (arg=="--elliptic-fallback-black" || arg=="--elliptic-strict-black")
            elliptic_fallback_black = true;
        if (arg=="--debug-elliptic")
            debug_elliptic = true;
        if (arg=="--anti-fireflies" || arg=="--anti_fireflies")
            anti_fireflies = true;
        if (arg=="--no-anti-fireflies" || arg=="--no-anti_fireflies")
            anti_fireflies = false;
        if (arg=="--intersection-linear" || arg=="--linear-intersection")
            intersection_mode=IntersectionMode::LINEAR;
        if (arg=="--intersection-hermite" || arg=="--hermite-intersection")
            intersection_mode=IntersectionMode::HERMITE;
        if (arg=="--intersection" && i+1<argc) {
            const std::string m = argv[++i];
            if (m=="linear" || m=="lin") intersection_mode=IntersectionMode::LINEAR;
            else if (m=="hermite" || m=="cubic" || m=="event-hermite")
                intersection_mode=IntersectionMode::HERMITE;
            else
                std::cerr << "Warning: unknown --intersection value '" << m
                          << "', using hermite\n";
        }
        if (arg=="--solver-mode" && i+1<argc) {
            const std::string s = argv[++i];
            if (s=="standard") solver_mode=RaySolverMode::STANDARD;
            else if (s=="semi" || s=="semi-analytic" || s=="semi_analytic")
                solver_mode=RaySolverMode::SEMI_ANALYTIC;
            else if (s=="elliptic" || s=="elliptic-closed" || s=="elliptic_closed")
                solver_mode=RaySolverMode::ELLIPTIC_CLOSED;
        }
#if defined(USE_METAL)
        // Shader floating-point mode (audit B1): relaxed (default), safe (the
        // pre-December 2026 frames, ~10x slower), fast.
        if (arg=="--metal-math" && i+1<argc) {
            const std::string m = argv[++i];
            if (m=="safe") metal_set_math(MetalMath::SAFE);
            else if (m=="relaxed") metal_set_math(MetalMath::RELAXED);
            else if (m=="fast") metal_set_math(MetalMath::FAST);
            else std::cerr << "Warning: unknown --metal-math value '" << m << "', using relaxed\n";
        }
#endif
        if (arg=="--metal-kernel" && i+1<argc) {
            const std::string k = argv[++i];
            if (k=="auto") metal_kernel_mode = 0;
            else if (k=="unified" || k=="legacy") metal_kernel_mode = 1;
            else if (k=="single" || k=="single-ray" || k=="single_ray") metal_kernel_mode = 2;
            else if (k=="bundle" || k=="bundles" || k=="ray-bundle" || k=="ray_bundle")
                metal_kernel_mode = 3;
            else {
                std::cerr << "Warning: unknown --metal-kernel value '" << k
                          << "', using auto\n";
                metal_kernel_mode = 0;
            }
        }
        if (arg=="--gpu-fp64" || arg=="--gpu-fp64-on" || arg=="--metal-fp64" || arg=="--cuda-fp64")
            gpu_fp64 = true;
        if (arg=="--no-gpu-fp64" || arg=="--no-cuda-fp64")
            gpu_fp64 = false;
        if (arg=="--bl")       chart=CoordinateChart::BL;
        if (arg=="--ks")       chart=CoordinateChart::KS;
        if (arg=="--gks")      chart=CoordinateChart::GKS;
        if (arg=="--chart" && i+1<argc) {
            const std::string c = argv[++i];
            if (c=="bl" || c=="BL") chart=CoordinateChart::BL;
            else if (c=="ks" || c=="KS") chart=CoordinateChart::KS;
            else if (c=="gks" || c=="GKS") chart=CoordinateChart::GKS;
        }
        if (arg=="--preview")  preview=true;
        if (arg=="--hd")       hd_preview=true;
        if (arg=="--720p")     res_720p=true;
        if (arg=="--2k")       res_2k=true;
        if (arg=="--4k")       res_4k=true;
        if (arg=="--custom-res" && i+2<argc) {
            custom_w=std::stoi(argv[++i]); custom_h=std::stoi(argv[++i]);
        }

        // Single-frame physics
        if (arg=="--bg"       && i+1<argc) bg_path     = argv[++i];
        if (arg=="--sky-exposure" && i+1<argc) sky_exposure = std::max(0.0, std::stod(argv[++i]));
        if (arg=="--bg-mirror") bg_mirror = true;
        if (arg=="--a"        && i+1<argc) arg_a        = std::stod(argv[++i]);
        if (arg=="--disk-sense" && i+1<argc) {
            const std::string v = argv[++i];
            arg_disk_sense = (v=="corotating" || v=="0") ? 0 : (std::stod(v) < 0 ? -1 : 1);
        }
        if (arg=="--disk-out" && i+1<argc) arg_disk_out = std::stod(argv[++i]);
        if (arg=="--theta"    && i+1<argc) arg_theta    = std::stod(argv[++i]);
        if (arg=="--phi"      && i+1<argc) arg_phi      = std::stod(argv[++i]);
        if (arg=="--r-obs"    && i+1<argc) { arg_r_obs = std::stod(argv[++i]); arg_r_obs_set = true; }
        if (arg=="--charge"   && i+1<argc) arg_Q        = std::stod(argv[++i]);
        if (arg=="--lambda"   && i+1<argc) arg_Lam      = std::stod(argv[++i]);
        if (arg=="--fov"      && i+1<argc) arg_fov      = std::stod(argv[++i]);

        // Colorization
        if (arg=="--exposure"   && i+1<argc) cp.exposure   = std::stod(argv[++i]);
        if (arg=="--gamma"      && i+1<argc) cp.gamma      = std::stod(argv[++i]);
        if (arg=="--temp-scale" && i+1<argc) cp.temp_scale = std::stod(argv[++i]);
        if (arg=="--disk-temp-exponent" && i+1<argc) cp.temp_exponent = std::stod(argv[++i]);
        if (arg=="--disk-interstellar-ramp-exponent" && i+1<argc) cp.interstellar_ramp_exponent = std::stod(argv[++i]);
        if (arg=="--disk-brightness" && i+1<argc) cli_disk_brightness = std::stod(argv[++i]);
        if (arg=="--disk-opacity" && i+1<argc) cli_disk_opacity = std::stod(argv[++i]);
        if (arg=="--disk-layers" && i+1<argc) cp.disk_layers = std::max(1, std::min(2, std::stoi(argv[++i])));
        if (arg=="--disk-edge") {
            cp.disk_edge = i+1<argc ? std::stod(argv[++i]) : -1;
            if (!(cp.disk_edge>=0 && cp.disk_edge<=0.5))
                throw std::invalid_argument("Expected --disk-edge <fraction of the disk's width, 0 to 0.5>");
            continue;
        }
        if (arg=="--disk-temperature") {
            cp.disk_temperature = i+1<argc ? std::stod(argv[++i]) : -1;
            if (!(cp.disk_temperature==0 || (cp.disk_temperature>=800 && cp.disk_temperature<=40000)))
                throw std::invalid_argument("Expected --disk-temperature <K of the brightest ring, 800 to 40000, or 0>");
            continue;
        }
        if (arg=="--disk-blackbody")    cp.palette = DiskPalette::BLACKBODY;
        if (arg=="--disk-stratified")   cp.palette = DiskPalette::STRATIFIED;
        if (arg=="--disk-radio")        cp.palette = DiskPalette::RADIO;
        if (arg=="--disk-interstellar") cp.palette = DiskPalette::INTERSTELLAR;
        if (arg=="--legacy-noise")      cp.legacy_noise_hash = true;
        if (arg=="--ring-order-view")   cp.ring_order_view = true;
        if (arg=="--ring-tint")         cp.ring_tint = true;
        if (arg=="--ring-refine" && i+1<argc) cp.ring_refine = std::max(1, std::min(16, std::stoi(argv[++i])));
        if (arg=="--disk-nasa") cp.palette = DiskPalette::INTERSTELLAR_NASA;
        if (arg=="--disk-nasa-symmetric") {
            cp.palette = DiskPalette::INTERSTELLAR_NASA;
            cli_doppler_enabled = false;  // artistic: no approaching side
        }
        if (arg=="--disk-radial-profile" && i+1<argc) {
            const std::string mode = argv[++i];
            if (mode=="physical_nt" || mode=="physical-nt" || mode=="nt")
                cli_disk_radial_profile = DiskRadialProfile::PHYSICAL_NT;
            else
                cli_disk_radial_profile = DiskRadialProfile::PAGE_THORNE;
        }
        if (arg=="--disk-profile-physical-nt" || arg=="--disk-physical-nt")
            cli_disk_radial_profile = DiskRadialProfile::PHYSICAL_NT;
        if (arg=="--disk-profile-page-thorne" || arg=="--disk-page-thorne")
            cli_disk_radial_profile = DiskRadialProfile::PAGE_THORNE;
        if (arg=="--disk-rings"      && i+1<argc) cli_disk_rings      = std::stoi(argv[++i]);
        if (arg=="--disk-sectors"    && i+1<argc) cli_disk_sectors    = std::stoi(argv[++i]);
        if (arg=="--disk-sigma"      && i+1<argc) cli_disk_sigma      = std::stod(argv[++i]);
        if (arg=="--disk-hue-offset" && i+1<argc) cli_disk_hue_offset = std::stod(argv[++i]);
        if (arg=="--disk-interstellar-omega0" && i+1<argc) cli_interstellar_omega0 = std::stod(argv[++i]);
        if (arg=="--disk-interstellar-p" && i+1<argc) cli_interstellar_p = std::stod(argv[++i]);
        if (arg=="--disk-interstellar-artistic-profile") cli_interstellar_physical_profile = false;
        if (arg=="--disk-interstellar-inner-glow") cli_interstellar_inner_glow = true;
        // Setting the falloff only makes sense with the glow on, so imply it.
        if (arg=="--disk-interstellar-inner-falloff" && i+1<argc) {
            cli_interstellar_inner_falloff_scale = std::stod(argv[++i]);
            cli_interstellar_inner_glow = true;
        }
        if (arg=="--disk-interstellar-band-strength" && i+1<argc) cli_interstellar_band_strength = std::stod(argv[++i]);
        if (arg=="--disk-interstellar-band-frequency" && i+1<argc) cli_interstellar_band_frequency = std::stod(argv[++i]);
        if (arg=="--disk-interstellar-band-warp" && i+1<argc) cli_interstellar_band_warp = std::stod(argv[++i]);
        if (arg=="--disk-interstellar-turbulence" && i+1<argc) cli_interstellar_turbulence_strength = std::stod(argv[++i]);
        if (arg=="--disk-interstellar-hdr" && i+1<argc) cli_interstellar_hdr_intensity = std::stod(argv[++i]);
        if (arg=="--disk-interstellar-softness-in" && i+1<argc) cli_interstellar_softness_in_scale = std::stod(argv[++i]);
        if (arg=="--disk-interstellar-softness-out" && i+1<argc) cli_interstellar_softness_out_scale = std::stod(argv[++i]);
        if (arg=="--disk-interstellar-edge-transparency" && i+1<argc) cli_interstellar_edge_transparency = std::stod(argv[++i]);
        if (arg=="--disk-interstellar-outer-r" && i+1<argc) cli_interstellar_outer_r = std::stod(argv[++i]);
        if (arg=="--disk-interstellar-outer-g" && i+1<argc) cli_interstellar_outer_g = std::stod(argv[++i]);
        if (arg=="--disk-interstellar-outer-b" && i+1<argc) cli_interstellar_outer_b = std::stod(argv[++i]);
        if (arg=="--disk-interstellar-time" && i+1<argc) cli_interstellar_time = std::stod(argv[++i]);
        if (arg=="--disk-interstellar-inner-taper" && i+1<argc) cp.interstellar_inner_taper_scale = std::max(1e-6, std::stod(argv[++i]));
        if (arg=="--disk-pt-gaussian-taper" || arg=="--pt-gaussian-taper")
            cli_pt_gaussian_taper = true;
        if (arg=="--disk-no-pt-gaussian-taper" || arg=="--no-pt-gaussian-taper")
            cli_pt_gaussian_taper = false;
        if ((arg=="--disk-pt-taper-sigma-scale" || arg=="--pt-taper-sigma-scale") && i+1<argc)
            cli_pt_taper_sigma_scale = std::stod(argv[++i]);
        if (arg=="--disk-inner-emission-floor" && i+1<argc)
            cli_inner_emission_floor = std::stod(argv[++i]);
        if (arg=="--disk-inner-emission-floor-width" && i+1<argc)
            cli_inner_emission_floor_width = std::stod(argv[++i]);
        if (arg=="--bundle-edge-geometry") cp.bundle_edge_geometry = true;
        if (arg=="--radiance") cp.radiance = true;
        if (arg=="--gpu-geometry") cp.gpu_geometry = true;
        if (arg=="--bundle-edge-grid" && i+1<argc)
            cp.bundle_edge_grid = std::max(1, std::stoi(argv[++i]));
        if (arg=="--disk-nasa-gain" && i+1<argc)
            cp.nasa_gain = std::max(0.0, std::stod(argv[++i]));
        if (arg=="--disk-temp-clamp") cp.temp_redshift_clamp = true;
        if (arg=="--disk-temp-clamp-floor" && i+1<argc) {
            cp.temp_redshift_clamp = true;
            cp.temp_redshift_floor = std::max(0.0, std::stod(argv[++i]));
        }
        if (arg=="--bundle-filter")    cp.bundle_filter = true;
        if (arg=="--no-bundle-filter") cp.bundle_filter = false;
        if (arg=="--bundle-filter-rings" && i+1<argc)
            cp.bundle_filter_rings = std::max(0, std::stoi(argv[++i]));
        if (arg=="--bundle-filter-sigma" && i+1<argc)
            cp.bundle_filter_sigma = std::max(1e-3, std::stod(argv[++i]));
        if (arg=="--bundle-magnification" || arg=="--bundle-magnification-max") {
            std::cerr << "Warning: " << arg << " was removed and does nothing; it dimmed the disk"
                         " to 5%. Use --exposure or --disk-brightness.\n";
            if (arg=="--bundle-magnification-max" && i+1<argc) ++i;
        }
        if (arg=="--no-doppler") cli_doppler_enabled = false;
        if (arg=="--doppler") cli_doppler_enabled = true;
        if (arg=="--doppler-exp" && i+1<argc) cp.doppler_exp = std::max(0.0, std::stod(argv[++i]));
        if (arg=="--zero-torque-taper")    cp.zero_torque_taper = true;
        if (arg=="--no-zero-torque-taper") cp.zero_torque_taper = false;
        if (arg=="--no-radial-term-zero-torque" || arg=="--no-radial-zero-torque")
            cli_radial_term_zero_torque = false;
        if (arg=="--radial-term-zero-torque" || arg=="--radial-zero-torque")
            cli_radial_term_zero_torque = true;
        if (arg=="--no-radial-term-r3" || arg=="--no-radial-r3")
            cli_radial_term_r3_decay = false;
        if (arg=="--radial-term-r3" || arg=="--radial-r3")
            cli_radial_term_r3_decay = true;
        if (arg=="--no-radial-term-relativistic" || arg=="--no-radial-relativistic")
            cli_radial_term_relativistic = false;
        if (arg=="--radial-term-relativistic" || arg=="--radial-relativistic")
            cli_radial_term_relativistic = true;
        if (arg=="--no-radial-term-b-denom" || arg=="--no-radial-b-denom")
            cli_radial_term_b_denom = false;
        if (arg=="--radial-term-b-denom" || arg=="--radial-b-denom")
            cli_radial_term_b_denom = true;
        if (arg=="--nt-taper")
            cli_nt_gaussian_taper = true;
        if (arg=="--no-nt-taper")
            cli_nt_gaussian_taper = false;
        if (arg=="--nt-taper-sigma" && i+1<argc)
            cli_nt_taper_sigma_scale = std::stod(argv[++i]);
        // White hole (renderer/white_hole.hpp): the shadow is light from the
        // past horizon. Kerr only, single ray, CPU.
        if (arg=="--white-hole") cp.white_hole = true;
        if (arg=="--white-hole-temp" && i+1<argc) cp.white_hole_temp = std::stod(argv[++i]);
        if (arg=="--white-hole-glow" && i+1<argc) cp.white_hole_glow = std::stod(argv[++i]);
        if (arg=="--planck-emission")
            cli_planck_emission = true;
        if (arg=="--no-planck-emission")
            cli_planck_emission = false;
        if (arg=="--ring-taper")      cp.radial_ring_taper = true;
        if (arg=="--no-ring-taper")   cp.radial_ring_taper = false;
        if (arg=="--ring-taper-isco") { cp.radial_ring_taper = true; cp.radial_ring_taper_use_isco = true; }
        if (arg=="--ring-taper-r0"    && i+1<argc) { cp.radial_ring_taper_r0 = std::stod(argv[++i]); cp.radial_ring_taper_use_isco = false; }
        if (arg=="--ring-taper-sigma" && i+1<argc) cp.radial_ring_taper_sigma = std::max(1e-6, std::stod(argv[++i]));

        // Wormhole
        if (arg=="--wh-disk-a" || arg=="--wh-disk-b") {
            if (i+11>=argc) throw std::invalid_argument("Expected palette rin rout gain opacity K speed rings sectors sigma turbulence");
            auto& d=wh_disks[arg=="--wh-disk-b"];
            d.enabled=true;
            const std::string palette=argv[++i];
            if (palette=="blackbody") d.palette=DiskPalette::BLACKBODY;
            else if (palette=="stratified") d.palette=DiskPalette::STRATIFIED;
            else if (palette=="interstellar") d.palette=DiskPalette::INTERSTELLAR;
            else throw std::invalid_argument("Invalid wormhole palette");
            auto number=[&](double low,double high) {
                std::string token=argv[++i];
                size_t used=0;
                double v=std::stod(token,&used);
                if (used!=token.size() || !std::isfinite(v) || v<low || v>high)
                    throw std::invalid_argument("Invalid wormhole disk value: "+token);
                return v;
            };
            d.inner=number(.01,1000); d.outer=number(.01,1000);
            d.brightness=number(0,100); d.opacity=number(0,1);
            d.temperature=number(800,40000); d.speed=number(-.95,.95);
            double rings=number(1,512), sectors=number(1,2048);
            if (rings!=std::floor(rings) || sectors!=std::floor(sectors))
                throw std::invalid_argument("Expected integral rings and sectors");
            d.rings=int(rings); d.sectors=int(sectors);
            d.sigma=number(.05,3); d.turbulence=number(0,5);
            continue;
        }
        if (arg=="--wh-tilt-a" || arg=="--wh-tilt-b" || arg=="--wh-mouth-b") {
            const bool mouth = arg=="--wh-mouth-b", b = arg=="--wh-tilt-b";
            const int count = mouth ? 3 : 2;
            if (i+count>=argc)
                throw std::invalid_argument(mouth ? "Expected --wh-mouth-b yaw pitch roll"
                                                  : "Expected "+arg+" tilt azimuth");
            double v[3]{};
            for (int k=0;k<count;++k) {
                const std::string token=argv[++i];
                size_t used=0;
                try { v[k]=std::stod(token,&used); } catch (const std::exception&) { used=0; }
                if (used==0 || used!=token.size() || !(std::abs(v[k])<=360))
                    throw std::invalid_argument("Invalid angle for "+arg+": "+token);
            }
            if (mouth) { std::copy_n(v,3,wh_mouth_b); wh_mouth_given=true; }
            else { wh_disks[b].tilt=v[0]; wh_disks[b].tilt_azimuth=v[1]; wh_tilt_given[b]=true; }
            continue;
        }
        if (arg=="--wh-mass") {
            const std::string token = ++i<argc ? argv[i] : "";
            size_t used=0;
            try { wh_mass=std::stod(token,&used); } catch (const std::exception&) { used=0; }
            if (used==0 || used!=token.size() || !(wh_mass>=0 && wh_mass<=100))
                throw std::invalid_argument("Expected --wh-mass m, from 0 to 100");
            continue;
        }
        if (arg=="--wh-camera") {
            const std::string mode = ++i<argc ? argv[i] : "";
            if (mode!="static" && mode!="carried")
                throw std::invalid_argument("Expected --wh-camera static or carried");
            wh_carried = mode=="carried";
            continue;
        }
        if (arg=="--camera-velocity") {
            double b2=0;
            for (double& b : camera_beta) {
                const std::string token = ++i<argc ? argv[i] : "";
                size_t used=0;
                try { b=std::stod(token,&used); } catch (const std::exception&) { used=0; }
                if (used==0 || used!=token.size()) b=NAN;
                b2 += b*b;
            }
            if (!(b2<=0.99*0.99))
                throw std::invalid_argument("Expected --camera-velocity <r> <theta> <phi>, in units of c and at most 0.99 in all");
            continue;
        }
        if (arg=="--camera-top-speed") {
            const std::string token = ++i<argc ? argv[i] : "";
            size_t used=0;
            try { camera_top_speed=std::stod(token,&used); } catch (const std::exception&) { used=0; }
            if (used==0 || used!=token.size() || !(camera_top_speed>=0 && camera_top_speed<=0.99))
                throw std::invalid_argument("Expected --camera-top-speed <fraction of c, 0 to 0.99>");
            continue;
        }
        if (arg=="--wh-disk-flow" || arg=="--disk-flow") {
            (arg=="--disk-flow" ? bh_texture : wh_texture) = true;
            const std::string flow = ++i<argc ? argv[i] : "";
            if      (flow=="wind")  disk_flow=DiskFlow::WIND;
            else if (flow=="renew") disk_flow=DiskFlow::RENEW;
            else if (flow=="rigid") disk_flow=DiskFlow::RIGID;
            else throw std::invalid_argument("Expected "+arg+" wind, renew or rigid");
            continue;
        }
        if (arg=="--wh-disk-time" || arg=="--disk-time") {
            (arg=="--disk-time" ? bh_texture : wh_texture) = true;
            const std::string token = ++i<argc ? argv[i] : "";
            size_t used=0;
            try { disk_time=std::stod(token,&used); } catch (const std::exception&) { used=0; }
            if (used==0 || used!=token.size() || !(disk_time>=0 && disk_time<=1e6))
                throw std::invalid_argument("Expected "+arg+" <units of M, 0 to 1e6>");
            continue;
        }
        if (arg=="--camera-roll" || arg=="--beam" || arg=="--radio-index" || arg=="--radio-spectrum") {
            const std::string token = ++i<argc ? argv[i] : "";
            double value=0, low=0, high=0;
            const char* what="";
            if      (arg=="--camera-roll")   { low=-360; high=360; what="<degrees anticlockwise>"; }
            else if (arg=="--beam")          { high=1000; what="<width at half height, units of M at the hole, 0 to 1000>"; }
            else if (arg=="--radio-index")   { high=20; what="<fall of the emission with radius, 0 to 20>"; }
            else                             { low=-3; high=3; what="<fall of the emission with frequency, -3 to 3>"; }
            size_t used=0;
            try { value=std::stod(token,&used); } catch (const std::exception&) { used=0; }
            if (used==0 || used!=token.size() || !(value>=low && value<=high))
                throw std::invalid_argument("Expected "+arg+" "+what);
            (arg=="--camera-roll" ? camera_roll : arg=="--beam" ? beam
             : arg=="--radio-index" ? cp.radio_p : cp.radio_alpha) = value;
            continue;
        }
        if (arg=="--time-scale") {
            const std::string token = ++i<argc ? argv[i] : "";
            size_t used=0;
            try { time_scale=std::stod(token,&used); } catch (const std::exception&) { used=0; }
            if (used==0 || used!=token.size() || !(time_scale>0 && time_scale<=1e9))
                throw std::invalid_argument("Expected --time-scale <units of M per second of film, above 0>");
            continue;
        }
        if (arg=="--motion-blur" || arg=="--shutter") {
            const bool samples = arg=="--motion-blur";
            const std::string token = ++i<argc ? argv[i] : "";
            if (samples) blur_auto = token=="auto";
            if (samples && blur_auto) { blur_samples=BLUR_FEWEST; continue; }
            size_t used=0;
            double value=0;
            try { value=std::stod(token,&used); } catch (const std::exception&) { used=0; }
            const bool ok = used!=0 && used==token.size() && (samples ? value>=1 && value<=1024 && value==std::floor(value)
                                                                      : value>0 && value<=1);
            if (!ok) throw std::invalid_argument(samples ? "Expected --motion-blur <instants per frame, 1 to 1024, or auto>"
                                                         : "Expected --shutter <open fraction of a frame, above 0 and at most 1>");
            if (samples) blur_samples=int(value); else shutter=value;
            continue;
        }
        if (arg=="--camera-path") {
            if (++i>=argc) throw std::invalid_argument("Expected --camera-path <file>");
            camera_path_file = argv[i];
            anim_mode = true;
            continue;
        }
        if (arg=="--wh-disk-orbits") {
            const std::string mode = ++i<argc ? argv[i] : "";
            if (mode!="circular" && mode!="prescribed")
                throw std::invalid_argument("Expected --wh-disk-orbits circular or prescribed");
            wh_circular = mode=="circular";
            continue;
        }
        if (arg=="--wh-disk-edge") {
            wh_edge = ++i<argc ? std::stod(argv[i]) : -1;
            if (!(wh_edge>=0 && wh_edge<=0.5))
                throw std::invalid_argument("Expected --wh-disk-edge <fraction of the disk's width, 0 to 0.5>");
            continue;
        }
        if (arg=="--wh-disk-flux") {
            const std::string mode = ++i<argc ? argv[i] : "";
            if (mode!="derived" && mode!="palette")
                throw std::invalid_argument("Expected --wh-disk-flux derived or palette");
            wh_derived_flux = mode=="derived";
            continue;
        }
        if (arg=="--wh-metric") {
            if (++i>=argc || (std::string(argv[i])!="teo-spherical" && std::string(argv[i])!="teo" && std::string(argv[i])!="dneg"))
                throw std::invalid_argument("Expected --wh-metric dneg, teo-spherical or teo");
            wh_spherical = std::string(argv[i])=="teo-spherical";
            wh_teo = wh_spherical || std::string(argv[i])=="teo";
            continue;
        }
        if (arg=="--wh-spin") {
            if (++i>=argc) throw std::invalid_argument("Missing --wh-spin");
            wh_spin = std::stod(argv[i]);
            spin_given = true;
            continue;
        }
        if (arg=="--wormhole")                   arg_spacetime = Spacetime::DNEG_WORMHOLE;
        if (arg=="--wh-throat" && i+1<argc)      arg_wh_rho   = std::stod(argv[++i]);
        if (arg=="--wh-lensing"&& i+1<argc)      arg_wh_M     = std::stod(argv[++i]);
        if (arg=="--wh-tunnel" && i+1<argc)      arg_wh_a     = std::stod(argv[++i]);
        if (arg=="--wh-look"   && i+1<argc)      arg_wh_look  = std::stod(argv[++i]);
        if (arg=="--wh-sky-dist"&& i+1<argc)     arg_wh_sky   = std::stod(argv[++i]);
        if (arg=="--bg-b"      && i+1<argc)      bg_b_path    = argv[++i];

        // Two-phase modes
        if (arg=="--geo-only")             geo_only  = true;
        if (arg=="--geo-file" && i+1<argc) geo_file  = argv[++i];
        if (arg=="--color-only"&& i+1<argc){ color_only=true; geo_file=argv[++i]; }
        if (arg=="--npy"      && i+1<argc) npy_prefix = argv[++i];

        // Bake mode (batch stdin loop: one process, many frames)
        if (arg=="--bake-mode") bake_mode = true;

        // Animation
        if (arg=="--anim")                   anim_mode=true;
        if (arg=="--frames"   && i+1<argc)   { anim_frames=std::stoi(argv[++i]); anim_frames_given=true; }
        if (arg=="--fps"      && i+1<argc)   anim_fps=std::stoi(argv[++i]);
        if (arg=="--crf"      && i+1<argc)   anim_crf=std::stoi(argv[++i]);
        if (arg=="--ease")                   anim_ease=true;
        if (arg=="--keep-frames")            anim_keep_frames=true;
        if (arg=="--resume")                 anim_resume=true;
        if (arg=="--no-encode")              anim_no_encode=true;
        if (arg=="--orbits"   && i+1<argc)   anim_orbits=std::stod(argv[++i]);
        if (arg=="--output"   && i+1<argc)   anim_output=argv[++i];
        if (arg=="--out-dir"  && i+1<argc)   arg_out_dir=argv[++i];
        if (arg=="--frames-dir"&&i+1<argc)   anim_frames_dir=argv[++i];
        if (arg=="--theta-start"    &&i+1<argc) anim_theta_start    =std::stod(argv[++i]);
        if (arg=="--theta-end"      &&i+1<argc) anim_theta_end      =std::stod(argv[++i]);
        if (arg=="--phi-start"      &&i+1<argc) anim_phi_start      =std::stod(argv[++i]);
        if (arg=="--phi-end"        &&i+1<argc) anim_phi_end        =std::stod(argv[++i]);
        if (arg=="--r-start"        &&i+1<argc) anim_r_start        =std::stod(argv[++i]);
        if (arg=="--r-end"          &&i+1<argc) anim_r_end          =std::stod(argv[++i]);
        if (arg=="--a-start"        &&i+1<argc) anim_a_start        =std::stod(argv[++i]);
        if (arg=="--a-end"          &&i+1<argc) anim_a_end          =std::stod(argv[++i]);
        if (arg=="--disk-out-start" &&i+1<argc) anim_disk_out_start =std::stod(argv[++i]);
        if (arg=="--disk-out-end"   &&i+1<argc) anim_disk_out_end   =std::stod(argv[++i]);
    }

    cp.disk_brightness = std::max(0.0, cli_disk_brightness);
    cp.disk_opacity = clamp(cli_disk_opacity, 0.0, 1.0);
    cp.radial_profile = cli_disk_radial_profile;
    cp.page_thorne_gaussian_taper = cli_pt_gaussian_taper;
    cp.page_thorne_taper_sigma_scale = std::max(1.0e-6, cli_pt_taper_sigma_scale);
    cp.nt_gaussian_taper = cli_nt_gaussian_taper;
    cp.nt_taper_sigma_scale = std::max(1.0e-6, cli_nt_taper_sigma_scale);
    cp.planck_emission = cli_planck_emission;
    cp.inner_emission_floor = std::max(0.0, cli_inner_emission_floor);
    cp.inner_emission_floor_width = clamp(cli_inner_emission_floor_width, 1.0e-4, 2.0);
    cp.doppler_enabled = cli_doppler_enabled;
    cp.disk_sense = arg_disk_sense;   // the colour phase's copy of FrameParams::disk_sense
    cp.radial_term_zero_torque = cli_radial_term_zero_torque;
    cp.radial_term_r3_decay = cli_radial_term_r3_decay;
    cp.radial_term_relativistic = cli_radial_term_relativistic;
    cp.radial_term_b_denom = cli_radial_term_b_denom;

    if (cp.palette == DiskPalette::STRATIFIED) {
        cp.disk_rings = std::max(1, cli_disk_rings);
        cp.disk_sectors = std::max(1, cli_disk_sectors);
        cp.disk_sigma = std::max(0.01, cli_disk_sigma);
        cp.disk_hue_offset = std::fmod(cli_disk_hue_offset, 1.0);
        if (cp.disk_hue_offset < 0.0) cp.disk_hue_offset += 1.0;
    }
    if (cp.palette == DiskPalette::INTERSTELLAR) {
        cp.interstellar_omega0 = std::max(1.0e-4, cli_interstellar_omega0);
        cp.interstellar_p = std::max(0.1, cli_interstellar_p);
        cp.interstellar_inner_falloff_scale = std::max(1.0e-4, cli_interstellar_inner_falloff_scale);
        cp.interstellar_inner_glow = cli_interstellar_inner_glow;
        cp.interstellar_physical_profile = cli_interstellar_physical_profile;
        cp.interstellar_band_strength = std::max(0.0, cli_interstellar_band_strength);
        cp.interstellar_band_frequency = std::max(0.0, cli_interstellar_band_frequency);
        cp.interstellar_band_warp = std::max(0.0, cli_interstellar_band_warp);
        cp.interstellar_turbulence_strength = std::max(0.0, cli_interstellar_turbulence_strength);
        cp.interstellar_hdr_intensity = std::max(0.0, cli_interstellar_hdr_intensity);
        cp.interstellar_softness_in_scale = std::max(0.0, cli_interstellar_softness_in_scale);
        cp.interstellar_softness_out_scale = std::max(0.0, cli_interstellar_softness_out_scale);
        cp.interstellar_edge_transparency = clamp(cli_interstellar_edge_transparency, 0.0, 1.0);
        cp.interstellar_outer_r = clamp(cli_interstellar_outer_r, 0.0, 1.0);
        cp.interstellar_outer_g = clamp(cli_interstellar_outer_g, 0.0, 1.0);
        cp.interstellar_outer_b = clamp(cli_interstellar_outer_b, 0.0, 1.0);
        cp.interstellar_time = cli_interstellar_time;
    }

    // ── Background ───────────────────────────────────────────
    int_ctl.max_steps = std::max(1, int_ctl.max_steps);
    int_ctl.step_init = std::max(1e-10, int_ctl.step_init);
    int_ctl.tol = std::max(1e-10, int_ctl.tol);
    camera_spp = std::max(1, camera_spp);

    BackgroundImage bg;
    bg.mirror = bg_mirror;
    bg.sky_exposure = sky_exposure;
    if (!bg_path.empty()) {
        if (bg.load(bg_path.c_str()))
            std::cout << "Background: " << bg_path
                      << " (" << bg.w << "x" << bg.h << (bg.hdr ? ", HDR" : "") << ")\n";
        else
            std::cerr << "Warning: cannot load background '" << bg_path << "'\n";
    }

    BackgroundImage bg_b_img;
    bg_b_img.mirror = bg_mirror;
    bg_b_img.sky_exposure = sky_exposure;
    if (!bg_b_path.empty()) {
        if (bg_b_img.load(bg_b_path.c_str()))
            std::cout << "Background B (Universe B): " << bg_b_path
                      << " (" << bg_b_img.w << "x" << bg_b_img.h << ")\n";
        else
            std::cerr << "Warning: cannot load --bg-b background '" << bg_b_path << "'\n";
    }
    const BackgroundImage* bg_b = bg_b_img.px.empty() ? nullptr : &bg_b_img;

    if (wh_carried && arg_spacetime!=Spacetime::DNEG_WORMHOLE)
        throw std::invalid_argument("--wh-camera requires --wormhole");
    const bool camera_moves = camera_top_speed>0 || camera_beta[0]!=0 || camera_beta[1]!=0 || camera_beta[2]!=0;
    const bool wormhole = arg_spacetime==Spacetime::DNEG_WORMHOLE;
    if (bh_texture && wormhole)
        throw std::invalid_argument("--disk-flow and --disk-time are the black hole's: a wormhole takes --wh-disk-flow and --wh-disk-time");
    if (bh_texture && (cp.palette==DiskPalette::BLACKBODY || cp.palette==DiskPalette::STRATIFIED))
        throw std::invalid_argument("--disk-flow and --disk-time need a palette with a texture: --disk-interstellar, --disk-nasa or --disk-radio");
    if ((cp.palette==DiskPalette::RADIO || camera_roll!=0 || beam>0) && (wormhole || use_bundles))
        throw std::invalid_argument("--disk-radio, --camera-roll and --beam are for a black hole, without --bundles");
    if ((cp.palette==DiskPalette::RADIO || camera_roll!=0 || beam>0 || bh_texture) && int_ctl.kokkos_rays)
        throw std::invalid_argument("--disk-radio, --disk-time, --disk-flow, --camera-roll and --beam do not work with --kokkos-rays");
    if (color_only && (camera_roll!=0 || beam>0))
        throw std::invalid_argument("--camera-roll and --beam need the rays traced again, not --color-only");
    if (cp.palette==DiskPalette::RADIO && (cp.ring_tint || cp.white_hole))
        throw std::invalid_argument("--disk-radio does not work with --ring-tint or --white-hole");
    if (cp.palette==DiskPalette::RADIO || beam>0) cp.radiance = true;   // light that adds up
    if (bh_texture) {
        cp.disk_moves = true;
        cp.disk_time = disk_time;
        cp.disk_flow = disk_flow.value_or(time_scale>0 ? DiskFlow::RENEW : DiskFlow::WIND);
        // The mean of RENEW's patches has 1/sqrt(2) of the contrast of one.
        if (cp.disk_flow==DiskFlow::RENEW) cp.interstellar_turbulence_strength *= std::sqrt(2.);
        // The legacy sense 0 follows the spin, and the texture must know which way that is.
        if (arg_disk_sense==0) cp.disk_sense = arg_disk_sense = arg_a<0 ? -1 : 1;
    }
    if (wh_texture && !wormhole)
        throw std::invalid_argument("--wh-disk-flow and --wh-disk-time require --wormhole");
    // The physical clock runs long enough to wind the texture up into threads.
    for (auto& d : wh_disks) d.flow=disk_flow.value_or(time_scale>0 ? DiskFlow::RENEW : DiskFlow::WIND);
    if (time_scale>0 && !anim_mode)
        throw std::invalid_argument("--time-scale is for animations: --anim or --camera-path");
    if (time_scale>0 && camera_moves)
        throw std::invalid_argument("--time-scale sets the camera's speed: leave out --camera-top-speed and --camera-velocity");
    if ((camera_moves || time_scale>0) && int_ctl.kokkos_rays)
        throw std::invalid_argument("A moving camera does not work with --kokkos-rays");
    if (camera_moves && arg_spacetime==Spacetime::DNEG_WORMHOLE
        && (geo_only || !geo_file.empty() || !npy_prefix.empty()))
        throw std::invalid_argument("A moving camera at a wormhole has no geometry export");
    if (blur_samples>0 && !anim_mode)
        throw std::invalid_argument("--motion-blur is for animations: --anim or --camera-path");
    if (shutter>0 && blur_samples<2)
        throw std::invalid_argument("--shutter requires --motion-blur with at least 2 instants");
    if (shutter<0) shutter=0.5;
    if (camera_top_speed>0 && camera_path_file.empty())
        throw std::invalid_argument("--camera-top-speed requires --camera-path; use --camera-velocity for one frame");
    if (camera_moves && camera_top_speed==0 && !camera_path_file.empty())
        throw std::invalid_argument("--camera-path moves the camera itself: give --camera-top-speed, not --camera-velocity");
    if (wh_mouth_given && arg_spacetime!=Spacetime::DNEG_WORMHOLE)
        throw std::invalid_argument("--wh-mouth-b requires --wormhole");
    if ((cp.disk_edge>0 || cp.disk_temperature>0) && arg_spacetime==Spacetime::DNEG_WORMHOLE)
        throw std::invalid_argument("--disk-edge and --disk-temperature are the black hole's: a wormhole takes --wh-disk-edge and the temperature in --wh-disk-a/b");
    if (cp.disk_edge>0 && use_bundles)
        throw std::invalid_argument("--disk-edge does not work with --bundles: a beam is not followed behind the disk");
    if (wh_mass>0 && (arg_spacetime!=Spacetime::DNEG_WORMHOLE || wh_teo || wh_mass>5*arg_wh_rho))
        throw std::invalid_argument("--wh-mass requires --wormhole with the DNEG metric, and at most 5 throat radii");
    if (wh_derived_flux && !wh_circular)
        throw std::invalid_argument("--wh-disk-flux derived requires --wh-disk-orbits circular");
    for (auto& disk:wh_disks) { disk.derived_flux = wh_derived_flux; disk.edge = wh_edge; }
    if (wh_circular) {
        if (!(wh_mass>0))
            throw std::invalid_argument("--wh-disk-orbits circular requires --wh-mass: without a potential nothing orbits");
        DnegParams dneg{arg_wh_rho,arg_wh_a,arg_wh_M,false,0,false,wh_mass};
        dneg.drag = dneg_drag(dneg,wh_spin);
        for (int side=0;side<2;++side) if (wh_disks[side].enabled) {
            const double asked=wh_disks[side].inner;
            wormhole_circular_orbits(wh_disks[side],dneg,side);
            std::cout << "Disk " << "AB"[side] << ": circular orbits, r_in=" << wh_disks[side].inner
                      << (wh_disks[side].inner>asked ? " (ISCO)" : "") << " v_in=" << wh_disks[side].speed << "\n";
        }
    }
    for (int side=0;side<2;++side) if (wh_tilt_given[side] && !wh_disks[side].enabled)
        throw std::invalid_argument(side ? "--wh-tilt-b requires --wh-disk-b" : "--wh-tilt-a requires --wh-disk-a");
    for (const auto& disk:wh_disks) if (disk.enabled) {
        if (arg_spacetime!=Spacetime::DNEG_WORMHOLE || int_ctl.kokkos_rays ||
            geo_only || !geo_file.empty() || !npy_prefix.empty() || cp.gpu_geometry)
            throw std::invalid_argument("Wormhole disks require --wormhole, without --kokkos-rays or geometry export");
        if (!(arg_wh_rho>0 && disk.inner>arg_wh_rho && disk.outer>disk.inner))
            throw std::invalid_argument("Expected throat < inner radius < outer radius");
    }
    if (spin_given && !wh_teo && int_ctl.kokkos_rays)
        throw std::invalid_argument("--wh-spin with the DNEG metric runs on the CPU only, not with --kokkos-rays");
    if ((spin_given && arg_spacetime != Spacetime::DNEG_WORMHOLE) || (wh_teo && arg_spacetime != Spacetime::DNEG_WORMHOLE)
        || !std::isfinite(wh_spin) || std::abs(wh_spin)>1
        || (wh_teo && (!std::isfinite(arg_wh_rho) || arg_wh_rho<=0)))
        throw std::invalid_argument("--wh-metric teo and --wh-spin require --wormhole, positive throat and spin in [-1,1]");
    if (arg_spacetime == Spacetime::DNEG_WORMHOLE && !wh_teo && wh_spin != 0) {
        DnegParams dneg{arg_wh_rho,arg_wh_a,arg_wh_M,false,0,false,wh_mass};
        dneg.drag = dneg_drag(dneg,wh_spin);
        const double speed = dneg_drag_speed(dneg);
        if (speed > 0.5)
            std::cerr << "Warning: --wh-spin " << wh_spin << " drags space at " << speed
                      << " c near the throat. This metric holds for slow rotation (well below 1 c);"
                         " the image is not physically reliable.\n";
    }
    // ── Derived constants ────────────────────────────────────
    const double M_bh=1.0;
    const double Q_bh=arg_Q, Lam=arg_Lam;
    if (int_ctl.kokkos_rays && use_bundles &&
        (chart != CoordinateChart::BL || arg_spacetime != Spacetime::KNDS ||
         cp.white_hole || cp.bundle_edge_geometry || intg == Integrator::DOPRI5))
        throw std::runtime_error("Kokkos bundles require --bl --rk4, no white hole or --bundle-edge-geometry");
    if (cp.white_hole) {
        if (arg_spacetime != Spacetime::KNDS || std::abs(Q_bh) > 1e-15 || std::abs(Lam) > 1e-15) {
            std::cerr << "Error: --white-hole needs a Kerr hole (no --wormhole, --charge or --lambda)\n";
            return 1;
        }
        if (use_bundles) {
            std::cerr << "Info: --white-hole traces single rays; ignoring --bundles.\n";
            use_bundles = false;
            anti_fireflies = false;
        }
    }
    if (chart == CoordinateChart::GKS && use_bundles && std::abs(Lam) > 1e-15) {
        std::cerr << "Info: GKS + Lambda != 0 disables ray bundles in this build; running single-ray mode.\n";
        use_bundles = false;
        anti_fireflies = false;
    }

    // In bake mode, default to 320×180 if no explicit resolution was given
    if (bake_mode && !custom_w && !custom_h &&
        !preview && !hd_preview && !res_720p && !res_2k && !res_4k) {
        custom_w = 320; custom_h = 180;
    }

    const int W = custom_w ? custom_w : res_4k ? 3840 : res_2k ? 2560
                : res_720p ? 1280 : hd_preview ? 854 : preview ? 480 : 1920;
    const int H = custom_h ? custom_h : res_4k ? 2160 : res_2k ? 1440
                : res_720p ? 720  : hd_preview ? 480 : preview ? 270 : 1080;
    checked_pixel_count(uint32_t(W), uint32_t(H));
    // Videos up to 4K (4096 for the cinema format), single images up to 16K; either way up.
    const int longer=std::max(W,H), shorter=std::min(W,H);
    if (anim_mode && (longer>4096 || shorter>2160))
        throw std::invalid_argument("A video is at most 4K (4096x2160): larger sizes are for single images");
    if (longer>16384 || size_t(W)*size_t(H)>size_t(15360)*8640)
        throw std::invalid_argument("An image is at most 16K (15360x8640 pixels, 16384 on a side)");

    const double default_r_obs = 60.0;
    // A signed radial coordinate (wormhole l) allows an observer on the far side;
    // Boyer-Lindquist r_obs must stay positive.
    const double base_r_obs = arg_r_obs_set
        ? (spacetime_traits(arg_spacetime).signed_radius ? arg_r_obs : std::max(arg_r_obs, 1.0))
        : default_r_obs;

    const char* res_tag = res_4k ? "4k" : res_2k ? "2k" : custom_w ? "custom"
                        : res_720p ? "720p" : hd_preview ? "hd" : preview ? "preview"
                        : use_bundles ? "bundles" : "trace";

    // ── COLOR-ONLY mode ──────────────────────────────────────
    if (int_ctl.kokkos_rays) {
#ifndef KT_USE_KOKKOS
        throw std::runtime_error("--kokkos-rays requires -DKERRTRACE_KOKKOS=ON");
#else
        if (chart == CoordinateChart::KS && std::abs(Lam) > 1e-15)
            throw std::runtime_error("Kokkos KS requires Lambda=0; use --gks or --bl");
        if (arg_spacetime == Spacetime::DNEG_WORMHOLE &&
            (solver_mode != RaySolverMode::STANDARD || Q_bh != 0 || Lam != 0))
            throw std::runtime_error("Kokkos wormhole requires standard wormhole integration without charge or Lambda");
        if (color_only ||
            select_solver_mode(solver_mode, use_bundles, resolve_runtime_chart_cpu(chart, Lam, use_bundles),
                               Q_bh, Lam).fallback ||
            (arg_spacetime == Spacetime::DNEG_WORMHOLE && cp.ring_refine > 1) || intersection_mode != IntersectionMode::HERMITE)
            throw std::runtime_error("--kokkos-rays requires a compatible solver/chart, Hermite, no wormhole ring refinement");
        std::cerr << "Experimental Kokkos rays: " << Kokkos::DefaultExecutionSpace::name() << "\n";
#endif
    }
    if (color_only) {
        if (geo_file.empty()) {
            std::cerr << "Error: --color-only requires a .kgeo file path\n";
            return 1;
        }
        std::vector<GeoPixel> geo;
        KGeoMeta meta;
        KGeoProvenance provenance;
        if (!load_kgeo(geo_file.c_str(), geo, meta, &provenance)) {
            std::cerr << "Error: cannot load " << geo_file << "\n"; return 1;
        }
        warn_kgeo_visibility(provenance, cp);
        // The disk's sense belongs to the geometry: take it from the file.
        if (const std::string* sense = provenance.find("metric.disk_sense"))
            cp.disk_sense = std::stoi(*sense);
        if (!npy_prefix.empty()) {
            if (!write_kgeo_npy(npy_prefix, geo, meta, provenance)) return 1;
            std::cout << "NumPy saved: " << npy_prefix << ".npy\n";
        }
        int gW=(int)meta.W, gH=(int)meta.H;
        std::cout << "Loaded: " << geo_file << "  " << gW << "x" << gH
                  << "  a=" << meta.a_bh << "  r_isco=" << meta.r_isco << "\n"
                  << "ColorParams: exposure=" << cp.exposure
                  << " gamma=" << cp.gamma
                  << " temp_scale=" << cp.temp_scale
                  << " disk_brightness=" << cp.disk_brightness
                  << " radial_profile=" << disk_radial_profile_name(cp.radial_profile)
                  << " radial_terms={zt:" << (cp.radial_term_zero_torque ? "on" : "off")
                  << ",r3:" << (cp.radial_term_r3_decay ? "on" : "off")
                  << ",rel:" << (cp.radial_term_relativistic ? "on" : "off")
                  << ",b:" << (cp.radial_term_b_denom ? "on" : "off")
                  << "}"
                  << " doppler=" << (cp.doppler_enabled ? "on" : "off")
                  << "\n";

        std::vector<RGB> image;
        if (cp.palette == DiskPalette::RADIO) {   // its layers add up in light
            for (const auto& s : colorize_light(geo, gW, gH, cp, bg, meta.M_bh, meta.a_bh, meta.r_isco,
                                                meta.r_disk_in, meta.r_disk_out))
                image.push_back(display_light(s, cp));
        } else image = colorize_buffer(geo, gW, gH, cp, bg, meta.M_bh, meta.a_bh, meta.r_isco,
                                       meta.r_disk_in, meta.r_disk_out);

        std::time_t now=std::time(nullptr); char ts[32];
        std::strftime(ts,sizeof(ts),"%Y%m%d-%H%M%S",std::localtime(&now));
        std::string base = geo_file;
        // Remove .kgeo extension for the output name
        if (base.size()>5 && base.substr(base.size()-5)==".kgeo")
            base=base.substr(0,base.size()-5);
        std::string outfile = base + "_recolor_" + ts + ".png";
        write_png(outfile.c_str(), image, gW, gH);
        std::cout << "Saved: " << outfile << "\n";
        return 0;
    }

    // Where the outputs go: --out-dir, else $KERRTRACE_OUT_DIR, else the
    // directory compiled in (the repository's out/; empty for an installed
    // binary, which then writes to the current directory).
    const char* env_out_dir = std::getenv("KERRTRACE_OUT_DIR");
    std::string out_dir = !arg_out_dir.empty() ? arg_out_dir
                        : (env_out_dir && *env_out_dir) ? std::string(env_out_dir)
                        : std::string(OUT_DIR);
    if (out_dir.empty()) out_dir = ".";
    // A fresh checkout has no out/ directory (render outputs are gitignored).
    std::filesystem::create_directories(out_dir);

    // ── Helper: build timestamp ───────────────────────────────
    auto make_ts = []()->std::string {
        std::time_t now=std::time(nullptr); char ts[32];
        std::strftime(ts,sizeof(ts),"%Y%m%d-%H%M%S",std::localtime(&now));
        return ts;
    };

    auto effective_chart_for_naming = [&](CoordinateChart requested)->CoordinateChart {
        CoordinateChart eff = resolve_runtime_chart_gpu(requested, Lam);
        if (eff == CoordinateChart::KS && std::abs(Lam) > 1e-15)
            eff = CoordinateChart::BL;
        return eff;
    };
    BackendRequest backend_request{arg_spacetime, chart, solver_mode, intg, use_bundles,
                                         Q_bh, Lam, gpu_fp64, geo_only || !geo_file.empty() || !npy_prefix.empty(), camera_moves, wh_teo};
    // Plan first: a CPU default must never disqualify an eligible GPU.
    if (arg_spacetime == Spacetime::KNDS && chart == CoordinateChart::KS &&
        solver_mode == RaySolverMode::STANDARD && !use_bundles &&
        std::abs(Q_bh) <= 1e-15 && std::abs(Lam) <= 1e-15 &&
        std::string(planned_backend(backend_request, cp, geo_only)) == "cpu") {
        if (!explicit_integrator) intg = Integrator::DOPRI5;
        if (!explicit_tol && intg == Integrator::DOPRI5) int_ctl.tol = 1e-9;
        backend_request.intg = intg;
    }
    // DNEG has its own integrator, whatever --rk4 or --dopri5 say.
    const bool dneg = arg_spacetime == Spacetime::DNEG_WORMHOLE && !wh_teo;
    if (dneg && !explicit_tol) int_ctl.tol = 1e-9;
    auto integration_mode_tag = [&]()->std::string {
        const CoordinateChart eff_chart = effective_chart_for_naming(chart);
        const char* out_chart_tag = (chart == CoordinateChart::GKS)
            ? chart_tag(CoordinateChart::GKS)
            : chart_tag(eff_chart);
        const SolverSelection sel = select_solver_mode(
            solver_mode, use_bundles, eff_chart, Q_bh, Lam);

        if (use_bundles)
            return std::string(out_chart_tag) + "-ray-bundle";

        if (sel.effective == RaySolverMode::SEMI_ANALYTIC)
            return std::string(out_chart_tag) + "-semi-analytic";
        if (sel.effective == RaySolverMode::ELLIPTIC_CLOSED) {
            std::string tag = std::string(out_chart_tag) + "-elliptic-closed";
            if (elliptic_fallback_black) tag += "-fallback-black";
            return tag;
        }

        const char* intg_tag = intg == Integrator::RK4_DOUBLING ? "rk4" : "dopri5";
        return std::string(out_chart_tag) + "-standard-" + intg_tag;
    };
    const std::string mode_tag = integration_mode_tag();
    const std::string backend_tag = int_ctl.kokkos_rays ? ray_backend_label(int_ctl)
        : planned_backend(backend_request, cp, geo_only);
    const std::string fp64_tag = gpu_fp64 ? "_gpufp64req" : "";
    const std::string spp_tag = (camera_spp > 1) ? ("_spp" + std::to_string(camera_spp)) : "";
    const std::string mode_backend_tag = mode_tag + "_" + backend_tag + fp64_tag + spp_tag;

    // ── SINGLE FRAME mode / BAKE mode ───────────────────────────
    RenderOptions options;
    options.use_bundles = use_bundles;
    options.solver_mode = solver_mode;
    options.chart = chart;
    options.intg = intg;
    options.ctl = int_ctl;
    options.camera_spp = camera_spp;
    options.M_bh = M_bh;
    options.Q_bh = Q_bh;
    options.Lam = Lam;
    options.intersection_mode = intersection_mode;
    options.metal_kernel_mode = metal_kernel_mode;
    options.gpu_fp64 = gpu_fp64;
    options.elliptic_fallback_black = elliptic_fallback_black;
    options.anti_fireflies = anti_fireflies;
    options.cp = cp;
    options.debug_elliptic = debug_elliptic;
    options.beam = beam;
    options.bg_b = bg_b;

    // Everything the command line says about a frame; an animation then moves it.
    FrameParams base_frame;
    base_frame.a = arg_a; base_frame.theta = arg_theta; base_frame.phi = arg_phi;
    base_frame.disk_sense = arg_disk_sense;   // fixed sense: a may cross 0 without the disk turning round
    base_frame.r_obs = base_r_obs*M_bh; base_frame.disk_out = arg_disk_out*M_bh;
    base_frame.fov = arg_fov;
    base_frame.spacetime = arg_spacetime;
    std::copy_n(wh_disks,2,base_frame.wh_disks);
    std::copy_n(wh_mouth_b,3,base_frame.wh_mouth_b);
    base_frame.wh_mass = wh_mass;
    base_frame.wh_time = base_frame.disk_time = disk_time;
    base_frame.camera_roll = camera_roll;
    base_frame.wh_teo = wh_teo;
    base_frame.wh_spherical = wh_spherical;
    base_frame.wh_spin = wh_spin;
    base_frame.wh_rho = arg_wh_rho;
    base_frame.wh_a_tunnel = arg_wh_a;
    base_frame.wh_M_lens = arg_wh_M;
    base_frame.wh_look_deg = arg_wh_look;
    base_frame.wh_carried = wh_carried;
    std::copy_n(camera_beta,3,base_frame.camera_beta);
    base_frame.wh_sky_dist = arg_wh_sky;

    if (!anim_mode) {
        FrameParams fp = base_frame;

        // ── BAKE mode: read (theta phi) pairs from stdin, render each frame ──
        if (bake_mode) {
            // Suppress verbose output; only "Saved: <path>" goes to stdout.
            // Render each frame as it arrives, then flush stdout.
            std::string line;
            while (std::getline(std::cin, line)) {
                if (line.empty()) continue;
                double bake_theta = fp.theta, bake_phi = fp.phi;
                std::istringstream iss(line);
                if (!(iss >> bake_theta >> bake_phi)) continue;
                fp.theta = bake_theta;
                fp.phi   = bake_phi;

                auto image = render_image(W, H, fp, bg, options);

                std::cout << "Backend used: " << last_render_backend << "\n";
                const std::string actual_mode_backend = mode_tag + "_" + last_render_backend + fp64_tag + spp_tag;
                std::string ts_str = make_ts();
                std::string outfile = out_dir+"/"+res_tag
                                    +"_"+std::to_string(W)+"x"+std::to_string(H)
                                    +"_"+actual_mode_backend
                                    +"_"+ts_str+".png";
                write_png(outfile.c_str(), image, W, H);
                std::cout << "Saved: " << outfile << "\n";
                std::cout.flush();
            }
            return 0;
        }

        const bool is_wormhole = (fp.spacetime == Spacetime::DNEG_WORMHOLE);
        if (is_wormhole) {
            if (wh_teo) std::cout << (wh_spherical ? "Teo spherical" : "Teo original") << " Wormhole spin=" << wh_spin << " rho=" << fp.wh_rho << " l_obs=" << fp.r_obs << "\n";
            else std::cout << "DNEG Wormhole  ρ=" << fp.wh_rho
                      << " a=" << fp.wh_a_tunnel
                      << " M_lens=" << fp.wh_M_lens
                      << (fp.wh_spin != 0 ? " spin=" + std::to_string(fp.wh_spin) : "") << "\n"
                      << "  throat_r=" << fp.wh_rho
                      << "  l_obs=" << fp.r_obs << "\n";
        } else {
            KNdSMetric g_info(M_bh,fp.a,Q_bh,Lam,fp.disk_sense);
            std::cout << "KNdS  M=" << M_bh << " a=" << fp.a
                      << " Q=" << Q_bh << " Λ=" << Lam << "\n"
                      << "  r₊=" << g_info.r_horizon()
                      << "  r_ISCO=" << g_info.r_isco() << "\n";
        }
        std::cout << "Mode: " << (is_wormhole?"wormhole":use_bundles?"ray bundles":"single ray")
                  << "  chart=" << (is_wormhole ? "wormhole" : chart_label(chart))
                  << "  " << (dneg?"DOP853":intg==Integrator::DOPRI5&&!is_wormhole?"DOPRI5":"RK4-doubling")
                  << "  " << solver_mode_name(solver_mode)
                  << "  backend=" << backend_tag
                  << "  intersection=" << intersection_mode_name(intersection_mode)
                  << "  elliptic-fallback-black=" << (elliptic_fallback_black ? "on" : "off")
                  << "  anti-fireflies=" << (anti_fireflies ? "on" : "off")
                  << "  max-steps=" << int_ctl.max_steps
                  << "  step-init=" << int_ctl.step_init
                  << "  tol=" << int_ctl.tol
                  << "  camera-spp=" << camera_spp
                  << "  gpu-fp64=" << (gpu_fp64 ? "on" : "off")
#if defined(USE_METAL)
                  << "  metal-kernel="
                  << metal_kernel_mode_name(static_cast<MetalKernelMode>(metal_kernel_mode))
                  << "  metal-math=" << metal_math_name(metal_math())
#endif
                  << "  " << W << "x" << H << "\n"
                  << "ColorParams: exp=" << cp.exposure
                  << " γ=" << cp.gamma
                  << " T×=" << cp.temp_scale
                  << " diskB×=" << cp.disk_brightness
                  << " diskOpacity=" << cp.disk_opacity
                  << " diskEdge=" << cp.disk_edge
                  << " diskT=" << cp.disk_temperature
                  << " radialProfile=" << disk_radial_profile_name(cp.radial_profile)
                  << " radialTerms={zt:" << (cp.radial_term_zero_torque ? "on" : "off")
                  << ",r3:" << (cp.radial_term_r3_decay ? "on" : "off")
                  << ",rel:" << (cp.radial_term_relativistic ? "on" : "off")
                  << ",b:" << (cp.radial_term_b_denom ? "on" : "off")
                  << "}"
                  << " innerFloor=" << cp.inner_emission_floor
                  << " innerFloorW=" << cp.inner_emission_floor_width
                  << " doppler=" << (cp.doppler_enabled ? "on" : "off")
                  << "\n";

        double t0=get_time();

        if (geo_only) {
            // Phase 1 only: trace and save .kgeo. With --gpu-geometry Metal
            // traces it; the colour it also makes is dropped.
            KGeoMeta meta;
            std::vector<GeoPixel> geo;
            const char* geo_backend = ray_backend_label(int_ctl);
            if (backend_tag == "gpu-metal-geo") {
                auto geometry = options;
                geometry.camera_spp = 1;
                geometry.geo_out = &geo;
                geometry.geo_meta_out = &meta;
                geometry.debug_elliptic = false;
                geometry.bg_b = nullptr;
                render_image(W, H, fp, bg, geometry);
                geo_backend = last_render_backend;
            } else {
                geo = trace_geodesics(W, H, fp, use_bundles, solver_mode, chart, intg,
                                      int_ctl, 0.0, 0.0, M_bh, Q_bh, Lam, &cp, &meta);
            }
            double elapsed=get_time()-t0;
            std::cout << "Trace: " << elapsed << "s  ("
                      << std::fixed << std::setprecision(1)
                      << W*H/elapsed/1e3 << " kpix/s)\n";

            const KGeoProvenance prov = kgeo_provenance(W, H, fp, use_bundles, solver_mode, chart,
                                                        intg, int_ctl, M_bh, Q_bh, Lam, cp, geo_backend);
            // --npy alone writes no .kgeo: the NumPy file replaces it.
            if (!geo_file.empty() || npy_prefix.empty()) {
                std::string kgeo_path = geo_file.empty()
                    ? out_dir+"/"+res_tag
                      +"_"+std::to_string(W)+"x"+std::to_string(H)
                      +"_"+mode_backend_tag
                      +"_"+make_ts()+".kgeo"
                    : geo_file;
                save_kgeo(kgeo_path.c_str(), geo, meta, prov);
                std::cout << "Geo saved: " << kgeo_path << "\n";
            }
            if (!npy_prefix.empty()) {
                if (!write_kgeo_npy(npy_prefix, geo, meta, kgeo_file_provenance(prov))) return 1;
                std::cout << "NumPy saved: " << npy_prefix << ".npy\n";
            }
        } else {
            // Full render (Phase 1 + Phase 2, optionally save .kgeo)
            std::vector<GeoPixel> geo;
            KGeoMeta meta{};
            if (!geo_file.empty() || !npy_prefix.empty()) {
                options.geo_out = &geo;
                options.geo_meta_out = &meta;
            }
            auto image = render_image(W, H, fp, bg, options);
            double elapsed=get_time()-t0;
            std::cout << "Time: " << elapsed << "s  ("
                      << std::fixed << std::setprecision(1)
                      << W*H/elapsed/1e3 << " kpix/s)\n";

            std::cout << "Backend used: " << last_render_backend << "\n";
            const std::string actual_mode_backend = mode_tag + "_" + last_render_backend + fp64_tag + spp_tag;
            std::string ts_str = make_ts();
            std::string outfile = out_dir+"/"+res_tag
                                +"_"+std::to_string(W)+"x"+std::to_string(H)
                                +"_"+actual_mode_backend
                                +"_"+ts_str+".png";
            write_png(outfile.c_str(), image, W, H);
            std::cout << "Saved: " << outfile << "\n";

            // Optionally save geo file alongside PNG
            if ((!geo_file.empty() || !npy_prefix.empty()) && !geo.empty()) {
                const KGeoProvenance prov = kgeo_provenance(W, H, fp, use_bundles, solver_mode, chart,
                                                            intg, int_ctl, M_bh, Q_bh, Lam, cp,
                                                            last_render_backend);
                if (!geo_file.empty()) {
                    save_kgeo(geo_file.c_str(), geo, meta, prov);
                    std::cout << "Geo saved: " << geo_file << "\n";
                }
                if (!npy_prefix.empty()) {
                    if (!write_kgeo_npy(npy_prefix, geo, meta, kgeo_file_provenance(prov))) return 1;
                    std::cout << "NumPy saved: " << npy_prefix << ".npy\n";
                }
            }
        }
        return 0;
    }

    // ── ANIMATION mode ───────────────────────────────────────
    std::optional<CameraPath> path;
    if (!camera_path_file.empty()) {
        if (anim_orbits!=0 || anim_theta_start || anim_theta_end || anim_phi_start || anim_phi_end
            || anim_r_start || anim_r_end)
            throw std::invalid_argument("--camera-path replaces --orbits and the --r-, --theta- and --phi-start/end options");
        path = CameraPath::load(camera_path_file, {base_r_obs, arg_theta, arg_phi, arg_wh_look, arg_fov});
        if (arg_spacetime==Spacetime::DNEG_WORMHOLE) base_frame.wh_carried = true;
        else {
            if (path->given[CameraPath::LOOK])
                throw std::invalid_argument("--camera-path: the column look is the wormhole's; the black hole camera faces the hole");
            for (const auto& pose : path->poses)
                if (pose[CameraPath::R] < 1) throw std::invalid_argument("--camera-path: r must be at least 1");
        }
        if (!anim_frames_given) anim_frames = std::max(2, int(std::lround(path->duration()*anim_fps)));
    }

    auto resolve=[](const std::optional<double>& v, double fb){ return v.value_or(fb); };

    double theta_start    = resolve(anim_theta_start,    arg_theta);
    double theta_end      = resolve(anim_theta_end,      arg_theta);
    double phi_start      = resolve(anim_phi_start,      arg_phi);
    double phi_end        = resolve(anim_phi_end,        arg_phi);
    double r_start        = resolve(anim_r_start,        base_r_obs);
    double r_end          = resolve(anim_r_end,          base_r_obs);
    double a_start        = resolve(anim_a_start,        arg_a);
    double a_end          = resolve(anim_a_end,          arg_a);
    double disk_out_start = resolve(anim_disk_out_start, arg_disk_out);
    double disk_out_end   = resolve(anim_disk_out_end,   arg_disk_out);

    const auto lerp_phase=[&](double phase){ return anim_ease?smooth_step(phase):phase; };
    // The scene at a phase of the film, but for its clock and the camera's velocity.
    const auto scene_at=[&](double phase) {
        const double t=lerp_phase(phase);
        FrameParams fp = base_frame;
        fp.a        = a_start       +(a_end       -a_start)       *t;
        fp.disk_out = (disk_out_start+(disk_out_end-disk_out_start)*t)*M_bh;
        if (path) {
            const auto pose = path->at(t);
            fp.r_obs = pose[CameraPath::R]*M_bh;
            fp.theta = pose[CameraPath::THETA];
            fp.phi   = pose[CameraPath::PHI];
            fp.fov   = pose[CameraPath::FOV];
            fp.wh_look_deg = pose[CameraPath::LOOK];
        } else {
            fp.theta = theta_start+(theta_end-theta_start)*t;
            fp.r_obs = (r_start+(r_end-r_start)*t)*M_bh;
            fp.phi   = (anim_orbits!=0.0)
                     ? phi_start+360.0*anim_orbits*phase
                     : lerp_angle(phi_start,phi_end,t);
        }
        return fp;
    };
    // How fast r, theta and phi change at a phase of the film, per unit phase.
    const auto pose_rate=[&](double phase) {
        const double h=1e-4, p0=std::max(0.0,phase-h), p1=std::min(1.0,phase+h);
        const FrameParams a=scene_at(p0), b=scene_at(p1);
        return std::array<double,3>{(b.r_obs-a.r_obs)/(p1-p0), (b.theta-a.theta)*(M_PI/180)/(p1-p0),
                                    (b.phi-a.phi)*(M_PI/180)/(p1-p0)};
    };
    // --camera-top-speed: the velocity along the path in local lengths per unit phase,
    // scaled so that the fastest point has the speed asked for.
    const auto path_velocity=[&](double phase) {
        CameraRest rest(scene_at(phase),M_bh,Q_bh,Lam);
        if (!rest.exists) throw std::invalid_argument("--camera-top-speed: the path enters the ergosphere, where no observer is at rest");
        rest.lapse=1; rest.shift=0;
        return rest.velocity(pose_rate(phase));
    };
    double speed_scale=0;
    if (camera_top_speed>0) {
        double top=0;
        for (int k=0;k<=2000;++k) {
            const auto v=path_velocity(k/2000.0);
            top=std::max(top,std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]));
        }
        if (top>0) speed_scale=camera_top_speed/top;
    }
    // --time-scale: the film's length in units of M, and the camera's true velocity.
    const double film_seconds=double(anim_frames-1)/std::max(1,anim_fps);
    FilmClock clock;
    double clock_top=0;
    const auto clock_velocity=[&](double phase,double scale) {
        auto rate=pose_rate(phase);
        for (double& v : rate) v = film_seconds>0 ? v/(film_seconds*scale) : 0;
        const CameraRest rest(scene_at(phase),M_bh,Q_bh,Lam);
        const auto v=rest.velocity(rate);
        // Behind the static limit nothing is at rest: no speed is slow enough.
        if (!rest.exists && (rate[0]!=0 || rate[1]!=0 || rate[2]!=0))
            throw std::invalid_argument("--time-scale: the camera enters the ergosphere, where no observer is at rest");
        return v;
    };
    if (time_scale>0) {
        const auto top_speed=[&](double scale) {
            double top=0;
            for (int k=0;k<=2000;++k) {
                const auto v=clock_velocity(k/2000.0,scale);
                const double speed=std::hypot(v[0],v[1],v[2]);
                top=std::max(top,std::isfinite(speed) ? speed : 1e9);
            }
            return top;
        };
        clock_top=top_speed(time_scale);
        if (clock_top>0.99) {
            double enough=time_scale;
            for (double top=clock_top;top>0.99;top=top_speed(enough)) enough*=std::clamp(top/0.99,1.001,1e6);
            std::ostringstream what;
            what<<std::setprecision(3)<<"--time-scale "<<time_scale<<": the camera would move at "<<clock_top
                <<" times the speed of light; it needs at least "<<std::ceil(enough*10)/10
                <<" (about "<<std::ceil(enough*2)<<" for half the speed of light)";
            throw std::invalid_argument(what.str());
        }
        clock=FilmClock(film_seconds*time_scale,scene_at);
    }

    std::ostringstream tag_ss;
    tag_ss << res_tag;
    if (path) tag_ss<<"_"<<std::filesystem::path(camera_path_file).stem().string();
    if (anim_orbits!=0.0)            tag_ss<<"_orbit"<<anim_orbits<<"x";
    else if (phi_start!=phi_end)     tag_ss<<"_phi"<<(int)phi_start<<"-"<<(int)phi_end;
    if (theta_start!=theta_end)      tag_ss<<"_th"<<(int)theta_start<<"-"<<(int)theta_end;
    if (r_start!=r_end)              tag_ss<<"_r"<<(int)r_start<<"-"<<(int)r_end;
    if (a_start!=a_end)              tag_ss<<"_a"<<a_start<<"-"<<a_end;
    tag_ss<<"_"<<mode_backend_tag;
    tag_ss<<"_"<<anim_frames<<"f"<<anim_fps<<"fps";
    if (time_scale>0)                tag_ss<<"_"<<time_scale<<"Mps";
    if (blur_auto)                   tag_ss<<"_blurauto";
    else if (blur_samples>1)         tag_ss<<"_blur"<<blur_samples;
    std::string anim_tag=tag_ss.str();

    std::string frames_dir = anim_frames_dir.empty()
        ? out_dir+"/anim_"+anim_tag : anim_frames_dir;
    std::filesystem::create_directories(frames_dir);

    std::string output_file = anim_output.empty()
        ? out_dir+"/"+anim_tag+".mp4" : anim_output;

    std::cout<<"Animation: "<<anim_frames<<" frames @ "<<anim_fps<<" fps\n";
    if (path)
        std::cout<<"  path:   "<<camera_path_file<<" ("<<path->t.size()<<" keyframes, "<<path->duration()<<" s)\n";
    else {
        std::cout<<"  theta:  "<<theta_start<<"° → "<<theta_end<<"°\n";
        if (anim_orbits!=0.0)
            std::cout<<"  phi:    "<<phi_start<<"° + "<<anim_orbits<<" orbit(s)\n";
        else
            std::cout<<"  phi:    "<<phi_start<<"° → "<<phi_end<<"°\n";
        std::cout<<"  r_obs:  "<<r_start<<" M → "<<r_end<<" M\n";
    }
    std::cout<<"  a:      "<<a_start<<" → "<<a_end<<"\n"
             <<"  exp="<<cp.exposure<<" γ="<<cp.gamma<<" T×="<<cp.temp_scale<<" diskB×="<<cp.disk_brightness
             <<" doppler="<<(cp.doppler_enabled?"on":"off")<<"\n"
             <<"  output: "<<output_file<<"\n";
    if (time_scale>0) {
        std::cout<<"  time:   1 s = "<<time_scale<<" M, film = "<<film_seconds*time_scale
                 <<" M; fastest camera "<<std::setprecision(3)<<clock_top<<"c";
        if (clock.far_b!=0) std::cout<<"; the stars of B turn "<<std::fabs(clock.far_b)*film_seconds*time_scale/(2*M_PI)<<" times";
        std::cout<<std::setprecision(6)<<"\n";
    }
    std::cout<<"\n";

    double t_total=get_time();
    int rendered=0, skipped=0;

    // The scene at a time in frames, not only at whole ones: the shutter of
    // --motion-blur opens before a frame and closes after it.
    const auto frame_at=[&](double frame) {
        const double phase=(anim_frames==1)?0.0:std::clamp(frame/(anim_frames-1),0.0,1.0);
        FrameParams fp=scene_at(phase);
        if (speed_scale>0) {
            const auto v=path_velocity(phase);
            for (int k=0;k<3;++k) fp.camera_beta[k]=v[k]*speed_scale;
        }
        const double seconds = frame/std::max(1,anim_fps);
        fp.wh_time = disk_time+seconds;
        if (time_scale>0) {
            const auto v=clock_velocity(phase,time_scale);
            std::copy_n(v.begin(),3,fp.camera_beta);
            clock.set(fp,seconds*time_scale);
            fp.wh_time += disk_time;
        }
        fp.disk_time = disk_time+seconds*(time_scale>0 ? time_scale : 1);
        return fp;
    };

    // Instants of every frame, known before starting: the time left counts them.
    std::vector<int> instants(size_t(anim_frames), std::max(1,blur_samples));
    std::vector<double> sweep(blur_auto ? size_t(anim_frames) : 0);
    if (blur_auto) {
        for (int frame=0; frame<anim_frames; ++frame) {
            sweep[frame]=camera_sweep(frame_at, frame-0.5*shutter, frame+0.5*shutter, W, H);
            instants[frame]=blur_instants(sweep[frame]);
        }
        const auto [fewest,most]=std::minmax_element(instants.begin(),instants.end());
        std::cout<<"Motion blur: "<<*fewest<<" to "<<*most<<" instants per frame, "
                 <<std::accumulate(instants.begin(),instants.end(),0L)<<" in all\n";
        if (*std::max_element(sweep.begin(),sweep.end())>BLUR_MOST*BLUR_STEP)
            std::cout<<"  the fastest frames would need more than "<<BLUR_MOST<<" instants\n";
    }
    long instants_done=0;

    for (int frame=0; frame<anim_frames; ++frame) {
        char fname[512];
        std::snprintf(fname,sizeof(fname),"%s/frame_%05d.png",frames_dir.c_str(),frame);
        if (anim_resume) {
            std::ifstream test(fname);
            if (test.good()) { ++skipped; continue; }
        }

        const FrameParams fp = frame_at(frame);
        double t_frame=get_time();
        std::cout<<"Frame "<<(frame+1)<<"/"<<anim_frames
                 <<"  θ="<<std::fixed<<std::setprecision(1)<<fp.theta
                 <<"°  φ="<<fp.phi
                 <<"°  r="<<std::setprecision(2)<<fp.r_obs
                 <<"  a="<<std::setprecision(4)<<fp.a;
        if (path) std::cout<<"  look="<<std::setprecision(1)<<fp.wh_look_deg<<"°  fov="<<fp.fov<<"°";
        if (fp.camera_moves()) std::cout<<"  v="<<std::setprecision(3)
            <<std::hypot(fp.camera_beta[0],fp.camera_beta[1],fp.camera_beta[2])<<"c";
        if (blur_auto) std::cout<<"  sweep="<<std::setprecision(1)<<sweep[frame]<<"px  instants="<<instants[frame];
        std::cout<<" ...\n"<<std::flush;

        auto image=render_open_shutter(instants[frame], shutter, frame, frame_at, W, H, bg, options);
        std::cout << "Backend used: " << last_render_backend << "\n";
        write_png(fname,image,W,H);

        double dt=get_time()-t_frame;
        ++rendered;
        instants_done+=instants[frame];
        const long instants_left=std::accumulate(instants.begin()+frame+1,instants.end(),0L);
        double eta=(get_time()-t_total)/instants_done*instants_left;
        std::cout<<"  → "<<fname<<"  ("<<std::setprecision(1)<<dt<<"s"
                 <<"  ETA "<<(int)(eta/60)<<"m"<<(int)std::fmod(eta,60)<<"s)\n";
    }

    std::cout<<"\nFrames: "<<rendered<<" rendered";
    if (skipped) std::cout<<", "<<skipped<<" skipped";
    std::cout<<"  ("<<(get_time()-t_total)<<"s)\n";

    if (!anim_no_encode) {
        std::cout<<"Encoding...\n";
        const int ret=run_process({"ffmpeg", "-y", "-framerate", std::to_string(anim_fps),
            "-i", frames_dir+"/frame_%05d.png", "-frames:v", std::to_string(anim_frames),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", std::to_string(anim_crf),
            "-movflags", "+faststart", output_file});
        if (ret==0) std::cout<<"Video saved: "<<output_file<<"\n";
        else {
            std::cerr << "ffmpeg failed. Frames preserved in: " << frames_dir << "\n";
            return 1;
        }
    }
    if (!anim_keep_frames && !anim_no_encode) {
        for (int frame=0; frame<anim_frames; ++frame) {
            char name[32];
            std::snprintf(name,sizeof(name),"frame_%05d.png",frame);
            std::filesystem::remove(std::filesystem::path(frames_dir)/name);
        }
        if (std::filesystem::is_empty(frames_dir)) std::filesystem::remove(frames_dir);
    }

    return 0;
}
