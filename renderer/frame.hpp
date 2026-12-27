#pragma once
// Per-frame camera/physics parameters and progress output.
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.

#include "util.hpp"
#include "palette_params.hpp"

// ── Progress bar ──────────────────────────────────────────────
static void print_progress(int done, int total, double elapsed) {
    const int BAR=40;
    double frac=(double)done/total;
    int filled=(int)(frac*BAR);
    std::cerr<<"\r[";
    for(int i=0;i<BAR;++i) std::cerr<<(i<filled?'#':'-');
    std::cerr<<"] "<<(int)(frac*100)<<"%";
    if(done>0&&elapsed>0.1){
        double eta=elapsed/frac-elapsed;
        std::cerr<<"  "<<std::fixed;
        std::cerr.precision(1);
        std::cerr<<elapsed<<"s elapsed, "<<eta<<"s ETA";
    }
    std::cerr<<"   "<<std::flush;
}

// ── Spacetimes ───────────────────────────────────────────────
// Which geometry a frame lives in. What differs between them beyond the tracer
// itself is answered by spacetime_traits, so callers ask "does it have GPU
// kernels?" rather than "is it the wormhole?".
enum class Spacetime : uint8_t { KNDS, DNEG_WORMHOLE };

struct SpacetimeTraits {
    const char* name;      ///< label in logs
    bool gpu_kernels;      ///< Metal/CUDA kernels exist for this geometry
    bool signed_radius;    ///< r_obs may be negative (observer on the far side)
};

static constexpr SpacetimeTraits spacetime_traits(Spacetime s) {
    return s == Spacetime::DNEG_WORMHOLE
        ? SpacetimeTraits{"wormhole", false, true}
        : SpacetimeTraits{"knds",     true,  false};
}

// ── Per-frame camera/physics parameters ───────────────────────
// What becomes of a disk's texture, which the gas shears as the inner rings overtake the
// outer ones. WIND: nothing, it winds up. RENEW: patches fade out and new ones in, as
// turbulence does. RIGID: it turns as one piece.
enum class DiskFlow : uint8_t { WIND, RENEW, RIGID };

struct WormholeDisk {
    bool enabled=false;
    DiskPalette palette=DiskPalette::INTERSTELLAR;
    double inner=1.5, outer=6, brightness=1, opacity=1, temperature=6500, speed=0.3;
    int rings=32, sectors=128;
    double sigma=0.5, turbulence=1;
    double edge=0;                   // fraction of the width over which the opacity fades at each rim
    bool circular=false;             // on circular geodesics: only the sign of speed counts
    bool derived_flux=false;         // thin-disk flux of the circular orbits, not the palette's profile
    DiskFlow flow=DiskFlow::WIND;
    double tilt=0, tilt_azimuth=0;   // deg: normal at polar angle tilt from the axis, towards that phi
};

struct FrameParams {
    double a=0.7, theta=80.0, phi=0.0, r_obs=60.0, disk_out=12.0, fov=30.0;
    // Disk's orbit: +1 towards +phi, -1 towards -phi, 0 = corotating (legacy).
    int disk_sense = 0;
    Spacetime spacetime = Spacetime::KNDS;
    // DNEG wormhole parameters (used when spacetime == DNEG_WORMHOLE)
    WormholeDisk wh_disks[2]{};
    double wh_mass = 0;           // DNEG potential Phi = -mass/r
    double wh_mouth_b[3]{};       // deg: yaw, pitch, roll of mouth B against B's stars
    double wh_time=0;             // of the disks' texture, units of M
    double wh_turn_b=0;           // radians: azimuth in B's own frame minus A's, at the camera's time
    bool wh_teo = false;
    bool wh_spherical = false;
    double wh_spin = 0;
    double wh_rho        = 1.0;   ///< throat areal radius ρ  [geometric units]
    double wh_a_tunnel   = 0.01;  ///< half-length of cylindrical tunnel a  (Interstellar default)
    double wh_M_lens     = 1.0;   ///< lensing parameter M
    double wh_look_deg   = 0.0;   ///< boresight rotation away from –ê_ℓ (0=toward wormhole, 90=perpendicular)
    bool   wh_carried    = false; ///< the camera was carried through the throat (WormholeCamera::carried)
    double camera_beta[3]{};      ///< camera velocity (WormholeCamera::velocity)
    bool   camera_moves() const { return camera_beta[0] != 0 || camera_beta[1] != 0 || camera_beta[2] != 0; }
    double wh_sky_dist   = 1.0e4; ///< |ℓ| of the two celestial spheres (paper: ±∞)
};
