// ============================================================
//  tracer.metal — KNdS geodesic ray-tracer (Metal / MSL)
//
//  One thread  =  one pixel.
//  Thread-group size: 16×16 (256 threads per group).
//
//  MSL is C++14-compatible, so most of our maths ports
//  directly — no classes/templates from C++ standard library.
// ============================================================
#include <metal_stdlib>
using namespace metal;

// Metal uses float arithmetic: keep a conservative adaptive-step floor to avoid
// coarse near-horizon integration while still preventing denormal/no-progress loops.
constant float ADAPT_H_MIN = 1e-6f;
constant float ADAPT_H_MAX = 50.0f;
constant float ADAPT_ERR_TINY_DOPRI = 1e-12f;
constant float ADAPT_ERR_TINY_RK4 = 1e-10f;
// Error estimates subtract FP32 RK stage values. Retain a relative tolerance
// floor so the CPU default (1e-7) does not demand differences at the scale of
// state-rounding noise. Analytic BL forces remove finite-difference noise;
// state advancement and event localization still use single precision.
constant float ADAPT_TOL_MIN_F32 = 1e-5f;

// ── Adaptive step-size helpers (shared by every integrator here) ──────────
// err is normalised so that err <= 1 means "accepted": each component is
// divided by tol*(1+|y|), which keeps the criterion meaningful in float32
// where an absolute tolerance below ~1e-6 is pure rounding noise.
static inline float rk4_scaled_err(float4 diff, float4 y, float tol) {
    const float4 sc = max(tol * (1.0f + abs(y)), 1e-12f);
    const float4 e  = diff / (15.0f * sc);
    return sqrt(dot(e, e) * 0.25f);
}
static inline float rk4_scaled_err(float3 diff, float3 y, float tol) {
    const float3 sc = max(tol * (1.0f + abs(y)), 1e-12f);
    const float3 e  = diff / (15.0f * sc);
    return sqrt(dot(e, e) / 3.0f);
}
// Growth on acceptance, capped so one lucky step cannot blow the next one up.
static inline float adapt_grow(float h, float err) {
    const float fac = (err > 1e-8f) ? 0.9f * pow(1.0f/err, 0.2f) : 4.0f;
    return clamp(h * min(fac, 4.0f), ADAPT_H_MIN, ADAPT_H_MAX);
}
// Shrink on rejection. NOTE: clamp(x, lo, hi) is min(max(x,lo),hi), so the old
// clamp(..., ADAPT_H_MIN, h*0.5f) inverted its bounds once h*0.5 < ADAPT_H_MIN
// and let h fall straight through the floor. Order the two limits explicitly.
static inline float adapt_shrink(float h, float err) {
    const float fac = isfinite(err) ? 0.9f * pow(1.0f/max(err, 1e-8f), 0.25f) : 0.5f;
    return max(ADAPT_H_MIN, min(h * 0.5f, h * fac));
}

// ── KNdS parameters (passed as uniform) ─────────────────────
struct KNdSParams {
    float M;
    float a;
    float Q;
    float Lambda;
    float r_horizon;
    float r_isco;
    float r_disk_out;
};

// ── Camera uniform ────────────────────────────────────────────
struct CameraParams {
    float r_obs;
    float theta_obs;   // radians
    float phi_obs;     // radians
    float fov_h;       // radians
    int   width;
    int   height;
    int   chart;       // 0 = BL, 1 = KS
    int   solver_mode; // 0 = standard, 1 = semi-analytic, 2 = elliptic-closed
    int   integrator_mode; // 0 = RK4-doubling, 1 = DOPRI5
    int   use_bundles; // 0 = single ray, 1 = ray-bundle (finite-difference proxy)
    int   metal_kernel_mode; // 0 = auto, 1 = unified(legacy), 2 = single, 3 = bundle
    int   intersection_mode; // 0 = linear, 1 = hermite
    int   elliptic_fallback_black; // 0 = normal fallback, 1 = force black on fallback rays
    int   anti_fireflies; // 0 = off, 1 = robust anti-fireflies filter (ray-bundle path)
    int   max_steps; // hard cap on adaptive integration iterations per ray
    float step_init; // initial affine step size
    float integrator_tol; // adaptive integrator tolerance
    float pixel_offset_x; // subpixel X offset in pixel units
    float pixel_offset_y; // subpixel Y offset in pixel units
    float exposure; // tonemap exposure
    float gamma; // tonemap gamma
    float disk_brightness; // common disk brightness multiplier
    float disk_opacity; // not read: frames with opacity < 1 run on the CPU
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

struct RenderParams {
    uint width;
    uint height;
    uint x_offset;
    uint tile_w;
    uint y_offset;
    uint tile_h;
};

// ── Pixel output ──────────────────────────────────────────────
struct PixelResult {
    uint8_t r, g, b, a;
};

// ── KNdS metric helpers ───────────────────────────────────────
static float Sigma(float r, float theta, float a) {
    float ct = cos(theta);
    return r*r + a*a*ct*ct;
}
static float Delta_r(float r, float M, float a, float Q, float L) {
    return (r*r + a*a)*(1.0f - L*r*r/3.0f) - 2.0f*M*r + Q*Q;
}
static float Delta_th(float theta, float a, float L) {
    float ct = cos(theta);
    return 1.0f + L*a*a*ct*ct/3.0f;
}
static float Xi(float a, float L) { return 1.0f + L*a*a/3.0f; }

// keplerian_omega defined after gLL_BL (forward ref needed in MSL)

// Contravariant metric g^μν components in BL
static void gUU(float r, float theta,
                float M, float a, float Q, float L,
                thread float guu[4][4]) {
    const float sig  = Sigma(r, theta, a);
    const float dr   = Delta_r(r, M, a, Q, L);
    const float dth  = Delta_th(theta, a, L);
    const float xi   = Xi(a, L);
    const float xi2  = xi*xi;
    const float st   = sin(theta);
    const float st2  = st*st;
    const float r2a2 = r*r + a*a;
    const float pre  = sig*dr*dth;

    for (int i=0;i<4;i++) for (int j=0;j<4;j++) guu[i][j]=0.0f;

    guu[0][0] = -xi2*(dth*r2a2*r2a2 - dr*a*a*st2) / pre;
    guu[0][3] = guu[3][0] = a*xi2*(dr - dth*r2a2) / pre;
    guu[1][1] = dr/sig;
    guu[2][2] = dth/sig;
    if (st2 > 1e-10f)
        guu[3][3] = xi2*(dr - dth*a*a*st2) / (pre*st2);
}

// Hamiltonian H = 0.5 g^μν p_μ p_ν
static float hamiltonian(float r, float theta,
                         float pr, float pth,
                         float pt, float pphi,
                         float M, float a, float Q, float L) {
    float gu[4][4];
    gUU(r, theta, M, a, Q, L, gu);
    return 0.5f*(gu[0][0]*pt*pt + 2.0f*gu[0][3]*pt*pphi
               + gu[1][1]*pr*pr + gu[2][2]*pth*pth
               + gu[3][3]*pphi*pphi);
}

// RHS: dr/dλ, dθ/dλ, dp_r/dλ, dp_θ/dλ
static void geodesic_rhs(float r, float theta,
                          float pr, float pth,
                          float pt, float pphi,
                          float M, float a, float Q, float L,
                          thread float& dr_out, thread float& dth_out,
                          thread float& dphi_out,
                          thread float& dpr_out, thread float& dpth_out) {
    float gu[4][4];
    gUU(r, theta, M, a, Q, L, gu);

    dr_out  = gu[1][1]*pr;
    dth_out = gu[2][2]*pth;
    dphi_out = gu[3][0]*pt + gu[3][3]*pphi;

    // Differentiate H = N/(2 Sigma) analytically. Subtracting two FP32
    // Hamiltonians at theta +/- 1e-6 loses the force in cancellation noise.
    // Keep the N*dSigma term: RK stages need the off-null Hamiltonian too.
    const float st = sin(theta), ct = cos(theta);
    const float st2 = st*st, a2 = a*a;
    const float sig = r*r + a2*ct*ct;
    const float delta = Delta_r(r,M,a,Q,L);
    const float polar = Delta_th(theta,a,L);
    const float xi = Xi(a,L), xi2 = xi*xi;
    const float A = r*r + a2;
    const float B = A*pt + a*pphi;
    const float delta_r = 2.0f*r*(1.0f-L*r*r/3.0f)
                        - 2.0f*L*r*A/3.0f - 2.0f*M;
    const float polar_th = -2.0f*L*a2*ct*st/3.0f;
    float radial_num = B*B;
    float polar_num, polar_num_th;
    if (st2 > 1e-10f) {
        const float C = a*st*pt + pphi/st;
        polar_num = C*C;
        polar_num_th = 2.0f*C*ct*(a*pt-pphi/st2);
    } else {
        // Match gUU's existing g^{phi phi}=0 guard at the singular BL axis.
        radial_num -= a2*pphi*pphi;
        polar_num = a2*st2*pt*pt + 2.0f*a*pt*pphi;
        polar_num_th = 2.0f*a2*st*ct*pt*pt;
    }
    const float N = delta*pr*pr + polar*pth*pth
                  + xi2*(polar_num/polar-radial_num/delta);
    const float Nr = delta_r*pr*pr + xi2*(radial_num*delta_r/(delta*delta)
                                                   -4.0f*r*pt*B/delta);
    const float Nth = polar_th*pth*pth + xi2*(polar_num_th/polar
                                           -polar_num*polar_th/(polar*polar));
    dpr_out = -(Nr - N*(2.0f*r/sig))/(2.0f*sig);
    dpth_out = -(Nth + N*(2.0f*a2*ct*st/sig))/(2.0f*sig);

}

// RK4 step
static void rk4(thread float& r, thread float& theta, thread float& phi,
                thread float& pr, thread float& pth,
                float pt, float pphi,
                float M, float a, float Q, float L,
                float dlam) {
    float dr1,dth1,dph1,dpr1,dpth1;
    float dr2,dth2,dph2,dpr2,dpth2;
    float dr3,dth3,dph3,dpr3,dpth3;
    float dr4,dth4,dph4,dpr4,dpth4;

    geodesic_rhs(r,               theta,               pr,               pth,               pt,pphi,M,a,Q,L, dr1,dth1,dph1,dpr1,dpth1);
    geodesic_rhs(r+.5f*dlam*dr1, theta+.5f*dlam*dth1, pr+.5f*dlam*dpr1, pth+.5f*dlam*dpth1, pt,pphi,M,a,Q,L, dr2,dth2,dph2,dpr2,dpth2);
    geodesic_rhs(r+.5f*dlam*dr2, theta+.5f*dlam*dth2, pr+.5f*dlam*dpr2, pth+.5f*dlam*dpth2, pt,pphi,M,a,Q,L, dr3,dth3,dph3,dpr3,dpth3);
    geodesic_rhs(r+    dlam*dr3, theta+    dlam*dth3, pr+    dlam*dpr3, pth+    dlam*dpth3, pt,pphi,M,a,Q,L, dr4,dth4,dph4,dpr4,dpth4);

    r     += dlam/6.0f*(dr1   +2.0f*dr2   +2.0f*dr3   +dr4);
    theta += dlam/6.0f*(dth1  +2.0f*dth2  +2.0f*dth3  +dth4);
    phi   += dlam/6.0f*(dph1  +2.0f*dph2  +2.0f*dph3  +dph4);
    pr    += dlam/6.0f*(dpr1  +2.0f*dpr2  +2.0f*dpr3  +dpr4);
    pth   += dlam/6.0f*(dpth1 +2.0f*dpth2 +2.0f*dpth3 +dpth4);
}

struct BLState {
    float r, theta, phi, pr, pth;
};

struct BLDeriv {
    float dr, dth, dphi, dpr, dpth;
};

static BLDeriv eval_bl_rhs_state(thread const BLState& s,
                                 float pt, float pphi,
                                 float M, float a, float Q, float L) {
    BLDeriv k{};
    geodesic_rhs(s.r, s.theta, s.pr, s.pth, pt, pphi, M, a, Q, L,
                 k.dr, k.dth, k.dphi, k.dpr, k.dpth);
    return k;
}

static bool dopri5_adaptive_bl(thread float& r, thread float& theta, thread float& phi,
                               thread float& pr, thread float& pth,
                               thread float& h,
                               float pt, float pphi,
                               float M, float a, float Q, float L,
                               float tol) {
    const BLState s0{r, theta, phi, pr, pth};
    const BLDeriv k1 = eval_bl_rhs_state(s0, pt, pphi, M, a, Q, L);

    BLState s2 = s0;
    s2.r     += h * (1.0f/5.0f) * k1.dr;
    s2.theta += h * (1.0f/5.0f) * k1.dth;
    s2.phi   += h * (1.0f/5.0f) * k1.dphi;
    s2.pr    += h * (1.0f/5.0f) * k1.dpr;
    s2.pth   += h * (1.0f/5.0f) * k1.dpth;
    const BLDeriv k2 = eval_bl_rhs_state(s2, pt, pphi, M, a, Q, L);

    BLState s3 = s0;
    s3.r     += h * (3.0f/40.0f*k1.dr   + 9.0f/40.0f*k2.dr);
    s3.theta += h * (3.0f/40.0f*k1.dth  + 9.0f/40.0f*k2.dth);
    s3.phi   += h * (3.0f/40.0f*k1.dphi + 9.0f/40.0f*k2.dphi);
    s3.pr    += h * (3.0f/40.0f*k1.dpr  + 9.0f/40.0f*k2.dpr);
    s3.pth   += h * (3.0f/40.0f*k1.dpth + 9.0f/40.0f*k2.dpth);
    const BLDeriv k3 = eval_bl_rhs_state(s3, pt, pphi, M, a, Q, L);

    BLState s4 = s0;
    s4.r     += h * (44.0f/45.0f*k1.dr   - 56.0f/15.0f*k2.dr   + 32.0f/9.0f*k3.dr);
    s4.theta += h * (44.0f/45.0f*k1.dth  - 56.0f/15.0f*k2.dth  + 32.0f/9.0f*k3.dth);
    s4.phi   += h * (44.0f/45.0f*k1.dphi - 56.0f/15.0f*k2.dphi + 32.0f/9.0f*k3.dphi);
    s4.pr    += h * (44.0f/45.0f*k1.dpr  - 56.0f/15.0f*k2.dpr  + 32.0f/9.0f*k3.dpr);
    s4.pth   += h * (44.0f/45.0f*k1.dpth - 56.0f/15.0f*k2.dpth + 32.0f/9.0f*k3.dpth);
    const BLDeriv k4 = eval_bl_rhs_state(s4, pt, pphi, M, a, Q, L);

    BLState s5 = s0;
    s5.r     += h * (19372.0f/6561.0f*k1.dr   - 25360.0f/2187.0f*k2.dr   + 64448.0f/6561.0f*k3.dr   - 212.0f/729.0f*k4.dr);
    s5.theta += h * (19372.0f/6561.0f*k1.dth  - 25360.0f/2187.0f*k2.dth  + 64448.0f/6561.0f*k3.dth  - 212.0f/729.0f*k4.dth);
    s5.phi   += h * (19372.0f/6561.0f*k1.dphi - 25360.0f/2187.0f*k2.dphi + 64448.0f/6561.0f*k3.dphi - 212.0f/729.0f*k4.dphi);
    s5.pr    += h * (19372.0f/6561.0f*k1.dpr  - 25360.0f/2187.0f*k2.dpr  + 64448.0f/6561.0f*k3.dpr  - 212.0f/729.0f*k4.dpr);
    s5.pth   += h * (19372.0f/6561.0f*k1.dpth - 25360.0f/2187.0f*k2.dpth + 64448.0f/6561.0f*k3.dpth - 212.0f/729.0f*k4.dpth);
    const BLDeriv k5 = eval_bl_rhs_state(s5, pt, pphi, M, a, Q, L);

    BLState s6 = s0;
    s6.r     += h * (9017.0f/3168.0f*k1.dr   - 355.0f/33.0f*k2.dr   + 46732.0f/5247.0f*k3.dr   + 49.0f/176.0f*k4.dr   - 5103.0f/18656.0f*k5.dr);
    s6.theta += h * (9017.0f/3168.0f*k1.dth  - 355.0f/33.0f*k2.dth  + 46732.0f/5247.0f*k3.dth  + 49.0f/176.0f*k4.dth  - 5103.0f/18656.0f*k5.dth);
    s6.phi   += h * (9017.0f/3168.0f*k1.dphi - 355.0f/33.0f*k2.dphi + 46732.0f/5247.0f*k3.dphi + 49.0f/176.0f*k4.dphi - 5103.0f/18656.0f*k5.dphi);
    s6.pr    += h * (9017.0f/3168.0f*k1.dpr  - 355.0f/33.0f*k2.dpr  + 46732.0f/5247.0f*k3.dpr  + 49.0f/176.0f*k4.dpr  - 5103.0f/18656.0f*k5.dpr);
    s6.pth   += h * (9017.0f/3168.0f*k1.dpth - 355.0f/33.0f*k2.dpth + 46732.0f/5247.0f*k3.dpth + 49.0f/176.0f*k4.dpth - 5103.0f/18656.0f*k5.dpth);
    const BLDeriv k6 = eval_bl_rhs_state(s6, pt, pphi, M, a, Q, L);

    BLState y5 = s0;
    y5.r     += h * (35.0f/384.0f*k1.dr   + 500.0f/1113.0f*k3.dr   + 125.0f/192.0f*k4.dr   - 2187.0f/6784.0f*k5.dr   + 11.0f/84.0f*k6.dr);
    y5.theta += h * (35.0f/384.0f*k1.dth  + 500.0f/1113.0f*k3.dth  + 125.0f/192.0f*k4.dth  - 2187.0f/6784.0f*k5.dth  + 11.0f/84.0f*k6.dth);
    y5.phi   += h * (35.0f/384.0f*k1.dphi + 500.0f/1113.0f*k3.dphi + 125.0f/192.0f*k4.dphi - 2187.0f/6784.0f*k5.dphi + 11.0f/84.0f*k6.dphi);
    y5.pr    += h * (35.0f/384.0f*k1.dpr  + 500.0f/1113.0f*k3.dpr  + 125.0f/192.0f*k4.dpr  - 2187.0f/6784.0f*k5.dpr  + 11.0f/84.0f*k6.dpr);
    y5.pth   += h * (35.0f/384.0f*k1.dpth + 500.0f/1113.0f*k3.dpth + 125.0f/192.0f*k4.dpth - 2187.0f/6784.0f*k5.dpth + 11.0f/84.0f*k6.dpth);

    const BLDeriv k7 = eval_bl_rhs_state(y5, pt, pphi, M, a, Q, L);

    BLState y4 = s0;
    y4.r     += h * (5179.0f/57600.0f*k1.dr   + 7571.0f/16695.0f*k3.dr   + 393.0f/640.0f*k4.dr   - 92097.0f/339200.0f*k5.dr   + 187.0f/2100.0f*k6.dr   + 1.0f/40.0f*k7.dr);
    y4.theta += h * (5179.0f/57600.0f*k1.dth  + 7571.0f/16695.0f*k3.dth  + 393.0f/640.0f*k4.dth  - 92097.0f/339200.0f*k5.dth  + 187.0f/2100.0f*k6.dth  + 1.0f/40.0f*k7.dth);
    y4.phi   += h * (5179.0f/57600.0f*k1.dphi + 7571.0f/16695.0f*k3.dphi + 393.0f/640.0f*k4.dphi - 92097.0f/339200.0f*k5.dphi + 187.0f/2100.0f*k6.dphi + 1.0f/40.0f*k7.dphi);
    y4.pr    += h * (5179.0f/57600.0f*k1.dpr  + 7571.0f/16695.0f*k3.dpr  + 393.0f/640.0f*k4.dpr  - 92097.0f/339200.0f*k5.dpr  + 187.0f/2100.0f*k6.dpr  + 1.0f/40.0f*k7.dpr);
    y4.pth   += h * (5179.0f/57600.0f*k1.dpth + 7571.0f/16695.0f*k3.dpth + 393.0f/640.0f*k4.dpth - 92097.0f/339200.0f*k5.dpth + 187.0f/2100.0f*k6.dpth + 1.0f/40.0f*k7.dpth);

    const float sr = tol * (1.0f + abs(s0.r));
    const float stheta = tol * (1.0f + abs(s0.theta));
    const float spr = tol * (1.0f + abs(s0.pr));
    const float spth = tol * (1.0f + abs(s0.pth));
    const float er0 = (y5.r - y4.r) / max(sr, 1e-12f);
    const float er1 = (y5.theta - y4.theta) / max(stheta, 1e-12f);
    const float er2 = (y5.pr - y4.pr) / max(spr, 1e-12f);
    const float er3 = (y5.pth - y4.pth) / max(spth, 1e-12f);
    const float err = sqrt((er0*er0 + er1*er1 + er2*er2 + er3*er3) * 0.25f);

    if (!isfinite(err)) {
        h = max(h * 0.5f, ADAPT_H_MIN);
        return false;
    }

    if (err <= 1.0f || h < ADAPT_H_MIN) {
        r = y5.r; theta = y5.theta; phi = y5.phi; pr = y5.pr; pth = y5.pth;
        const float fac = (err > ADAPT_ERR_TINY_DOPRI) ? 0.9f * pow(1.0f/err, 0.2f) : 2.0f;
        h = clamp(h * fac, ADAPT_H_MIN, ADAPT_H_MAX);
        return true;
    }

    h = adapt_shrink(h, err);
    return false;
}

static bool adaptive_step_bl(thread float& r, thread float& theta, thread float& phi,
                             thread float& pr, thread float& pth,
                             thread float& h,
                             float pt, float pphi,
                             float M, float a, float Q, float L,
                             int integrator_mode,
                             float tol) {
    tol = max(tol, ADAPT_TOL_MIN_F32);
    if (integrator_mode == 1) {
        return dopri5_adaptive_bl(r, theta, phi, pr, pth, h, pt, pphi, M, a, Q, L, tol);
    }

    const float step_used = h;
    float r_h = r, th_h = theta, ph_h = phi, pr_h = pr, pth_h = pth;
    rk4(r_h, th_h, ph_h, pr_h, pth_h, pt, pphi, M, a, Q, L, step_used);

    float r_f = r, th_f = theta, ph_f = phi, pr_f = pr, pth_f = pth;
    rk4(r_f, th_f, ph_f, pr_f, pth_f, pt, pphi, M, a, Q, L, step_used*0.5f);
    rk4(r_f, th_f, ph_f, pr_f, pth_f, pt, pphi, M, a, Q, L, step_used*0.5f);

    // Scaled (relative) error norm, matching the DOPRI5 path in this shader and
    // the standard controller. An ABSOLUTE norm cannot work in float32: the
    // cancellation noise of r_h - r_f at r~60 is ~|r|*eps ~ 4e-6, so err never
    // falls below tol=1e-7, every step is rejected, h collapses to the floor and
    // the ray creeps without ever reaching the disk, the horizon or the escape
    // radius -- the whole frame comes out black. The CPU integrator survives the
    // same absolute norm only because double precision puts that noise at ~1e-15.
    const float err = rk4_scaled_err(float4(r_h-r_f, th_h-th_f, pr_h-pr_f, pth_h-pth_f),
                                     float4(r,      theta,     pr,        pth),
                                     tol);
    if (err <= 1.0f || h <= ADAPT_H_MIN) {
        r = r_f; theta = th_f; phi = ph_f; pr = pr_f; pth = pth_f;
        h = adapt_grow(h, err);
        return true;
    }
    h = adapt_shrink(h, err);
    return false;
}

// Event localization helpers (cubic Hermite + bisection).
static inline bool sign_change_f(float f0, float f1) {
    return ((f0 <= 0.0f && f1 >= 0.0f) || (f0 >= 0.0f && f1 <= 0.0f));
}

static float hermite_interp_f(float y0, float y1,
                              float dy0, float dy1,
                              float h, float alpha) {
    alpha = clamp(alpha, 0.0f, 1.0f);
    const float a2 = alpha * alpha;
    const float a3 = a2 * alpha;
    const float h00 =  2.0f*a3 - 3.0f*a2 + 1.0f;
    const float h10 =        a3 - 2.0f*a2 + alpha;
    const float h01 = -2.0f*a3 + 3.0f*a2;
    const float h11 =        a3 -        a2;
    return h00*y0 + h10*(h*dy0) + h01*y1 + h11*(h*dy1);
}

static float refine_event_alpha_hermite_f(float y0, float y1,
                                          float dy0, float dy1,
                                          float h, float target,
                                          int iterations) {
    const float f0 = y0 - target;
    const float f1 = y1 - target;
    float alpha = abs(f0) / (abs(f0) + abs(f1) + 1e-12f);
    alpha = clamp(alpha, 0.0f, 1.0f);

    if (!sign_change_f(f0, f1)) return alpha;

    float lo = 0.0f;
    float hi = 1.0f;
    for (int i = 0; i < iterations; ++i) {
        const float mid = 0.5f * (lo + hi);
        const float y_mid = hermite_interp_f(y0, y1, dy0, dy1, h, mid);
        const float f_mid = y_mid - target;
        if (sign_change_f(f0, f_mid)) hi = mid;
        else lo = mid;
    }
    return 0.5f * (lo + hi);
}

static bool first_event_alpha_hermite_f(float y0, float y1,
                                        float dy0, float dy1,
                                        float h, float target,
                                        thread float& alpha_out,
                                        int bins,
                                        int iterations) {
    bins = max(2, bins);
    const float f_eps = 1e-12f;

    float a0 = 0.0f;
    float f0 = y0 - target;
    if (abs(f0) <= f_eps) {
        alpha_out = 0.0f;
        return true;
    }

    for (int i = 1; i <= bins; ++i) {
        const float a1 = float(i) / float(bins);
        const float f1 = (i == bins)
            ? (y1 - target)
            : (hermite_interp_f(y0, y1, dy0, dy1, h, a1) - target);
        if (abs(f1) <= f_eps) {
            alpha_out = a1;
            return true;
        }
        if (sign_change_f(f0, f1)) {
            float lo = a0;
            float hi = a1;
            for (int k = 0; k < iterations; ++k) {
                const float mid = 0.5f * (lo + hi);
                const float fm = hermite_interp_f(y0, y1, dy0, dy1, h, mid) - target;
                if (sign_change_f(f0, fm)) hi = mid;
                else lo = mid;
            }
            alpha_out = 0.5f * (lo + hi);
            return true;
        }
        a0 = a1;
        f0 = f1;
    }
    return false;
}

static bool first_event_alpha_linear_f(float y0, float y1,
                                       float target,
                                       thread float& alpha_out) {
    const float f0 = y0 - target;
    const float f1 = y1 - target;
    if (!sign_change_f(f0, f1)) return false;
    const float denom = f0 - f1;
    float alpha = (abs(denom) > 1e-8f) ? (f0 / denom) : 0.5f;
    alpha_out = clamp(alpha, 0.0f, 1.0f);
    return true;
}

static bool first_event_alpha_mode_f(float y0, float y1,
                                     float dy0, float dy1,
                                     float h, float target,
                                     int mode,
                                     thread float& alpha_out) {
    if (mode == 0) return first_event_alpha_linear_f(y0, y1, target, alpha_out);
    if (first_event_alpha_hermite_f(y0, y1, dy0, dy1, h, target, alpha_out, 8, 7))
        return true;
    // Robust fallback: if Hermite misses a true sign-crossing, recover linearly.
    return first_event_alpha_linear_f(y0, y1, target, alpha_out);
}

static float interp_scalar_mode_f(float y0, float y1,
                                  float dy0, float dy1,
                                  float h, float alpha,
                                  int mode) {
    alpha = clamp(alpha, 0.0f, 1.0f);
    if (mode == 0) return y0 + alpha*(y1 - y0);
    return hermite_interp_f(y0, y1, dy0, dy1, h, alpha);
}

// Covariant metric g_μν for initial conditions
static void gLL_BL(float r, float theta,
                   float M, float a, float Q, float L,
                   thread float gll[4][4]) {
    const float sig  = Sigma(r, theta, a);
    const float dr   = Delta_r(r, M, a, Q, L);
    const float dth  = Delta_th(theta, a, L);
    const float xi2  = Xi(a,L)*Xi(a,L);
    const float st   = sin(theta);
    const float st2  = st*st;
    const float r2a2 = r*r + a*a;
    const float pre  = sig*xi2;

    for (int i=0;i<4;i++) for (int j=0;j<4;j++) gll[i][j]=0.0f;

    gll[0][0] = (-dr + dth*a*a*st2) / pre;
    gll[0][3] = gll[3][0] = a*st2*(dr - dth*r2a2) / pre;
    gll[1][1] = sig/dr;
    gll[2][2] = sig/dth;
    gll[3][3] = st2*(dth*r2a2*r2a2 - dr*a*a*st2) / pre;
}

// Mirrors KNdSMetric::orbit_sign: the disk orbits towards +phi (+1) or -phi
// (-1); sense 0 is the legacy corotating disk, the sign of a.
static inline float orbit_sign_f(float a, int sense) {
    if (sense != 0) return sense > 0 ? 1.0f : -1.0f;
    return a < 0.0f ? -1.0f : 1.0f;
}

// Returns -Omega_K of the disk's orbit (the redshift's convention).
static float keplerian_omega(float r, float M, float a, float Q, float L, int sense) {
    const float so = orbit_sign_f(a, sense);
    // Q=Λ=0: exact Kerr formula, Omega = s sqrt(M) / (r^3/2 + s a sqrt(M))
    if (abs(L) < 1e-15f && abs(Q) < 1e-15f) {
        const float sq  = sqrt(max(M, 0.0f));
        const float den = r*sqrt(r) + so*a*sq;
        return (abs(den) > 1e-12f) ? (-so*sq/den) : 0.0f;
    }
    // General KNdS: circular orbit condition ∂_r g_φφ Ω² + 2∂_r g_tφ Ω + ∂_r g_tt = 0
    const float eps = 1e-5f * max(r, M);
    float gp[4][4], gm[4][4];
    gLL_BL(r + eps, M_PI_2_F, M, a, Q, L, gp);
    gLL_BL(r - eps, M_PI_2_F, M, a, Q, L, gm);
    const float dg_tt   = (gp[0][0] - gm[0][0]) / (2.0f*eps);
    const float dg_tph  = (gp[0][3] - gm[0][3]) / (2.0f*eps);
    const float dg_phph = (gp[3][3] - gm[3][3]) / (2.0f*eps);
    const float disc = dg_tph*dg_tph - dg_tt*dg_phph;
    if (disc < 0.0f || abs(dg_phph) < 1e-20f) return 0.0f;
    const float sq = sqrt(disc);
    const float Omega_K = (so > 0.0f)
        ? (-dg_tph + sq) / dg_phph
        : (-dg_tph - sq) / dg_phph;
    return -Omega_K;
}

// ── Kerr-Schild (Lambda=0) helpers ────────────────────────────
static float r_KS(float X, float Y, float Z, float a) {
    const float R2 = X*X + Y*Y + Z*Z;
    const float a2 = a*a;
    const float b  = R2 - a2;
    return sqrt(0.5f * (b + sqrt(b*b + 4.0f*a2*Z*Z)));
}

static void BL_to_KS_spatial(float r, float theta, float phi, float a,
                             thread float& X, thread float& Y, thread float& Z) {
    const float st = sin(theta), ct = cos(theta);
    const float sf = sin(phi),   cf = cos(phi);
    X = st * (r*cf - a*sf);
    Y = st * (r*sf + a*cf);
    Z = r * ct;
}

static void KS_to_BL_spatial(float X, float Y, float Z, float a,
                             thread float& r, thread float& theta, thread float& phi) {
    r = r_KS(X, Y, Z, a);
    const float Zr = (abs(r) > 1e-10f) ? (Z / r) : 1.0f;
    theta = acos(clamp(Zr, -1.0f, 1.0f));
    const float r2 = max(r*r, 1e-12f);
    const float st = sqrt(max(1.0f - (Z*Z)/r2, 0.0f));
    const float r2a2 = r*r + a*a;
    if (st > 1e-10f && r2a2 > 1e-10f) {
        const float cf = (X*r + Y*a) / (st * r2a2);
        const float sf = (Y*r - X*a) / (st * r2a2);
        phi = atan2(sf, cf);
    } else {
        phi = 0.0f;
    }
}

static void jacobian_BL_to_KS(float r, float theta, float phi, float a,
                              thread float J[3][3]) {
    const float st = sin(theta), ct = cos(theta);
    const float sf = sin(phi),   cf = cos(phi);
    const float rcfa = r*cf - a*sf;
    const float rsfa = r*sf + a*cf;

    // Columns: (dr, dtheta, dphi), rows: (X,Y,Z)
    J[0][0] = st * cf;
    J[1][0] = st * sf;
    J[2][0] = ct;

    J[0][1] = ct * rcfa;
    J[1][1] = ct * rsfa;
    J[2][1] = -r * st;

    J[0][2] = -st * rsfa;
    J[1][2] =  st * rcfa;
    J[2][2] = 0.0f;
}

static bool solve3x3(thread float A[3][3], thread float b[3], thread float x[3]) {
    for (int col = 0; col < 3; ++col) {
        int piv = col;
        float best = abs(A[piv][col]);
        for (int r = col + 1; r < 3; ++r) {
            const float v = abs(A[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-12f) return false;

        if (piv != col) {
            for (int k = col; k < 3; ++k) {
                const float tmp = A[col][k];
                A[col][k] = A[piv][k];
                A[piv][k] = tmp;
            }
            const float tb = b[col];
            b[col] = b[piv];
            b[piv] = tb;
        }

        const float inv = 1.0f / A[col][col];
        for (int k = col; k < 3; ++k) A[col][k] *= inv;
        b[col] *= inv;

        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            const float f = A[r][col];
            for (int k = col; k < 3; ++k) A[r][k] -= f * A[col][k];
            b[r] -= f * b[col];
        }
    }
    x[0] = b[0]; x[1] = b[1]; x[2] = b[2];
    return true;
}

// Mirrors ks_radial_covector_shift() and ks_azimuth_twist() in main.cpp.
// Ingoing Kerr-Schild is not a spatial relabelling of Boyer-Lindquist:
//   dT      = dt   + (2Mr - Q^2)/Delta_r dr
//   dphi_KS = dphi + a/Delta_r           dr
// so t and phi_BL depend on the KS spatial coordinates through r(X,Y,Z) and the
// covector picks up two terms along dr/dX^i. Without them the KS chart rendered
// the Schwarzschild shadow 4.88% too large; see tests/chart_consistency_regression.cpp.
static float ks_radial_covector_shift(float r, float a, float M, float Q,
                                      float pt, float pphi) {
    const float Delta = r*r - 2.0f*M*r + a*a + Q*Q;
    if (!(fabs(Delta) > 1e-12f)) return 0.0f;
    return -((2.0f*M*r - Q*Q)/Delta)*pt - (a/Delta)*pphi;
}

// phi_KS = phi_BL + G(r), G(r) = a/(r+ - r-) ln|(r - r+)/(r - r-)|,
// with the extremal limit -a/(r - M).
static float ks_azimuth_twist(float r, float a, float M, float Q) {
    if (fabs(a) < 1e-12f) return 0.0f;
    const float disc = M*M - a*a - Q*Q;
    if (disc <= 1e-12f) {
        const float d = r - M;
        return (fabs(d) > 1e-9f) ? (-a/d) : 0.0f;
    }
    const float root = sqrt(disc);
    const float rp = M + root, rm = M - root;
    const float num = r - rp, den = r - rm;
    if (!(fabs(num) > 1e-9f) || !(fabs(den) > 1e-9f)) return 0.0f;
    return a/(rp - rm) * log(fabs(num/den));
}

static bool BL_covector_to_KS(float r, float theta, float phi, float a,
                              float pr, float ptheta, float pphi,
                              thread float& pX, thread float& pY, thread float& pZ) {
    float J[3][3];
    jacobian_BL_to_KS(r, theta, phi, a, J);

    float A[3][3];
    // A = J^T, solve A * p_xyz = p_bl
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 3; ++i)
            A[j][i] = J[i][j];

    float b[3] = {pr, ptheta, pphi};
    float x[3];
    if (!solve3x3(A, b, x)) return false;
    pX = x[0]; pY = x[1]; pZ = x[2];
    return true;
}

static void KS_covector_to_BL(float r, float theta, float phi, float a,
                              float pX, float pY, float pZ,
                              thread float& pr, thread float& ptheta, thread float& pphi) {
    float J[3][3];
    jacobian_BL_to_KS(r, theta, phi, a, J);
    const float pxyz[3] = {pX, pY, pZ};
    pr = ptheta = pphi = 0.0f;
    for (int j = 0; j < 3; ++j) {
        float s = 0.0f;
        for (int i = 0; i < 3; ++i) s += J[i][j] * pxyz[i];
        if (j == 0) pr = s;
        if (j == 1) ptheta = s;
        if (j == 2) pphi = s;
    }
}

static void gUU_KS(float X, float Y, float Z, float M, float a, float Q,
                   thread float guu[4][4]) {
    const float r = r_KS(X, Y, Z, a);
    const float rr = max(r*r, 1e-12f);
    const float rho2 = rr + a*a*Z*Z/rr;
    const float H = (2.0f*M*r - Q*Q) / rho2;
    const float r2a2 = rr + a*a;

    // Ingoing KS null covector
    const float l0 = 1.0f;
    const float l1 = (r*X + a*Y) / r2a2;
    const float l2 = (r*Y - a*X) / r2a2;
    const float l3 = Z / max(r, 1e-6f);

    // l^a = eta^{ab} l_b
    const float lU[4] = {-l0, l1, l2, l3};
    for (int i=0;i<4;i++) for (int j=0;j<4;j++) guu[i][j]=0.0f;
    guu[0][0]=-1.0f; guu[1][1]=1.0f; guu[2][2]=1.0f; guu[3][3]=1.0f;
    for (int mu=0; mu<4; ++mu)
        for (int nu=0; nu<4; ++nu)
            guu[mu][nu] -= H * lU[mu] * lU[nu];
}

static float hamiltonian_KS(float X, float Y, float Z,
                            float pT, float pX, float pY, float pZ,
                            float M, float a, float Q) {
    float guu[4][4];
    gUU_KS(X, Y, Z, M, a, Q, guu);
    return 0.5f * (
        guu[0][0]*pT*pT + 2.0f*guu[0][1]*pT*pX + 2.0f*guu[0][2]*pT*pY + 2.0f*guu[0][3]*pT*pZ +
        guu[1][1]*pX*pX + guu[2][2]*pY*pY + guu[3][3]*pZ*pZ +
        2.0f*guu[1][2]*pX*pY + 2.0f*guu[1][3]*pX*pZ + 2.0f*guu[2][3]*pY*pZ
    );
}

static void geodesic_rhs_KS(float X, float Y, float Z,
                            float pT, float pX, float pY, float pZ,
                            float M, float a, float Q,
                            thread float& dX, thread float& dY, thread float& dZ,
                            thread float& dpX, thread float& dpY, thread float& dpZ) {
    float guu[4][4];
    gUU_KS(X, Y, Z, M, a, Q, guu);
    dX = guu[1][0]*pT + guu[1][1]*pX + guu[1][2]*pY + guu[1][3]*pZ;
    dY = guu[2][0]*pT + guu[2][1]*pX + guu[2][2]*pY + guu[2][3]*pZ;
    dZ = guu[3][0]*pT + guu[3][1]*pX + guu[3][2]*pY + guu[3][3]*pZ;

    // Force -dH/dx, analytic. H = (eta p p - F S^2)/2 with F = (2Mr - Q^2)/rho^2 and
    // S = l^a p_a, so dp_i = F_i S^2/2 + F S S_i. Central differences of two FP32
    // Hamiltonians lost most of their digits to cancellation (up to 9% force error,
    // grainy lensed sky); the BL forces had the same fix on 2026-09-09. Guards match
    // gUU_KS so the force and the velocity above describe the same Hamiltonian.
    const float r    = r_KS(X, Y, Z, a);
    const float rr   = max(r*r, 1e-12f);
    const float rg   = max(r, 1e-6f);
    const float a2   = a*a;
    const float Z2   = Z*Z;
    const float rho2 = rr + a2*Z2/rr;
    const float A    = rr + a2;
    const float F    = (2.0f*M*r - Q*Q) / rho2;
    const float l1   = (r*X + a*Y) / A;
    const float l2   = (r*Y - a*X) / A;
    const float l3   = Z / rg;
    const float S    = -pT + l1*pX + l2*pY + l3*pZ;

    // r(X,Y,Z) is implicit in r^4 - (R^2 - a^2) r^2 - a^2 Z^2 = 0, which gives
    // dr/dX = rX/rho^2, dr/dY = rY/rho^2, dr/dZ = Z (r^2 + a^2)/(r rho^2).
    const float dr[3] = {r*X/rho2, r*Y/rho2, Z*A/(rg*rho2)};
    const float rho2_r = 2.0f*r - 2.0f*a2*Z2/(rr*rg);   // d rho^2 / dr at fixed Z
    float force[3];
    for (int i = 0; i < 3; ++i) {
        const float dri    = dr[i];
        const float drho2  = rho2_r*dri + ((i == 2) ? 2.0f*a2*Z/rr : 0.0f);
        const float dF     = (2.0f*M*dri - F*drho2) / rho2;
        const float dN1    = dri*X + ((i == 0) ? r : 0.0f) + ((i == 1) ? a : 0.0f);
        const float dN2    = dri*Y + ((i == 1) ? r : 0.0f) - ((i == 0) ? a : 0.0f);
        const float dl1    = (dN1 - l1*2.0f*r*dri) / A;
        const float dl2    = (dN2 - l2*2.0f*r*dri) / A;
        const float dl3    = (((i == 2) ? 1.0f : 0.0f) - l3*dri) / rg;
        const float dS     = pX*dl1 + pY*dl2 + pZ*dl3;
        force[i] = 0.5f*dF*S*S + F*S*dS;
    }
    dpX = force[0];
    dpY = force[1];
    dpZ = force[2];
}

// Direction of travel of an escaping ray, as (theta, phi) on the sky; mirrors
// sky_direction (geodesic.hpp). The background is at infinity, so it is looked
// up by direction, not by where the ray crosses r = 1.05 r_obs (11 deg off).
static void bl_sky_direction(float r, float theta, float phi, float pr, float pth,
                             float pt, float pphi, float M, float a, float Q, float L,
                             thread float& theta_sky, thread float& phi_sky) {
    float dr, dth, dph, dpr, dpth;
    geodesic_rhs(r, theta, pr, pth, pt, pphi, M, a, Q, L, dr, dth, dph, dpr, dpth);
    const float st = sin(theta), ct = cos(theta), cph = cos(phi), sph = sin(phi);
    const float vr = dr, vt = r * dth, vp = r * st * dph;
    const float x = st*cph*vr + ct*cph*vt - sph*vp;
    const float y = st*sph*vr + ct*sph*vt + cph*vp;
    const float z = ct*vr - st*vt;
    theta_sky = atan2(sqrt(x*x + y*y), z);
    phi_sky = atan2(y, x);
}

// KS Cartesian axes are flat at infinity: no azimuth twist on a direction.
static void ks_sky_direction(float X, float Y, float Z, float pT, float pX, float pY, float pZ,
                             float M, float a, float Q,
                             thread float& theta_sky, thread float& phi_sky) {
    float dX, dY, dZ, dpX, dpY, dpZ;
    geodesic_rhs_KS(X, Y, Z, pT, pX, pY, pZ, M, a, Q, dX, dY, dZ, dpX, dpY, dpZ);
    theta_sky = atan2(sqrt(dX*dX + dY*dY), dZ);
    phi_sky = atan2(dY, dX);
}

static void rk4_KS(thread float& X, thread float& Y, thread float& Z,
                   thread float& pX, thread float& pY, thread float& pZ,
                   float pT, float M, float a, float Q, float dlam) {
    float dX1,dY1,dZ1,dpX1,dpY1,dpZ1;
    float dX2,dY2,dZ2,dpX2,dpY2,dpZ2;
    float dX3,dY3,dZ3,dpX3,dpY3,dpZ3;
    float dX4,dY4,dZ4,dpX4,dpY4,dpZ4;

    geodesic_rhs_KS(X, Y, Z, pT, pX, pY, pZ, M, a, Q, dX1,dY1,dZ1,dpX1,dpY1,dpZ1);
    geodesic_rhs_KS(X+0.5f*dlam*dX1, Y+0.5f*dlam*dY1, Z+0.5f*dlam*dZ1,
                    pT, pX+0.5f*dlam*dpX1, pY+0.5f*dlam*dpY1, pZ+0.5f*dlam*dpZ1,
                    M, a, Q, dX2,dY2,dZ2,dpX2,dpY2,dpZ2);
    geodesic_rhs_KS(X+0.5f*dlam*dX2, Y+0.5f*dlam*dY2, Z+0.5f*dlam*dZ2,
                    pT, pX+0.5f*dlam*dpX2, pY+0.5f*dlam*dpY2, pZ+0.5f*dlam*dpZ2,
                    M, a, Q, dX3,dY3,dZ3,dpX3,dpY3,dpZ3);
    geodesic_rhs_KS(X+dlam*dX3, Y+dlam*dY3, Z+dlam*dZ3,
                    pT, pX+dlam*dpX3, pY+dlam*dpY3, pZ+dlam*dpZ3,
                    M, a, Q, dX4,dY4,dZ4,dpX4,dpY4,dpZ4);

    X  += dlam/6.0f*(dX1  +2.0f*dX2  +2.0f*dX3  +dX4);
    Y  += dlam/6.0f*(dY1  +2.0f*dY2  +2.0f*dY3  +dY4);
    Z  += dlam/6.0f*(dZ1  +2.0f*dZ2  +2.0f*dZ3  +dZ4);
    pX += dlam/6.0f*(dpX1 +2.0f*dpX2 +2.0f*dpX3 +dpX4);
    pY += dlam/6.0f*(dpY1 +2.0f*dpY2 +2.0f*dpY3 +dpY4);
    pZ += dlam/6.0f*(dpZ1 +2.0f*dpZ2 +2.0f*dpZ3 +dpZ4);
}

struct KSState {
    float X, Y, Z, pX, pY, pZ;
};

struct KSDeriv {
    float dX, dY, dZ, dpX, dpY, dpZ;
};

static KSDeriv eval_ks_rhs_state(thread const KSState& s,
                                 float pT, float M, float a, float Q) {
    KSDeriv k{};
    geodesic_rhs_KS(s.X, s.Y, s.Z, pT, s.pX, s.pY, s.pZ, M, a, Q,
                    k.dX, k.dY, k.dZ, k.dpX, k.dpY, k.dpZ);
    return k;
}

static bool dopri5_adaptive_ks(thread float& X, thread float& Y, thread float& Z,
                               thread float& pX, thread float& pY, thread float& pZ,
                               thread float& h,
                               float pT, float M, float a, float Q,
                               float tol) {
    const KSState s0{X, Y, Z, pX, pY, pZ};
    const KSDeriv k1 = eval_ks_rhs_state(s0, pT, M, a, Q);

    KSState s2 = s0;
    s2.X  += h * (1.0f/5.0f) * k1.dX;  s2.Y  += h * (1.0f/5.0f) * k1.dY;  s2.Z  += h * (1.0f/5.0f) * k1.dZ;
    s2.pX += h * (1.0f/5.0f) * k1.dpX; s2.pY += h * (1.0f/5.0f) * k1.dpY; s2.pZ += h * (1.0f/5.0f) * k1.dpZ;
    const KSDeriv k2 = eval_ks_rhs_state(s2, pT, M, a, Q);

    KSState s3 = s0;
    s3.X  += h * (3.0f/40.0f*k1.dX  + 9.0f/40.0f*k2.dX);
    s3.Y  += h * (3.0f/40.0f*k1.dY  + 9.0f/40.0f*k2.dY);
    s3.Z  += h * (3.0f/40.0f*k1.dZ  + 9.0f/40.0f*k2.dZ);
    s3.pX += h * (3.0f/40.0f*k1.dpX + 9.0f/40.0f*k2.dpX);
    s3.pY += h * (3.0f/40.0f*k1.dpY + 9.0f/40.0f*k2.dpY);
    s3.pZ += h * (3.0f/40.0f*k1.dpZ + 9.0f/40.0f*k2.dpZ);
    const KSDeriv k3 = eval_ks_rhs_state(s3, pT, M, a, Q);

    KSState s4 = s0;
    s4.X  += h * (44.0f/45.0f*k1.dX  - 56.0f/15.0f*k2.dX  + 32.0f/9.0f*k3.dX);
    s4.Y  += h * (44.0f/45.0f*k1.dY  - 56.0f/15.0f*k2.dY  + 32.0f/9.0f*k3.dY);
    s4.Z  += h * (44.0f/45.0f*k1.dZ  - 56.0f/15.0f*k2.dZ  + 32.0f/9.0f*k3.dZ);
    s4.pX += h * (44.0f/45.0f*k1.dpX - 56.0f/15.0f*k2.dpX + 32.0f/9.0f*k3.dpX);
    s4.pY += h * (44.0f/45.0f*k1.dpY - 56.0f/15.0f*k2.dpY + 32.0f/9.0f*k3.dpY);
    s4.pZ += h * (44.0f/45.0f*k1.dpZ - 56.0f/15.0f*k2.dpZ + 32.0f/9.0f*k3.dpZ);
    const KSDeriv k4 = eval_ks_rhs_state(s4, pT, M, a, Q);

    KSState s5 = s0;
    s5.X  += h * (19372.0f/6561.0f*k1.dX  - 25360.0f/2187.0f*k2.dX  + 64448.0f/6561.0f*k3.dX  - 212.0f/729.0f*k4.dX);
    s5.Y  += h * (19372.0f/6561.0f*k1.dY  - 25360.0f/2187.0f*k2.dY  + 64448.0f/6561.0f*k3.dY  - 212.0f/729.0f*k4.dY);
    s5.Z  += h * (19372.0f/6561.0f*k1.dZ  - 25360.0f/2187.0f*k2.dZ  + 64448.0f/6561.0f*k3.dZ  - 212.0f/729.0f*k4.dZ);
    s5.pX += h * (19372.0f/6561.0f*k1.dpX - 25360.0f/2187.0f*k2.dpX + 64448.0f/6561.0f*k3.dpX - 212.0f/729.0f*k4.dpX);
    s5.pY += h * (19372.0f/6561.0f*k1.dpY - 25360.0f/2187.0f*k2.dpY + 64448.0f/6561.0f*k3.dpY - 212.0f/729.0f*k4.dpY);
    s5.pZ += h * (19372.0f/6561.0f*k1.dpZ - 25360.0f/2187.0f*k2.dpZ + 64448.0f/6561.0f*k3.dpZ - 212.0f/729.0f*k4.dpZ);
    const KSDeriv k5 = eval_ks_rhs_state(s5, pT, M, a, Q);

    KSState s6 = s0;
    s6.X  += h * (9017.0f/3168.0f*k1.dX  - 355.0f/33.0f*k2.dX  + 46732.0f/5247.0f*k3.dX  + 49.0f/176.0f*k4.dX  - 5103.0f/18656.0f*k5.dX);
    s6.Y  += h * (9017.0f/3168.0f*k1.dY  - 355.0f/33.0f*k2.dY  + 46732.0f/5247.0f*k3.dY  + 49.0f/176.0f*k4.dY  - 5103.0f/18656.0f*k5.dY);
    s6.Z  += h * (9017.0f/3168.0f*k1.dZ  - 355.0f/33.0f*k2.dZ  + 46732.0f/5247.0f*k3.dZ  + 49.0f/176.0f*k4.dZ  - 5103.0f/18656.0f*k5.dZ);
    s6.pX += h * (9017.0f/3168.0f*k1.dpX - 355.0f/33.0f*k2.dpX + 46732.0f/5247.0f*k3.dpX + 49.0f/176.0f*k4.dpX - 5103.0f/18656.0f*k5.dpX);
    s6.pY += h * (9017.0f/3168.0f*k1.dpY - 355.0f/33.0f*k2.dpY + 46732.0f/5247.0f*k3.dpY + 49.0f/176.0f*k4.dpY - 5103.0f/18656.0f*k5.dpY);
    s6.pZ += h * (9017.0f/3168.0f*k1.dpZ - 355.0f/33.0f*k2.dpZ + 46732.0f/5247.0f*k3.dpZ + 49.0f/176.0f*k4.dpZ - 5103.0f/18656.0f*k5.dpZ);
    const KSDeriv k6 = eval_ks_rhs_state(s6, pT, M, a, Q);

    KSState y5 = s0;
    y5.X  += h * (35.0f/384.0f*k1.dX  + 500.0f/1113.0f*k3.dX  + 125.0f/192.0f*k4.dX  - 2187.0f/6784.0f*k5.dX  + 11.0f/84.0f*k6.dX);
    y5.Y  += h * (35.0f/384.0f*k1.dY  + 500.0f/1113.0f*k3.dY  + 125.0f/192.0f*k4.dY  - 2187.0f/6784.0f*k5.dY  + 11.0f/84.0f*k6.dY);
    y5.Z  += h * (35.0f/384.0f*k1.dZ  + 500.0f/1113.0f*k3.dZ  + 125.0f/192.0f*k4.dZ  - 2187.0f/6784.0f*k5.dZ  + 11.0f/84.0f*k6.dZ);
    y5.pX += h * (35.0f/384.0f*k1.dpX + 500.0f/1113.0f*k3.dpX + 125.0f/192.0f*k4.dpX - 2187.0f/6784.0f*k5.dpX + 11.0f/84.0f*k6.dpX);
    y5.pY += h * (35.0f/384.0f*k1.dpY + 500.0f/1113.0f*k3.dpY + 125.0f/192.0f*k4.dpY - 2187.0f/6784.0f*k5.dpY + 11.0f/84.0f*k6.dpY);
    y5.pZ += h * (35.0f/384.0f*k1.dpZ + 500.0f/1113.0f*k3.dpZ + 125.0f/192.0f*k4.dpZ - 2187.0f/6784.0f*k5.dpZ + 11.0f/84.0f*k6.dpZ);

    const KSDeriv k7 = eval_ks_rhs_state(y5, pT, M, a, Q);

    KSState y4 = s0;
    y4.X  += h * (5179.0f/57600.0f*k1.dX  + 7571.0f/16695.0f*k3.dX  + 393.0f/640.0f*k4.dX  - 92097.0f/339200.0f*k5.dX  + 187.0f/2100.0f*k6.dX  + 1.0f/40.0f*k7.dX);
    y4.Y  += h * (5179.0f/57600.0f*k1.dY  + 7571.0f/16695.0f*k3.dY  + 393.0f/640.0f*k4.dY  - 92097.0f/339200.0f*k5.dY  + 187.0f/2100.0f*k6.dY  + 1.0f/40.0f*k7.dY);
    y4.Z  += h * (5179.0f/57600.0f*k1.dZ  + 7571.0f/16695.0f*k3.dZ  + 393.0f/640.0f*k4.dZ  - 92097.0f/339200.0f*k5.dZ  + 187.0f/2100.0f*k6.dZ  + 1.0f/40.0f*k7.dZ);
    y4.pX += h * (5179.0f/57600.0f*k1.dpX + 7571.0f/16695.0f*k3.dpX + 393.0f/640.0f*k4.dpX - 92097.0f/339200.0f*k5.dpX + 187.0f/2100.0f*k6.dpX + 1.0f/40.0f*k7.dpX);
    y4.pY += h * (5179.0f/57600.0f*k1.dpY + 7571.0f/16695.0f*k3.dpY + 393.0f/640.0f*k4.dpY - 92097.0f/339200.0f*k5.dpY + 187.0f/2100.0f*k6.dpY + 1.0f/40.0f*k7.dpY);
    y4.pZ += h * (5179.0f/57600.0f*k1.dpZ + 7571.0f/16695.0f*k3.dpZ + 393.0f/640.0f*k4.dpZ - 92097.0f/339200.0f*k5.dpZ + 187.0f/2100.0f*k6.dpZ + 1.0f/40.0f*k7.dpZ);

    const float sX = tol * (1.0f + abs(s0.X));
    const float sY = tol * (1.0f + abs(s0.Y));
    const float sZ = tol * (1.0f + abs(s0.Z));
    const float spX = tol * (1.0f + abs(s0.pX));
    const float spY = tol * (1.0f + abs(s0.pY));
    const float spZ = tol * (1.0f + abs(s0.pZ));
    const float er0 = (y5.X - y4.X) / max(sX, 1e-12f);
    const float er1 = (y5.Y - y4.Y) / max(sY, 1e-12f);
    const float er2 = (y5.Z - y4.Z) / max(sZ, 1e-12f);
    const float er3 = (y5.pX - y4.pX) / max(spX, 1e-12f);
    const float er4 = (y5.pY - y4.pY) / max(spY, 1e-12f);
    const float er5 = (y5.pZ - y4.pZ) / max(spZ, 1e-12f);
    const float err = sqrt((er0*er0 + er1*er1 + er2*er2 + er3*er3 + er4*er4 + er5*er5) / 6.0f);

    if (!isfinite(err)) {
        h = max(h * 0.5f, ADAPT_H_MIN);
        return false;
    }

    if (err <= 1.0f || h < ADAPT_H_MIN) {
        X = y5.X; Y = y5.Y; Z = y5.Z; pX = y5.pX; pY = y5.pY; pZ = y5.pZ;
        const float fac = (err > ADAPT_ERR_TINY_DOPRI) ? 0.9f * pow(1.0f/err, 0.2f) : 2.0f;
        h = clamp(h * fac, ADAPT_H_MIN, ADAPT_H_MAX);
        return true;
    }

    h = adapt_shrink(h, err);
    return false;
}

static bool adaptive_step_ks(thread float& X, thread float& Y, thread float& Z,
                             thread float& pX, thread float& pY, thread float& pZ,
                             thread float& h,
                             float pT, float M, float a, float Q,
                             int integrator_mode,
                             float tol) {
    tol = max(tol, ADAPT_TOL_MIN_F32);
    if (integrator_mode == 1) {
        return dopri5_adaptive_ks(X, Y, Z, pX, pY, pZ, h, pT, M, a, Q, tol);
    }

    const float step_used = h;
    float X_h = X, Y_h = Y, Z_h = Z, pX_h = pX, pY_h = pY, pZ_h = pZ;
    rk4_KS(X_h, Y_h, Z_h, pX_h, pY_h, pZ_h, pT, M, a, Q, step_used);

    float X_f = X, Y_f = Y, Z_f = Z, pX_f = pX, pY_f = pY, pZ_f = pZ;
    rk4_KS(X_f, Y_f, Z_f, pX_f, pY_f, pZ_f, pT, M, a, Q, step_used*0.5f);
    rk4_KS(X_f, Y_f, Z_f, pX_f, pY_f, pZ_f, pT, M, a, Q, step_used*0.5f);

    // Same scaled norm as the BL path; see adaptive_step_bl for why an absolute
    // norm stalls the integrator in float32.
    const float e_pos = rk4_scaled_err(float3(X_h-X_f, Y_h-Y_f, Z_h-Z_f),
                                       float3(X, Y, Z), tol);
    const float e_mom = rk4_scaled_err(float3(pX_h-pX_f, pY_h-pY_f, pZ_h-pZ_f),
                                       float3(pX, pY, pZ), tol);
    const float err = sqrt(0.5f*(e_pos*e_pos + e_mom*e_mom));
    if (err <= 1.0f || h <= ADAPT_H_MIN) {
        X = X_f; Y = Y_f; Z = Z_f; pX = pX_f; pY = pY_f; pZ = pZ_f;
        h = adapt_grow(h, err);
        return true;
    }
    h = adapt_shrink(h, err);
    return false;
}

// ── Separable Kerr semi-analytic path (BL, Q=0, Lambda=0) ───
struct SeparableConsts {
    float M, a;
    float E;   // E = -p_t
    float Lz;  // p_phi
    float Qc;  // Carter constant
};

// Mino time tau (d lambda = Sigma d tau), second order: r'' = R'/2,
// theta'' = Theta'/2, with ur^2 = R, uth^2 = Theta as first integrals.
// Mirrors renderer/tracer_separable.hpp.
struct SeparableState {
    float r, theta, phi;
    float ur, uth;   // dr/dtau, dtheta/dtau
};

struct SeparableRate { float r, theta, phi, ur, uth; };

static float kerr_sep_delta(thread const SeparableConsts& c, float r) {
    return r*r - 2.0f*c.M*r + c.a*c.a;
}

static float kerr_sep_R(thread const SeparableConsts& c, float r) {
    const float r2 = r*r;
    const float P = c.E*(r2 + c.a*c.a) - c.a*c.Lz;
    const float K = c.Qc + (c.Lz - c.a*c.E)*(c.Lz - c.a*c.E);
    return P*P - kerr_sep_delta(c, r) * K;
}

static float kerr_sep_Theta(thread const SeparableConsts& c, float theta) {
    const float st = sin(theta);
    const float ct = cos(theta);
    const float st2 = max(st*st, 1e-14f);
    return c.Qc - ct*ct * (c.Lz*c.Lz/st2 - c.a*c.a*c.E*c.E);
}

static bool kerr_sep_rhs(thread const SeparableConsts& c, thread const SeparableState& s,
                         thread SeparableRate& d) {
    const float st = max(sin(s.theta), 1e-7f);
    const float ct = cos(s.theta);
    const float delta = kerr_sep_delta(c, s.r);
    const float P = c.E*(s.r*s.r + c.a*c.a) - c.a*c.Lz;
    const float K = c.Qc + (c.Lz - c.a*c.E)*(c.Lz - c.a*c.E);

    d.r     = s.ur;
    d.theta = s.uth;
    d.phi   = c.Lz/(st*st) + c.a*(P/max(delta, 1e-14f) - c.E);
    d.ur    = 2.0f*c.E*s.r*P - (s.r - c.M)*K;                     // R'/2
    d.uth   = c.Lz*c.Lz*ct/(st*st*st) - c.a*c.a*c.E*c.E*st*ct;    // Theta'/2
    return isfinite(d.phi) && isfinite(d.ur) && isfinite(d.uth);
}

static SeparableState sep_advance(thread const SeparableState& s, thread const SeparableRate& d, float h) {
    SeparableState o;
    o.r = s.r + h*d.r; o.theta = s.theta + h*d.theta; o.phi = s.phi + h*d.phi;
    o.ur = s.ur + h*d.ur; o.uth = s.uth + h*d.uth;
    return o;
}

static bool rk4_step_separable_kerr(thread const SeparableConsts& c, thread SeparableState& s, float h) {
    SeparableRate k1, k2, k3, k4;
    if (!kerr_sep_rhs(c, s, k1)) return false;
    SeparableState t = sep_advance(s, k1, 0.5f*h);
    if (!kerr_sep_rhs(c, t, k2)) return false;
    t = sep_advance(s, k2, 0.5f*h);
    if (!kerr_sep_rhs(c, t, k3)) return false;
    t = sep_advance(s, k3, h);
    if (!kerr_sep_rhs(c, t, k4)) return false;
    s.r     += h/6.0f*(k1.r     + 2.0f*k2.r     + 2.0f*k3.r     + k4.r);
    s.theta += h/6.0f*(k1.theta + 2.0f*k2.theta + 2.0f*k3.theta + k4.theta);
    s.phi   += h/6.0f*(k1.phi   + 2.0f*k2.phi   + 2.0f*k3.phi   + k4.phi);
    s.ur    += h/6.0f*(k1.ur    + 2.0f*k2.ur    + 2.0f*k3.ur    + k4.ur);
    s.uth   += h/6.0f*(k1.uth   + 2.0f*k2.uth   + 2.0f*k3.uth   + k4.uth);
    return isfinite(s.r) && isfinite(s.theta) && isfinite(s.phi)
        && isfinite(s.ur) && isfinite(s.uth);
}

// Step doubling; h is a Mino-time step. Phase-space norm of the BL integrator.
static bool rk4_adaptive_separable_kerr(thread const SeparableConsts& c,
                                        thread SeparableState& s,
                                        thread float& h,
                                        float tol = 1e-6f) {
    const SeparableState s0 = s;

    SeparableState sA = s0;
    if (!rk4_step_separable_kerr(c, sA, h)) {
        h *= 0.5f;
        return false;
    }

    SeparableState sB = s0;
    if (!rk4_step_separable_kerr(c, sB, 0.5f*h) ||
        !rk4_step_separable_kerr(c, sB, 0.5f*h)) {
        h *= 0.5f;
        return false;
    }

    // Relative, floored like rk4_scaled_err: an absolute 1e-7 is below FP32
    // rounding of r ~ 60 and would never be met.
    tol = max(tol, ADAPT_TOL_MIN_F32);
    const float delta = max(abs(kerr_sep_delta(c, sB.r)), 1e-14f);
    const float4 diff = float4(sA.r - sB.r, sA.theta - sB.theta,
                               (sA.ur - sB.ur) / delta, sA.uth - sB.uth);
    const float4 y = float4(sB.r, sB.theta, sB.ur / delta, sB.uth);
    const float e_phi = (sA.phi - sB.phi) / (15.0f * tol * (1.0f + abs(sB.phi)));
    const float e4 = rk4_scaled_err(diff, y, tol);
    const float err = sqrt((4.0f*e4*e4 + e_phi*e_phi) / 5.0f);

    if (!isfinite(err)) {
        h *= 0.5f;
        return false;
    }

    if (err <= 1.0f) {
        s = sB;
        h *= (err > 1e-8f) ? min(4.0f, 0.9f * pow(1.0f/err, 0.2f)) : 4.0f;
        return true;
    }

    h *= max(0.1f, 0.9f * pow(1.0f/err, 0.25f));
    return false;
}

// State where f = 0 inside the accepted step s_prev -> s_prev + h: RK4 sub-step
// of alpha*h, alpha corrected by Newton. kind 0: theta = pi/2; kind 1: r = target.
static SeparableState sep_locate_event(thread const SeparableConsts& c,
                                       thread const SeparableState& s_prev,
                                       float h, thread float& alpha, int kind, float target) {
    SeparableState x = s_prev;
    for (int it = 0; it < 6; ++it) {
        x = s_prev;
        if (!rk4_step_separable_kerr(c, x, alpha*h)) return x;
        const float f = (kind == 0) ? (x.theta - M_PI_2_F) : (x.r - target);
        const float rate = ((kind == 0) ? x.uth : x.ur) * h;
        if (!(abs(rate) > 0.0f)) return x;
        const float next = clamp(alpha - f/rate, 0.0f, 1.0f);
        const bool done = abs(next - alpha) < 1e-7f;
        alpha = next;
        if (done) break;
    }
    x = s_prev;
    rk4_step_separable_kerr(c, x, alpha*h);
    return x;
}

// ── Elliptic-closed helpers (GPU) ────────────────────────────
struct Cx { float re, im; };
static Cx cx_make(float re, float im) { Cx z{re, im}; return z; }
static Cx cx_add(Cx a, Cx b) { return cx_make(a.re + b.re, a.im + b.im); }
static Cx cx_sub(Cx a, Cx b) { return cx_make(a.re - b.re, a.im - b.im); }
static Cx cx_mul(Cx a, Cx b) {
    return cx_make(a.re*b.re - a.im*b.im, a.re*b.im + a.im*b.re);
}
static Cx cx_add_scalar(Cx a, float s) { return cx_make(a.re + s, a.im); }
static float cx_abs(Cx a) { return sqrt(a.re*a.re + a.im*a.im); }
static Cx cx_div(Cx a, Cx b) {
    const float den = b.re*b.re + b.im*b.im;
    if (den < 1e-20f) return cx_make(NAN, NAN);
    return cx_make((a.re*b.re + a.im*b.im)/den, (a.im*b.re - a.re*b.im)/den);
}

static float carlson_rf(float x, float y, float z) {
    if (!(x >= 0.0f && y >= 0.0f && z >= 0.0f)) return NAN;
    if (!(isfinite(x) && isfinite(y) && isfinite(z))) return NAN;

    float xn = x, yn = y, zn = z;
    constexpr float ERR_TOL = 1e-6f;
    for (int it = 0; it < 48; ++it) {
        const float mu = (xn + yn + zn) / 3.0f;
        if (!(mu > 0.0f) || !isfinite(mu)) return NAN;

        const float X = 1.0f - xn / mu;
        const float Y = 1.0f - yn / mu;
        const float Z = 1.0f - zn / mu;
        const float eps = max(max(abs(X), abs(Y)), abs(Z));
        if (eps < ERR_TOL) {
            const float E2 = X*Y - Z*Z;
            const float E3 = X*Y*Z;
            const float corr =
                1.0f
                - E2 / 10.0f
                + E3 / 14.0f
                + (E2*E2) / 24.0f
                - (3.0f * E2 * E3) / 44.0f;
            return corr / sqrt(mu);
        }

        const float sx = sqrt(xn);
        const float sy = sqrt(yn);
        const float sz = sqrt(zn);
        const float lam = sx*sy + sx*sz + sy*sz;
        xn = 0.25f * (xn + lam);
        yn = 0.25f * (yn + lam);
        zn = 0.25f * (zn + lam);
    }
    return NAN;
}

static float ellint_K_complete(float m) {
    if (!(m >= 0.0f && m < 1.0f)) return NAN;
    return carlson_rf(0.0f, 1.0f - m, 1.0f);
}

// F(phi|m) for any real amplitude: F(phi + n*pi) = 2nK + F(phi). Mirrors the CPU.
static float ellint_F_incomplete(float phi, float m) {
    const float n = rint(phi / M_PI_F);
    const float p = phi - n * M_PI_F;            // in [-pi/2, pi/2]
    const float s = sin(p);
    const float c = cos(p);
    const float y = 1.0f - m*s*s;
    if (y <= 0.0f) return NAN;
    const float principal = s * carlson_rf(c*c, y, 1.0f);
    if (n == 0.0f) return principal;
    return 2.0f * n * ellint_K_complete(m) + principal;
}

static float jacobi_sn2_from_u(float u, float m, float Kc) {
    if (!(m >= 0.0f && m < 1.0f) || !(Kc > 0.0f) || !isfinite(u)) return NAN;
    float ur = fmod(u, 2.0f*Kc);
    if (ur < 0.0f) ur += 2.0f*Kc;
    if (ur > Kc) ur = 2.0f*Kc - ur;

    float lo = 0.0f, hi = 0.5f * M_PI_F;
    for (int it = 0; it < 40; ++it) {
        const float mid = 0.5f * (lo + hi);
        const float Fm = ellint_F_incomplete(mid, m);
        if (!isfinite(Fm)) return NAN;
        if (Fm < ur) lo = mid; else hi = mid;
    }
    const float s = sin(0.5f * (lo + hi));
    return s*s;
}

static Cx eval_monic_quartic(float b0, float b1, float b2, float b3, Cx z) {
    Cx v = cx_add_scalar(z, b0);
    v = cx_add(cx_mul(v, z), cx_make(b1, 0.0f));
    v = cx_add(cx_mul(v, z), cx_make(b2, 0.0f));
    v = cx_add(cx_mul(v, z), cx_make(b3, 0.0f));
    return v;
}

static void quartic_roots_monic_complex(float b0, float b1, float b2, float b3,
                                        thread Cx roots_out[4]) {
    const float radius = 1.0f + max(max(abs(b0), abs(b1)), max(abs(b2), abs(b3)));
    // Starts at radius * w^k, w = (0.4 + 0.9i)/|0.4 + 0.9i|. A start set symmetric
    // about the real axis stays symmetric under the iteration for real
    // coefficients, so its conjugate pair can never split into two real roots.
    const Cx w = cx_make(0.40613847f, 0.91381155f);
    Cx z[4];
    z[0] = cx_make(radius, 0.0f);
    for (int k = 1; k < 4; ++k) z[k] = cx_mul(z[k-1], w);

    for (int it = 0; it < 96; ++it) {
        float max_delta = 0.0f;
        Cx zn[4];
        for (int i = 0; i < 4; ++i) {
            Cx den = cx_make(1.0f, 0.0f);
            for (int j = 0; j < 4; ++j) {
                if (i == j) continue;
                den = cx_mul(den, cx_sub(z[i], z[j]));
            }
            if (cx_abs(den) < 1e-16f) den = cx_make(1e-16f, 0.0f);
            const Cx pz = eval_monic_quartic(b0, b1, b2, b3, z[i]);
            const Cx delta = cx_div(pz, den);
            zn[i] = cx_sub(z[i], delta);
            max_delta = max(max_delta, cx_abs(delta));
        }
        for (int i = 0; i < 4; ++i) z[i] = zn[i];
        if (max_delta < 1e-6f) break;
    }

    for (int i = 0; i < 4; ++i) roots_out[i] = z[i];
}

static bool jacobi_sn_cn_from_u(float u, float m, float Kc,
                                thread float& sn_out,
                                thread float& cn_out) {
    if (!(m >= 0.0f && m < 1.0f) || !(Kc > 0.0f) || !isfinite(u)) return false;

    const float fourK = 4.0f * Kc;
    float ur = fmod(u, fourK);
    if (ur < 0.0f) ur += fourK;

    int quadrant = 0;
    if (ur > 2.0f * Kc) {
        ur -= 2.0f * Kc;
        quadrant = 2;
    }
    if (ur > Kc) {
        ur = 2.0f * Kc - ur;
        quadrant ^= 1;
    }

    float lo = 0.0f;
    float hi = 0.5f * M_PI_F;
    for (int it = 0; it < 42; ++it) {
        const float mid = 0.5f * (lo + hi);
        const float Fm = ellint_F_incomplete(mid, m);
        if (!isfinite(Fm)) return false;
        if (Fm < ur) lo = mid; else hi = mid;
    }

    const float phi = 0.5f * (lo + hi);
    float sn = sin(phi);
    float cn = cos(phi);

    // sn(2K - u) = sn(u), cn(2K - u) = -cn(u); sn(u + 2K) = -sn(u), cn(u + 2K) = -cn(u).
    if ((quadrant & 1) != 0) cn = -cn;
    if ((quadrant & 2) != 0) { sn = -sn; cn = -cn; }

    sn_out = sn;
    cn_out = cn;
    return true;
}

static bool jacobi_sc_from_u(float u, float m, float Kc,
                             thread float& sc_out) {
    float sn = 0.0f, cn = 0.0f;
    if (!jacobi_sn_cn_from_u(u, m, Kc, sn, cn)) return false;
    if (abs(cn) < 1e-8f) return false;
    sc_out = sn / cn;
    return true;
}

enum {
    ELLIPTIC_REGION_I_II_REAL4 = 0,
    ELLIPTIC_REGION_III_REAL2_COMPLEX2 = 1,
    ELLIPTIC_REGION_IV_COMPLEX4 = 2
};

struct EllipticRadialMap {
    int   radial_case = ELLIPTIC_REGION_I_II_REAL4;

    float r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f;
    float m = 0.0f;
    float Kc = 0.0f;
    float omega = 0.0f;
    float X0 = 0.0f;

    int phase_sign = 1;
    int tau_sign = 1;

    float A = 0.0f, B = 0.0f;
    float r_lo = 0.0f, r_hi = 0.0f;

    float a2 = 0.0f;
    float b1 = 0.0f;
    float g0 = 0.0f;
};

static float elliptic_radial_r_from_phase(thread const EllipticRadialMap& mp, float X) {
    if (mp.radial_case == ELLIPTIC_REGION_I_II_REAL4) {
        const float sn2 = jacobi_sn2_from_u(X, mp.m, mp.Kc);
        if (!isfinite(sn2)) return NAN;

        const float r24 = (mp.r2 - mp.r4);
        const float r14 = (mp.r1 - mp.r4);
        const float den = r24 - r14 * sn2;
        if (abs(den) < 1e-8f) return NAN;
        return (mp.r1 * r24 - mp.r2 * r14 * sn2) / den;
    }

    if (mp.radial_case == ELLIPTIC_REGION_III_REAL2_COMPLEX2) {
        float sn = 0.0f, cn = 0.0f;
        if (!jacobi_sn_cn_from_u(X, mp.m, mp.Kc, sn, cn)) return NAN;

        const float num = (mp.B * mp.r_hi - mp.A * mp.r_lo)
                        + (mp.B * mp.r_hi + mp.A * mp.r_lo) * cn;
        const float den = (mp.B - mp.A) + (mp.B + mp.A) * cn;
        if (abs(den) < 1e-8f) return NAN;
        return num / den;
    }

    float sc = 0.0f;
    if (!jacobi_sc_from_u(X, mp.m, mp.Kc, sc)) return NAN;
    const float den = 1.0f + mp.g0 * sc;
    if (abs(den) < 1e-8f) return NAN;
    return -mp.a2 * ((mp.g0 - sc) / den) - mp.b1;
}

static float conj_dist_cx(Cx a, Cx b) {
    return sqrt((a.re - b.re)*(a.re - b.re) + (a.im + b.im)*(a.im + b.im));
}

static void pair_params_cx(Cx zp, Cx zn,
                           thread float& b,
                           thread float& a) {
    b = 0.5f * (zp.re + zn.re);
    a = 0.5f * (abs(zp.im) + abs(zn.im));
}

static void align_initial_radial_sign(thread EllipticRadialMap& mp,
                                      float dr0,
                                      bool flip_phase,
                                      bool flip_tau) {
    if (abs(dr0) < 1e-10f) return;

    const float probe_tau = 1e-4f;
    const float Xp = float(mp.phase_sign) * mp.X0
                   + float(mp.tau_sign) * mp.omega * probe_tau;
    const float Xm = float(mp.phase_sign) * mp.X0
                   - float(mp.tau_sign) * mp.omega * probe_tau;
    const float rp = elliptic_radial_r_from_phase(mp, Xp);
    const float rm = elliptic_radial_r_from_phase(mp, Xm);
    if (!isfinite(rp) || !isfinite(rm)) return;

    const bool want_out = (dr0 >= 0.0f);
    const bool is_out = (rp >= rm);
    if (want_out == is_out) return;

    if (flip_phase) mp.phase_sign *= -1;
    if (flip_tau)   mp.tau_sign *= -1;
}

static bool init_elliptic_radial_map(thread const SeparableConsts& c,
                                     float r0, float dr0,
                                     thread EllipticRadialMap& out) {
    const float Kpot = c.Qc + (c.Lz - c.a*c.E)*(c.Lz - c.a*c.E);
    const float A0 = c.E*c.a*c.a - c.a*c.Lz;
    const float c4 = c.E*c.E;
    if (!(c4 > 1e-10f)) return false;
    const float c2 = 2.0f*c.E*A0 - Kpot;
    const float c1 = 2.0f*c.M*Kpot;
    const float c0 = A0*A0 - c.a*c.a*Kpot;

    // Monic quartic R/E^2: radial frequencies carry a factor E (same Mino time as theta).
    Cx roots[4];
    quartic_roots_monic_complex(0.0f, c2/c4, c1/c4, c0/c4, roots);

    float real_roots[4];
    Cx complex_roots[4];
    int nreal = 0;
    int ncomplex = 0;

    for (int i = 0; i < 4; ++i) {
        if (!isfinite(roots[i].re) || !isfinite(roots[i].im)) return false;
        const float tol_im = 1e-4f * max(1.0f, abs(roots[i].re));
        if (abs(roots[i].im) <= tol_im) {
            if (nreal >= 4) return false;
            real_roots[nreal++] = roots[i].re;
        } else {
            if (ncomplex >= 4) return false;
            complex_roots[ncomplex++] = roots[i];
        }
    }

    if (nreal == 4) {
        for (int i = 0; i < 4; ++i) {
            for (int j = i + 1; j < 4; ++j) {
                if (real_roots[j] > real_roots[i]) {
                    const float t = real_roots[i];
                    real_roots[i] = real_roots[j];
                    real_roots[j] = t;
                }
            }
        }

        out = EllipticRadialMap{};
        out.radial_case = ELLIPTIC_REGION_I_II_REAL4;
        out.r1 = real_roots[0];
        out.r2 = real_roots[1];
        out.r3 = real_roots[2];
        out.r4 = real_roots[3];

        const float den_omega = (out.r1 - out.r3) * (out.r2 - out.r4);
        if (!(den_omega > 0.0f)) return false;
        out.omega = c.E * 0.5f * sqrt(den_omega);

        const float k_den = (out.r2 - out.r4) * (out.r1 - out.r3);
        if (!(k_den > 0.0f)) return false;
        out.m = ((out.r2 - out.r3) * (out.r1 - out.r4)) / k_den;
        if (!(out.m >= 0.0f && out.m < 1.0f)) return false;
        out.Kc = ellint_K_complete(out.m);
        if (!isfinite(out.Kc) || !(out.Kc > 0.0f)) return false;

        const float den_obs = (r0 - out.r2);
        const float den_root = (out.r1 - out.r4);
        if (abs(den_obs) < 1e-8f || abs(den_root) < 1e-8f) return false;
        const float u0_raw = ((r0 - out.r1) / den_obs) * ((out.r2 - out.r4) / den_root);
        if (!isfinite(u0_raw)) return false;
        if (u0_raw < -1e-4f || u0_raw > 1.0f + 1e-4f) return false;
        const float u0 = clamp(u0_raw, 0.0f, 1.0f);

        out.X0 = ellint_F_incomplete(asin(sqrt(u0)), out.m);
        if (!isfinite(out.X0)) return false;

        const bool case1 = (r0 >= out.r3 && r0 <= out.r2);
        const int alpha = case1 ? -1 : +1;
        const int nu_r = (dr0 >= 0.0f) ? +1 : -1;
        out.phase_sign = alpha * nu_r;
        out.tau_sign = +1;
        align_initial_radial_sign(out, dr0, /*flip_phase=*/true, /*flip_tau=*/false);
        return true;
    }

    if (nreal == 2 && ncomplex == 2) {
        if (real_roots[0] > real_roots[1]) {
            const float t = real_roots[0];
            real_roots[0] = real_roots[1];
            real_roots[1] = t;
        }
        const float r_lo = real_roots[0];
        const float r_hi = real_roots[1];

        const float b1 = 0.5f * (complex_roots[0].re + complex_roots[1].re);
        const float a1 = 0.5f * (abs(complex_roots[0].im) + abs(complex_roots[1].im));
        if (!(a1 > 0.0f) || !isfinite(a1) || !isfinite(b1)) return false;

        const float A = sqrt(a1*a1 + (b1 - r_hi)*(b1 - r_hi));
        const float B = sqrt(a1*a1 + (b1 - r_lo)*(b1 - r_lo));
        if (!(A > 0.0f && B > 0.0f && B > A)) return false;

        const float r21 = r_hi - r_lo;
        const float k3 = (((A + B) * (A + B)) - r21 * r21) / (4.0f * A * B);
        if (!(k3 > 0.0f && k3 < 1.0f)) return false;
        const float K3 = ellint_K_complete(k3);
        if (!isfinite(K3) || !(K3 > 0.0f)) return false;

        const float x3_den = A*(r0 - r_lo) + B*(r0 - r_hi);
        if (abs(x3_den) < 1e-8f) return false;
        const float x3 = (A*(r0 - r_lo) - B*(r0 - r_hi)) / x3_den;
        if (!isfinite(x3)) return false;
        const float phi0 = acos(clamp(x3, -1.0f, 1.0f));
        const float F0 = ellint_F_incomplete(phi0, k3);
        if (!isfinite(F0)) return false;

        out = EllipticRadialMap{};
        out.radial_case = ELLIPTIC_REGION_III_REAL2_COMPLEX2;
        out.r1 = r_hi;
        out.r2 = r_lo;
        out.r_lo = r_lo;
        out.r_hi = r_hi;
        out.A = A;
        out.B = B;
        out.m = k3;
        out.Kc = K3;
        out.omega = c.E * sqrt(A * B);
        out.X0 = F0;
        out.phase_sign = (dr0 >= 0.0f) ? +1 : -1;
        out.tau_sign = +1;

        align_initial_radial_sign(out, dr0, /*flip_phase=*/true, /*flip_tau=*/false);
        return true;
    }

    if (nreal == 0 && ncomplex == 4) {
        Cx pos_im[2];
        Cx neg_im[2];
        int npos = 0;
        int nneg = 0;

        for (int i = 0; i < 4; ++i) {
            if (complex_roots[i].im >= 0.0f) {
                if (npos >= 2) return false;
                pos_im[npos++] = complex_roots[i];
            } else {
                if (nneg >= 2) return false;
                neg_im[nneg++] = complex_roots[i];
            }
        }
        if (npos != 2 || nneg != 2) return false;

        const int j0 = (conj_dist_cx(pos_im[0], neg_im[0]) <= conj_dist_cx(pos_im[0], neg_im[1])) ? 0 : 1;

        float bA = 0.0f, aA = 0.0f;
        float bB = 0.0f, aB = 0.0f;
        pair_params_cx(pos_im[0], neg_im[j0], bA, aA);
        pair_params_cx(pos_im[1], neg_im[1 - j0], bB, aB);
        if (!(aA > 0.0f && aB > 0.0f)) return false;

        float b1 = bA, a1 = aA;
        float b2 = bB, a2 = aB;
        if (bB > bA) {
            b1 = bB; a1 = aB;
            b2 = bA; a2 = aA;
        }
        if (!(b1 > b2)) return false;

        const float C = sqrt((a1 - a2)*(a1 - a2) + (b1 - b2)*(b1 - b2));
        const float D = sqrt((a1 + a2)*(a1 + a2) + (b1 - b2)*(b1 - b2));
        if (!(C > 0.0f && D > 0.0f)) return false;

        const float k4 = (4.0f * C * D) / ((C + D) * (C + D));
        if (!(k4 > 0.0f && k4 < 1.0f)) return false;
        const float K4 = ellint_K_complete(k4);
        if (!isfinite(K4) || !(K4 > 0.0f)) return false;

        const float g_num = 4.0f * a2 * a2 - (C - D) * (C - D);
        const float g_den = (C + D) * (C + D) - 4.0f * a2 * a2;
        if (!(g_num > 0.0f && g_den > 0.0f)) return false;
        const float g0 = sqrt(g_num / g_den);
        if (!(g0 > 0.0f) || !isfinite(g0)) return false;

        const float x4 = (r0 - b2) / max(a2, 1e-8f);
        const float phi0 = atan(x4) + atan(g0);
        const float F0 = ellint_F_incomplete(phi0, k4);
        if (!isfinite(F0)) return false;

        out = EllipticRadialMap{};
        out.radial_case = ELLIPTIC_REGION_IV_COMPLEX4;
        out.m = k4;
        out.Kc = K4;
        out.omega = c.E * 0.5f * (C + D);
        out.X0 = F0;
        out.phase_sign = +1;
        out.tau_sign = (dr0 >= 0.0f) ? +1 : -1;
        out.a2 = a2;
        out.b1 = b1;
        out.g0 = g0;

        align_initial_radial_sign(out, dr0, /*flip_phase=*/false, /*flip_tau=*/true);
        return true;
    }

    return false;
}

static float separable_radial_potential(thread const SeparableConsts& c, float r) {
    const float Kpot = c.Qc + (c.Lz - c.a*c.E) * (c.Lz - c.a*c.E);
    const float A0 = c.E * (r*r + c.a*c.a) - c.a * c.Lz;
    const float Delta = r*r - 2.0f*c.M*r + c.a*c.a;
    return A0*A0 - Delta*Kpot;
}

static bool first_equator_crossing_mino_time(thread const SeparableConsts& c,
                                             float theta0, float dtheta0,
                                             thread float& tau_first,
                                             thread float& tau_period) {
    const float A = c.a*c.a*c.E*c.E;
    if (!(A > 1e-8f)) return false;

    const float B = A - c.Lz*c.Lz - c.Qc;
    const float disc = B*B + 4.0f*A*c.Qc;
    if (!(disc >= 0.0f)) return false;
    const float sq = sqrt(disc);
    const float u_plus  = (B + sq) / (2.0f*A);
    const float u_minus = (B - sq) / (2.0f*A);
    if (!(u_plus > 0.0f && u_minus < 0.0f)) return false;

    // Dexter & Agol 2009 (M_- < 0 branch, Eq. 42):
    //   mu(tau) = mu_+ * cn(u, k),  k^2 = u_+ / (u_+ - u_-)
    const float m = u_plus / (u_plus - u_minus);
    if (!(m >= 0.0f && m < 1.0f)) return false;
    const float Kc = ellint_K_complete(m);
    if (!isfinite(Kc) || !(Kc > 0.0f)) return false;

    const float omega = sqrt(A * (u_plus - u_minus));
    if (!(omega > 0.0f) || !isfinite(omega)) return false;

    const float mu_plus = sqrt(u_plus);
    const float mu0 = cos(theta0);
    const float c0 = clamp(abs(mu0) / max(mu_plus, 1e-8f), 0.0f, 1.0f);
    const float phi0 = acos(c0);
    const float u_base = ellint_F_incomplete(phi0, m);
    if (!isfinite(u_base)) return false;

    tau_period = 4.0f * Kc / omega;
    if (!(tau_period > 0.0f) || !isfinite(tau_period)) return false;

    const bool toward_equator = (cos(theta0) * dtheta0) > 0.0f;
    const float u0_phase = toward_equator ? u_base : -u_base;
    tau_first = (Kc - u0_phase) / omega;
    if (tau_first < 0.0f) tau_first += tau_period;
    return isfinite(tau_first);
}

// Mino time for a plunging photon to reach r_cut, +inf if it turns back
// outside it. Without a turning point beyond the cut the map continues past the
// horizon to an inner bounce or a pole and back out. Mirrors the CPU.
static float elliptic_mino_time_to_cut(thread const EllipticRadialMap& mp, float r0,
                                       float dr0, float r_cut) {
    const bool outer_turn = mp.radial_case != ELLIPTIC_REGION_IV_COMPLEX4
                         && mp.r1 >= r_cut;
    if (dr0 >= 0.0f || outer_turn || r0 <= r_cut) return INFINITY;

    float Xc = NAN;
    if (mp.radial_case == ELLIPTIC_REGION_I_II_REAL4) {
        const float u = ((r_cut - mp.r1) / (r_cut - mp.r2)) * ((mp.r2 - mp.r4) / (mp.r1 - mp.r4));
        if (u >= 0.0f && u <= 1.0f) Xc = ellint_F_incomplete(asin(sqrt(u)), mp.m);
    } else if (mp.radial_case == ELLIPTIC_REGION_III_REAL2_COMPLEX2) {
        const float x3 = (mp.A * (r_cut - mp.r_lo) - mp.B * (r_cut - mp.r_hi))
                       / (mp.A * (r_cut - mp.r_lo) + mp.B * (r_cut - mp.r_hi));
        Xc = ellint_F_incomplete(acos(clamp(x3, -1.0f, 1.0f)), mp.m);
    } else {
        // The roots sum to zero (no cubic term), so the other pair's centre is -b1.
        Xc = ellint_F_incomplete(atan((r_cut + mp.b1) / mp.a2) + atan(mp.g0), mp.m);
    }
    const float tau = (mp.X0 - Xc) / mp.omega;
    return (isfinite(tau) && tau > 0.0f) ? tau : NAN;
}

// Returns: 0=inconclusive, 1=horizon, 2=disk
static int elliptic_closed_first_hit(thread const SeparableConsts& c,
                                     float r0, float theta0, float dr0, float dtheta0,
                                     float r_horizon, float r_isco, float r_disk_out, float r_escape,
                                     thread float& r_hit_out) {
    float tau_first = 0.0f, tau_period = 0.0f;
    if (!first_equator_crossing_mino_time(c, theta0, dtheta0, tau_first, tau_period))
        return 0;
    (void)tau_period;

    EllipticRadialMap mp{};
    if (!init_elliptic_radial_map(c, r0, dr0, mp))
        return 0;

    // Keep GPU behaviour aligned with CPU elliptic-closed:
    // evaluate the radial map only at the first equatorial crossing.
    const float X = float(mp.phase_sign) * mp.X0
                  + float(mp.tau_sign) * mp.omega * tau_first;
    const float r_now = elliptic_radial_r_from_phase(mp, X);
    if (!isfinite(r_now)) return 0;
    const float R = separable_radial_potential(c, r_now);
    const float R_scale = max(1.0f, abs(c.E*c.E*r_now*r_now*r_now*r_now));
    if (R < -1e-6f * R_scale) return 0;
    // For Region I/II and III, require the crossing radius to stay in the
    // observer-accessible outer branch. Region IV has no real turning points.
    if (mp.radial_case != ELLIPTIC_REGION_IV_COMPLEX4 && r_now < mp.r1) return 0;
    // A plunging photon reaches the horizon cut before the equator.
    if (!(tau_first < elliptic_mino_time_to_cut(mp, r0, dr0, r_horizon * 1.03f))) return 0;
    if (r_now < r_horizon * 1.03f) return 0;
    if (r_now > r_escape) return 0;
    if (r_now >= r_isco && r_now <= r_disk_out) {
        r_hit_out = r_now;
        return 2;
    }
    return 0;
}

// ── Emissivity / tonemap helpers ──────────────────────────────
static float page_thorne_flux_raw_f(float r, float r_isco, CameraParams cp) {
    if (r <= r_isco) return 0.0f;
    const float x = sqrt(r_isco / r);
    const float zero_torque = (cp.radial_term_zero_torque != 0)
        ? clamp(1.0f - x, 0.0f, 1.0f)
        : 1.0f;
    const float r3_decay = (cp.radial_term_r3_decay != 0)
        ? (1.0f / max(r*r*r, 1.0e-8f))
        : 1.0f;
    float pt = zero_torque * r3_decay;
    if (cp.page_thorne_gaussian_taper != 0) {
        const float dr = max(0.0f, r - r_isco);
        const float sigma = max(1.0e-6f, cp.page_thorne_taper_sigma_scale * r_isco);
        const float taper = 1.0f - exp(-0.5f * (dr / sigma) * (dr / sigma));
        pt *= taper;
    }
    return max(0.0f, pt);
}

static float physical_nt_flux_proxy_raw_f(float r, float r_isco, float a, CameraParams cp) {
    if (r <= r_isco) return 0.0f;
    const float r_safe = max(r, r_isco * 1.0005f);
    const float r2 = r_safe * r_safe;
    const float r3 = r2 * r_safe;
    const float r32 = max(r_safe * sqrt(max(r_safe, 1.0e-8f)), 1.0e-8f);
    const float a2 = a * a;
    const float A = 1.0f - 2.0f / max(r_safe, 1.0e-8f) + a2 / max(r2, 1.0e-8f);
    // The spin as the disk's orbit sees it (|a| for the legacy corotating disk).
    const float ao = orbit_sign_f(a, cp.disk_sense) * a;
    const float B = 1.0f - 3.0f / max(r_safe, 1.0e-8f) + 2.0f * ao / r32;
    const float C = 1.0f - 4.0f * ao / r32 + 3.0f * a2 / max(r2, 1.0e-8f);
    const float zero_torque = (cp.radial_term_zero_torque != 0)
        ? clamp(1.0f - sqrt(clamp(r_isco / max(r_safe, 1.0e-8f), 0.0f, 1.0f)), 0.0f, 1.0f)
        : 1.0f;
    const float relativistic = (cp.radial_term_relativistic != 0)
        ? sqrt(clamp(C / max(A, 1.0e-6f), 0.02f, 50.0f))
        : 1.0f;
    const float inv_r3 = (cp.radial_term_r3_decay != 0)
        ? (1.0f / max(r3, 1.0e-8f))
        : 1.0f;
    const float inv_B = (cp.radial_term_b_denom != 0)
        ? (1.0f / max(B, 0.02f))
        : 1.0f;
    const float flux = zero_torque * relativistic * inv_r3 * inv_B;
    return max(0.0f, flux);
}

static float disk_flux_raw_f(float r, float r_isco, float a, CameraParams cp) {
    if (cp.disk_radial_profile == 1)
        return physical_nt_flux_proxy_raw_f(r, r_isco, a, cp);
    return page_thorne_flux_raw_f(r, r_isco, cp);
}

static float disk_flux_norm_f(float r, float r_isco, float a, CameraParams cp) {
    const float ref = max(cp.disk_flux_ref, 1.0e-8f);
    return disk_flux_raw_f(r, r_isco, a, cp) / ref;
}

static float inner_emission_floor_value_f(float r,
                                          float r_in,
                                          float r_out,
                                          CameraParams cp) {
    const float floor0 = max(0.0f, cp.inner_emission_floor);
    if (floor0 <= 0.0f) return 0.0f;
    const float span = max(r_out - r_in, 1.0e-8f);
    const float width = max(1.0e-6f, cp.inner_emission_floor_width * span);
    const float t = max(0.0f, (r - r_in) / width);
    return floor0 * exp(-(t * t));
}

// Reinhard tonemap with gamma  (exposure = 1.0 default, matches CPU ColorParams)
static float tonemap_ch(float x, float exposure, float gamma) {
    x = x * exposure;
    x = x / (1.0f + x);
    return pow(clamp(x, 0.0f, 1.0f), 1.0f / gamma);
}

static inline float doppler_intensity_scale(float redshift, int enable_doppler, float exponent) {
    if (enable_doppler == 0) return 1.0f;
    // Physical g: >1 approaching side → use g^4 directly.
    return pow(clamp(redshift, 0.01f, 10.0f), exponent);
}

static inline float robust_disk_redshift(float r_hit,
                                         float pt_cov,
                                         float pphi_cov,
                                         float M, float a, float Q, float L, float observer_ut,
                                         int disk_sense) {
    // Frequency-shift factor used by colour pipeline.
    constexpr float kRadicandFloor = 1e-8f;
    constexpr float kDenomFloor = 1e-8f;
    constexpr float kRedMax = 6.0f;
    const float Omega = -keplerian_omega(r_hit, M, a, Q, L, disk_sense);  // the disk's Ω
    float gll2[4][4];
    gLL_BL(r_hit, M_PI_2_F, M, a, Q, L, gll2);
    const float d2 = -(gll2[0][0] + 2.0f*gll2[0][3]*Omega + gll2[3][3]*Omega*Omega);
    const float ut = rsqrt(max(d2, kRadicandFloor));
    // Covariant momenta form: -u^t (p_t + Omega p_phi) = u^t (E - Omega L).
    const float denom = -(pt_cov * ut + pphi_cov * Omega * ut);
    const float denom_safe = max(denom, kDenomFloor);
    const float g_factor = (-pt_cov) * observer_ut / denom_safe;
    if (!isfinite(g_factor)) return 1.0f;
    return clamp(g_factor, 0.0f, kRedMax);
}

// ── Colour helpers ────────────────────────────────────────────
static float4 blackbody_rgb(float T) {
    T = clamp(T, 800.0f, 4e4f);
    float t = log10(T/800.0f) / log10(4e4f/800.0f);
    float R, G, B;
    if (t < 0.25f) {
        R=1.0f; G=t/0.25f*0.4f; B=0.0f;
    } else if (t < 0.50f) {
        float f=(t-0.25f)/0.25f; R=1.0f; G=0.4f+f*0.4f; B=f*0.3f;
    } else if (t < 0.75f) {
        float f=(t-0.50f)/0.25f; R=1.0f; G=0.8f+f*0.2f; B=0.3f+f*0.5f;
    } else {
        float f=(t-0.75f)/0.25f; R=1.0f-f*0.2f; G=1.0f; B=0.8f+f*0.2f;
    }
    return float4(clamp(R,0.0f,1.0f), clamp(G,0.0f,1.0f), clamp(B,0.0f,1.0f), 1.0f);
}

// Mirrors BackgroundImage::sample (renderer/background.hpp): a direction past a
// pole is brought back onto the sphere (theta reflected, phi + pi), and with
// mirror the image covers half the sky and is repeated mirrored, its turning
// points clamped to the edge texel instead of blending with the other edge.
static float4 sample_background(texture2d<float, access::sample> bg_tex,
                                sampler bg_samp,
                                float theta, float phi, int mirror) {
    constexpr float PI_F     = 3.14159265358979323846f;
    constexpr float TWO_PI_F = 6.28318530717958647692f;
    theta = fmod(theta, TWO_PI_F);
    if (theta < 0.0f) theta += TWO_PI_F;
    if (theta > PI_F) { theta = TWO_PI_F - theta; phi += PI_F; }
    float pw = fmod(phi, TWO_PI_F);
    if (pw < 0.0f) pw += TWO_PI_F;
    float u = pw / TWO_PI_F;
    if (mirror != 0) {
        u = (u < 0.5f) ? 2.0f * u : 2.0f - 2.0f * u;
        const float half_texel = 0.5f / float(bg_tex.get_width());
        u = clamp(u, half_texel, 1.0f - half_texel);
    }
    const float v = clamp(theta / PI_F, 0.0f, 1.0f);
    return bg_tex.sample(bg_samp, float2(u, v));
}

struct RayTraceResultBL {
    int outcome;   // 0 = escape, 1 = disk, 2 = horizon
    float r_hit;
    float redshift;
    float theta_esc;
    float phi_esc;
    float phi_hit;
    int ring_order; // equatorial crossings before the disk hit
};

// Completed crossings of the equatorial plane; mirrors EquatorCrossings
// (geodesic.hpp): a crossing counts once, when the side changes.
struct EquatorCrossingsF { int count; int side; };
static inline void eq_cross_advance(thread EquatorCrossingsF& c, float q) {
    const int sd = (q > 0.0f) ? 1 : ((q < 0.0f) ? -1 : 0);
    if (sd == 0) return;
    if (c.side != 0 && sd != c.side) ++c.count;
    c.side = sd;
}
static inline EquatorCrossingsF eq_cross_start(float q) {
    EquatorCrossingsF c{0, 0};
    eq_cross_advance(c, q);
    return c;
}

// The equatorial plane for a ray that went through the axis (L_z = 0), whose
// theta is outside [0, pi]; mirrors nearest_equator and equator_side
// (renderer/ray_events.hpp).
struct EquatorPlaneF { float theta; float phi_shift; };
static inline EquatorPlaneF nearest_equator_f(float theta0, float theta1) {
    const float k = floor(0.5f * (theta0 + theta1) / M_PI_F);
    if (k == 0.0f) return {M_PI_2_F, 0.0f};
    return {(k + 0.5f) * M_PI_F, fmod(k, 2.0f) == 0.0f ? 0.0f : M_PI_F};
}
static inline float equator_side_f(float theta) {
    if (theta < 0.0f || theta > M_PI_F) {
        theta = fmod(abs(theta), 2.0f * M_PI_F);
        if (theta > M_PI_F) theta = 2.0f * M_PI_F - theta;
    }
    return theta - M_PI_2_F;
}

static float wrap_delta_phi(float dphi) {
    constexpr float PI_F = 3.14159265358979323846f;
    constexpr float TWO_PI_F = 6.28318530717958647692f;
    dphi = fmod(dphi + PI_F, TWO_PI_F);
    if (dphi < 0.0f) dphi += TWO_PI_F;
    return dphi - PI_F;
}

static float median3v(float a, float b, float c) {
    return a + b + c - min(a, min(b, c)) - max(a, max(b, c));
}

static float median5v(float a, float b, float c, float d, float e) {
    float v[5] = {a, b, c, d, e};
    for (int i = 1; i < 5; ++i) {
        const float key = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > key) {
            v[j + 1] = v[j];
            --j;
        }
        v[j + 1] = key;
    }
    return v[2];
}

static uint32_t pack_abgr(float r, float g, float b) {
    const uint32_t rr = uint32_t(clamp(r, 0.0f, 1.0f) * 255.0f);
    const uint32_t gg = uint32_t(clamp(g, 0.0f, 1.0f) * 255.0f);
    const uint32_t bb = uint32_t(clamp(b, 0.0f, 1.0f) * 255.0f);
    return (0xFFu << 24) | (bb << 16) | (gg << 8) | rr;
}

static inline float smoothstep_range_f(float edge0, float edge1, float x) {
    if (edge1 <= edge0) return (x >= edge1) ? 1.0f : 0.0f;
    const float t = clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static inline float fract01_f(float x) {
    return x - floor(x);
}

// Mirrors pcg_hash / lattice_hash in renderer/palettes.hpp bit for bit: integer
// arithmetic only, top 24 bits -> [0,1).
static inline uint pcg_hash(uint v) {
    const uint s = v * 747796405u + 2891336453u;
    const uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
static inline float lattice_hash_f(float x, float y, float seed) {
    const uint ix = uint(int(x));
    const uint iy = uint(int(y));
    const uint is = uint(int(seed));
    const uint h = pcg_hash(ix + pcg_hash(iy + pcg_hash(is)));
    return float(h >> 8) * (1.0f / 16777216.0f);
}

static float wrap_lattice_f(float v, int period) {
    if (period <= 0) return v;
    float m = fmod(v, float(period));
    return m < 0.0f ? m + float(period) : m;
}
static float tiled_hash_f(float x, float y, float seed, int px, int py) {
    return lattice_hash_f(wrap_lattice_f(x,px), wrap_lattice_f(y,py), seed);
}
static float value_noise2d_tiled_f(float x, float y, float seed, int px, int py) {
    const float ix=floor(x), iy=floor(y), fx=x-ix, fy=y-iy;
    const float ux=fx*fx*(3.0f-2.0f*fx), uy=fy*fy*(3.0f-2.0f*fy);
    const float n00=tiled_hash_f(ix,iy,seed,px,py);
    const float n10=tiled_hash_f(ix+1.0f,iy,seed,px,py);
    const float n01=tiled_hash_f(ix,iy+1.0f,seed,px,py);
    const float n11=tiled_hash_f(ix+1.0f,iy+1.0f,seed,px,py);
    return mix(mix(n00,n10,ux), mix(n01,n11,ux), uy);
}
// Each octave doubles the frequency and the lattice period.
static float fbm2d_tiled_f(float x, float y, float seed, int octaves,
                          int per_x, int per_y) {
    float sum = 0.0f, amp = 0.5f, freq = 1.0f, norm = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        const int px = (per_x > 0) ? int(round(per_x * freq)) : 0;
        const int py = (per_y > 0) ? int(round(per_y * freq)) : 0;
        sum += amp * value_noise2d_tiled_f(x * freq, y * freq, seed + 17.0f * i, px, py);
        norm += amp;
        freq *= 2.0f;
        amp *= 0.5f;
    }
    return (norm > 0.0f) ? (sum / norm) : 0.0f;
}

static float interstellar_disk_soft_mask_f(float r, float phi,
                                           float r_in, float r_out,
                                           CameraParams cp) {
    constexpr float TWO_PI_F = 6.28318530717958647692f;
    const float phi_norm = fract01_f(phi / TWO_PI_F);
    const float t = cp.interstellar_time;

    const float edgeInNoise = 2.0f * fbm2d_tiled_f(phi_norm * 3.0f, t * 0.10f, 11.0f, 4, 3, 0) - 1.0f;
    const float edgeOutNoise = 2.0f * fbm2d_tiled_f(phi_norm * 2.0f, t * 0.07f, 29.0f, 4, 2, 0) - 1.0f;

    const float rin_local = r_in * (1.0f + 0.03f * edgeInNoise);
    const float rout_local = r_out * (1.0f + 0.06f * edgeOutNoise);
    const float rout_safe = max(rout_local, rin_local + 1e-4f);

    const float softness_in = max(1e-6f, cp.interstellar_softness_in_scale * r_in);
    const float softness_out = max(1e-6f, cp.interstellar_softness_out_scale * r_out);

    const float inner_mask = smoothstep_range_f(rin_local, rin_local + softness_in, r);
    const float outer_mask = 1.0f - smoothstep_range_f(rout_safe - softness_out, rout_safe, r);
    return clamp(inner_mask * outer_mask, 0.0f, 1.0f);
}

// ── Stratified palette: mirrors renderer/palettes.hpp ────────
// The cells come from stratified_cell_table, computed on the CPU in double:
// per cell h1, h2 and whether it is coloured. Their sin hash cannot be
// evaluated in float (its argument reaches ~4e4 rad).

// Mirrors hsv_to_rgb, rounded to 0..255 as there.
static inline float3 hsv_to_rgb8(float h, float s, float v) {
    h = h - floor(h);
    const float hh = h * 6.0f;
    const int hi = int(hh);
    const float f = hh - float(hi);
    const float p = v * (1.0f - s), q = v * (1.0f - s * f), t = v * (1.0f - s * (1.0f - f));
    float3 c;
    switch (hi % 6) {
        case 0: c = float3(v, t, p); break;
        case 1: c = float3(q, v, p); break;
        case 2: c = float3(p, v, t); break;
        case 3: c = float3(p, q, v); break;
        case 4: c = float3(t, p, v); break;
        default: c = float3(v, p, q); break;
    }
    return floor(c * 255.0f + 0.5f);
}

// Gaussian blend of the cells around (r, phi), skipping weights below `cull`.
// Returns the weighted colour sum (0..255 units); w_opaque is the weight of the
// coloured cells, w_all that of every cell including the gaps.
static float3 stratified_blend(float r, float phi, float r_in, float r_out, CameraParams cp,
                               float cull, thread float& w_opaque, thread float& w_all,
    constant float* cells) {
    const int NR = max(cp.disk_rings, 1);
    const int NS = max(cp.disk_sectors, 1);
    const float sigma = cp.disk_sigma > 0.0f ? cp.disk_sigma : 0.5f;
    const float r_norm = clamp((r - r_in) / max(r_out - r_in, 1e-12f), 0.0f, 1.0f);
    const float phi_norm = fract01_f(phi / (2.0f * M_PI_F));
    const float ring_pos = r_norm * float(NR);
    const float sec_pos = phi_norm * float(NS);
    const float inv2sig2 = 1.0f / (2.0f * sigma * sigma);
    const int SEARCH = int(ceil(3.0f * sigma)) + 1;
    float3 acc = float3(0.0f);
    w_opaque = 0.0f; w_all = 0.0f;
    for (int ri = -SEARCH; ri <= NR + SEARCH; ++ri) {
        const float dr = ring_pos - float(ri);
        if (dr * dr * inv2sig2 > 16.0f) continue;
        const int ri_c = clamp(ri, 0, NR - 1);
        for (int si = -SEARCH; si <= NS + SEARCH; ++si) {
            float ds = sec_pos - float(si);
            ds = ds - floor((ds + float(NS) * 0.5f) / float(NS)) * float(NS);
            const float w = exp(-(dr * dr + ds * ds) * inv2sig2);
            if (w < cull) continue;
            const int cell = ri_c * NS + ((si % NS) + NS) % NS;
            w_all += w;
            if (cells[3 * cell + 2] == 0.0f) continue;   // a gap
            const float h1 = cells[3 * cell];
            const float h2 = cells[3 * cell + 1];
            const float hue = fmod(h1 * 0.14f + cp.disk_hue_offset, 1.0f);
            acc += w * hsv_to_rgb8(hue, 0.70f + h2 * 0.30f, 0.50f + h1 * 0.50f);
            w_opaque += w;
        }
    }
    return acc;
}

// Mirrors stratified_disk_tile_transparent: the ray goes on through a gap.
static inline bool stratified_tile_transparent_f(float r, float phi, float r_in, float r_out,
                                                 CameraParams cp,
    constant float* cells) {
    float w_opaque, w_all;
    stratified_blend(r, phi, r_in, r_out, cp, 1e-6f, w_opaque, w_all, cells);
    if (w_all < 1e-9f) return true;
    return w_opaque / w_all < 1e-3f;
}

// Rays the Interstellar rim lets through. Global disk opacity < 1 never reaches
// the GPU: the CPU blends disk and sky behind it, a model a per-ray skip cannot
// reproduce, so the planner (metal_cpu_reason) sends those frames to the CPU.
static inline bool disk_tile_pass_through(float r_hit, float phi_hit,
                                          float r_isco, float r_disk_out,
                                          CameraParams cp,
    constant float* cells) {
    if (cp.disk_edge > 0.0f) {   // an invisible rim, see kt::disk_gap
        const float width = cp.disk_edge*(r_disk_out - r_isco);
        if (smoothstep(0.0f, width, r_hit - r_isco) * smoothstep(0.0f, width, r_disk_out - r_hit) < 1e-3f)
            return true;
    }
    if (cp.disk_palette == 1)
        return stratified_tile_transparent_f(r_hit, phi_hit, r_isco, r_disk_out, cp, cells);
    if (cp.disk_palette == 2 || cp.disk_palette == 3) {   // Interstellar, NASA
        const float mask = interstellar_disk_soft_mask_f(r_hit, phi_hit, r_isco, r_disk_out, cp);
        if (mask < max(0.0f, cp.interstellar_edge_transparency)) return true;
    }
    return false;
}

// What the palettes compute before the tone map (mirrors disk_light_* on
// the CPU); disk_color_shaded is the colour, light_to_display there.
static float3 disk_light_shaded(float r_hit, float phi_hit,
                                  float redshift,
                                  float M, float a, float r_isco, float r_disk_out,
                                  CameraParams cp,
    constant float* cells) {
    const float red = clamp(redshift, 0.0f, 20.0f);
    const float exposure_c = max(cp.exposure, 0.0f);
    const float gamma_c = max(cp.gamma, 1e-6f);
    if (cp.disk_palette == 1) {   // stratified: mirrors disk_colour_stratified
        float w_opaque, w_all;
        const float3 acc = stratified_blend(r_hit, phi_hit, r_isco, r_disk_out, cp, 1e-4f,
                                            w_opaque, w_all, cells);
        if (w_opaque < 1e-6f) return float3(0.0f);
        float I = disk_flux_norm_f(r_hit, r_isco, a, cp);
        I = max(I, inner_emission_floor_value_f(r_hit, r_isco, r_disk_out, cp));
        I *= doppler_intensity_scale(red, cp.enable_doppler, cp.doppler_exp);
        I *= max(0.0f, cp.disk_brightness);
        const float3 c = acc / (w_opaque * 255.0f) * I;
        return float3(c.x, c.y, c.z);
    }
    if (cp.disk_palette == 3) {   // NASA: mirrors disk_colour_interstellar_nasa
        const float r_in = max(r_isco, 1e-6f);
        const float r_out = max(r_disk_out, r_in + 1e-5f);
        const float x = clamp((r_hit - r_in) / max(r_out - r_in, 1e-12f), 0.0f, 1.0f);
        const float mask = interstellar_disk_soft_mask_f(r_hit, phi_hit, r_in, r_out, cp);
        if (mask <= 1e-6f) return float3(0.0f);
        const float omega = cp.interstellar_omega0 * pow(max(r_hit / r_in, 1e-6f), -1.5f);
        const float phit = phi_hit - (cp.disk_sense < 0 ? -omega : omega) * cp.interstellar_time;
        const float profile = pow(max(r_hit / r_in, 1e-6f), -max(0.1f, cp.interstellar_p));
        const float phit_w = fract01_f(phit / (2.0f * M_PI_F));
        const float n1 = 2.0f * fbm2d_tiled_f(r_hit * 0.7f, phit_w * 31.0f, 41.0f, 3, 0, 31) - 1.0f;
        const float turbulence = 0.88f + cp.interstellar_turbulence_strength * 0.18f * n1;
        const float bands = 1.0f + cp.interstellar_band_strength *
            sin(cp.interstellar_band_frequency * log(max(r_hit / r_in, 1e-6f)) +
                cp.interstellar_band_warp * n1);
        const float t1 = smoothstep_range_f(0.04f, 0.25f, x);
        float3 c = mix(float3(1.00f, 0.30f, 0.02f), float3(0.90f, 0.17f, 0.008f), t1);
        const float t2 = smoothstep_range_f(0.22f, 0.80f, x);
        c += (float3(0.55f, 0.09f, 0.003f) - c) * t2;
        const float inner_sigma = max(1e-6f, cp.interstellar_inner_taper_scale * r_in);
        const float inner_dr = max(0.0f, r_hit - r_in);
        const float inner_taper = 1.0f - exp(-0.5f * (inner_dr/inner_sigma) * (inner_dr/inner_sigma));
        float intensity = mask * profile * turbulence * bands * inner_taper;
        intensity *= doppler_intensity_scale(red, cp.enable_doppler, cp.doppler_exp);
        intensity *= max(0.0f, cp.nasa_gain);
        intensity *= cp.interstellar_hdr_intensity;
        intensity *= max(0.0f, cp.disk_brightness);
        intensity = max(intensity, 0.0f);
        return float3(c.x * intensity, c.y * intensity, c.z * intensity);
    }
    if (cp.disk_palette == 2) {
        const float r_in = max(r_isco, 1e-6f);
        const float r_out = max(r_disk_out, r_in + 1e-5f);
        const float x = clamp((r_hit - r_in) / max(r_out - r_in, 1e-6f), 0.0f, 1.0f);
        const float t = cp.interstellar_time;
        const float omega = cp.interstellar_omega0 * pow(max(r_hit / r_in, 1e-6f), -1.5f);
        const float phit = phi_hit - (cp.disk_sense < 0 ? -omega : omega) * t;
        const float mask = interstellar_disk_soft_mask_f(r_hit, phi_hit, r_in, r_out, cp);
        if (mask <= 1e-6f) return float3(0.0f);

        const float p = max(0.1f, cp.interstellar_p);
        const float inner_falloff = max(1e-6f, cp.interstellar_inner_falloff_scale * r_in);
        // Mirrors the CPU path: physical Novikov-Thorne flux by default.
        const float radial = (cp.interstellar_physical_profile != 0)
            ? disk_flux_norm_f(r_hit, r_isco, a, cp)
            : pow(max(r_hit / r_in, 1e-6f), -p);
        // Off by default: mirrors the CPU path. See ColorParams in main.cpp.
        const float inner_glow = (cp.interstellar_inner_glow != 0)
            ? exp(-(r_hit - r_in) / inner_falloff)
            : 1.0f;
        const float profile = radial * inner_glow;

        const float phit_w = fract01_f(phit / (2.0f * M_PI_F));
        const float n1 = 2.0f * fbm2d_tiled_f(r_hit * 1.2f, phit_w * 50.0f, 41.0f, 5, 0, 50) - 1.0f;
        const float n2 = 2.0f * fbm2d_tiled_f(r_hit * 5.0f, phit_w * 157.0f + 2.0f * n1, 73.0f, 4, 0, 157) - 1.0f;
        const float turbulence = 0.75f + cp.interstellar_turbulence_strength * (0.35f * n1 + 0.12f * n2);

        const float bands = 1.0f + cp.interstellar_band_strength *
            sin(cp.interstellar_band_frequency * log(max(r_hit / r_in, 1e-6f)) +
                cp.interstellar_band_warp * n1);

        const float inner_r = 1.0f, inner_g = 0.82f, inner_b = 0.45f;
        const float mid_r = 1.0f, mid_g = 0.32f, mid_b = 0.06f;
        const float out_r = clamp(cp.interstellar_outer_r, 0.0f, 1.0f);
        const float out_g = clamp(cp.interstellar_outer_g, 0.0f, 1.0f);
        const float out_b = clamp(cp.interstellar_outer_b, 0.0f, 1.0f);

        // Mirrors interstellar_ramp_position (renderer/palettes.hpp).
        float xc = x;
        if (cp.interstellar_ramp_exponent > 0.0f) {
            const float q = cp.interstellar_ramp_exponent;
            const float span = 1.0f - pow(max(r_out / r_in, 1.0f + 1e-6f), -q);
            xc = clamp((1.0f - pow(max(r_hit / r_in, 1.0f), -q)) / span, 0.0f, 1.0f);
        }
        const float t1 = smoothstep_range_f(0.08f, 0.38f, xc);
        float cr = inner_r + (mid_r - inner_r) * t1;
        float cg = inner_g + (mid_g - inner_g) * t1;
        float cb = inner_b + (mid_b - inner_b) * t1;
        const float t2 = smoothstep_range_f(0.35f, 1.0f, xc);
        cr += (out_r - cr) * t2;
        cg += (out_g - cg) * t2;
        cb += (out_b - cb) * t2;


        const float inner_sigma = max(1e-6f, cp.interstellar_inner_taper_scale * r_in);
        const float inner_dr = max(0.0f, r_hit - r_in);
        const float inner_taper = 1.0f - exp(-0.5f * (inner_dr/inner_sigma) * (inner_dr/inner_sigma));
        float intensity = mask * profile * turbulence * bands * inner_taper;
        // Physical g: >1 approaching side → use g^4 directly.
        const float doppler_scale = (cp.enable_doppler != 0)
            ? pow(clamp(red, 0.01f, 10.0f), cp.doppler_exp)
            : 1.0f;
        intensity *= doppler_scale;
        intensity *= max(0.0f, cp.interstellar_hdr_intensity);
        intensity *= max(0.0f, cp.disk_brightness);
        intensity = max(intensity, 0.0f);

        const float exposure = max(cp.exposure, 0.0f);
        const float gamma = max(cp.gamma, 1e-6f);
        return float3(cr * intensity, cg * intensity, cb * intensity);
    }

    const float red_temperature = cp.temp_redshift_clamp != 0
        ? clamp(red, cp.temp_redshift_floor, 5.0f) : max(0.0f, red);
    const float T = 6500.0f * cp.temp_scale * pow(6.0f*M/r_hit, cp.temp_exponent) * red_temperature;
    float I = disk_flux_norm_f(r_hit, r_isco, a, cp);
    I = max(I, inner_emission_floor_value_f(r_hit, r_isco, r_disk_out, cp));
    I *= doppler_intensity_scale(red, cp.enable_doppler, cp.doppler_exp);
    I *= max(0.0f, cp.disk_brightness);
    const float4 bb = blackbody_rgb(T);
    const float exposure = max(cp.exposure, 0.0f);
    const float gamma = max(cp.gamma, 1e-6f);
    return float3(bb.r * I, bb.g * I, bb.b * I);
}

static uint32_t disk_color_shaded(float r_hit, float phi_hit,
                                  float redshift,
                                  float M, float a, float r_isco, float r_disk_out,
                                  CameraParams cp,
    constant float* cells) {
    const float3 L = disk_light_shaded(r_hit, phi_hit, redshift, M, a, r_isco, r_disk_out, cp, cells);
    const float exposure = max(cp.exposure, 0.0f);
    const float gamma = max(cp.gamma, 1e-6f);
    return pack_abgr(tonemap_ch(L.x, exposure, gamma), tonemap_ch(L.y, exposure, gamma),
                     tonemap_ch(L.z, exposure, gamma));
}

// 0..255 values packed with the CPU's rounding, not pack_abgr's truncation.
static inline uint32_t pack8(float3 v) {
    const uint3 u = uint3(clamp(v + 0.5f, 0.0f, 255.0f));
    return (0xFFu << 24) | (u.z << 16) | (u.y << 8) | u.x;
}

// The disk colour with the ring-order diagnostics of colorize.hpp: the flat
// per-order view, or the per-order tint at the same Rec. 709 luminance.
static uint32_t disk_color_abgr(float r_hit, float phi_hit,
                                float redshift,
                                float M, float a, float r_isco, float r_disk_out,
                                CameraParams cp, int ring_order,
    constant float* cells, thread float3& light) {
    light = float3(0.0f);
    if (cp.ring_order_view != 0) {
        const int n = min(max(ring_order, 0), 3);
        const float3 order_colors[4] = {float3(235, 140, 40), float3(40, 200, 235),
                                        float3(230, 60, 200), float3(255, 255, 255)};
        return pack8(order_colors[n] - 0.5f);
    }
    // The light before the tone map (for --radiance), and the colour from it.
    light = disk_light_shaded(r_hit, phi_hit, redshift*cp.camera_doppler, M, a, r_isco, r_disk_out, cp, cells);
    const float exposure = max(cp.exposure, 0.0f);
    const float gamma = max(cp.gamma, 1e-6f);
    const uint32_t shaded = pack_abgr(tonemap_ch(light.x, exposure, gamma),
                                      tonemap_ch(light.y, exposure, gamma),
                                      tonemap_ch(light.z, exposure, gamma));
    if (cp.ring_tint == 0 || ring_order < 1) return shaded;
    // Mirrors ring_tint_colour (renderer/colorize.hpp), on 0..255 values.
    const float r8 = float(shaded & 0xFFu), g8 = float((shaded >> 8) & 0xFFu),
                b8 = float((shaded >> 16) & 0xFFu);
    const float3 t = (ring_order == 1) ? float3(0.55f, 0.82f, 1.00f) : float3(0.88f, 0.55f, 1.00f);
    const float lum = 0.2126f*r8 + 0.7152f*g8 + 0.0722f*b8;
    const float tl  = 0.2126f*t.x + 0.7152f*t.y + 0.0722f*t.z;
    const float sm = 0.85f;
    return pack8((1.0f - sm)*float3(r8, g8, b8) + sm*t*lum/tl);
}

// kt::camera_boost and sky_doppler_gain of the CPU. The angles become those in which
// the static observer beside the camera looks; returns the frequency the camera
// sees over that observer's.
static float move_camera(CameraParams cp, thread float& alpha, thread float& beta) {
    const float3 v(cp.velocity_r, cp.velocity_theta, cp.velocity_phi);
    const float v2 = dot(v, v);
    if (!(v2 > 0.0f)) return 1.0f;
    const float3 seen(-cos(alpha)*cos(beta), -sin(beta), -sin(alpha)*cos(beta));
    const float gamma = 1.0f/sqrt(1.0f - v2), along = dot(v, seen);
    const float doppler = 1.0f/(gamma*(1.0f - along));
    const float3 n = normalize((seen + (gamma*gamma/(gamma + 1.0f)*along - gamma)*v)*doppler);
    alpha = atan2(-n.z, -n.x);
    beta  = atan2(-n.y, length(n.xz));
    return doppler;
}
static float3 sky_doppler_gain(float doppler) {
    const float3 x(3.6287f, 4.0246f, 4.7602f);
    return (exp(x) - 1.0f)/(exp(x/doppler) - 1.0f);
}

// Escapes: the background, or the flat sky of the ring-order view.
static float4 sky_colour(texture2d<float, access::sample> bg_tex, sampler bg_samp,
                         float theta, float phi, CameraParams cp) {
    // Slightly above 28/255 etc. so the truncating packers give exactly 28, 28, 34.
    if (cp.ring_order_view != 0) return float4(28.5f/255.0f, 28.5f/255.0f, 34.5f/255.0f, 1.0f);
    return sample_background(bg_tex, bg_samp, theta, phi, cp.bg_mirror);
}

// --gpu-geometry with a semi-transparent disk (audit A4): the disk hits to
// record (1, or 2 with --disk-layers 2; 0 = stop at the first hit, an opaque
// disk) and what was found: the second hit, and what lies behind the last hit
// (0 sky, 2 horizon). The CPU's disk_continuation, by integrating on through
// the plane instead of restarting there.
struct DiskLayers {
    int layers;
    int hits;
    int behind;
    int second_hit;
    float second_r, second_redshift, second_phi;
    int second_ring_order;
};

// LAYERED = false is the colour kernels' tracer; true, only the geometry
// kernel's, which goes on through a semi-transparent disk (lay).
template <bool LAYERED>
static RayTraceResultBL trace_standard_bl_layered(float alpha, float beta,
                                                  float M, float a, float Q, float L,
                                                  float r_obs, float theta_obs, float phi_obs,
                                                  float r_horizon, float r_isco, float r_disk_out,
                                                  int intersection_mode,
                                                  int integrator_mode,
                                                  int max_steps,
                                                  float step_init,
                                                  float integrator_tol,
                                                  CameraParams cp_cfg,
                                                  constant float* cells,
                                                  thread DiskLayers& lay) {
    RayTraceResultBL res{};
    res.outcome = 2;
    res.r_hit = 0.0f;
    res.redshift = 1.0f;
    res.theta_esc = theta_obs;
    res.phi_esc = phi_obs;
    res.phi_hit = phi_obs;

    float gll[4][4];
    gLL_BL(r_obs, theta_obs, M, a, Q, L, gll);

    float gu[4][4];
    gUU(r_obs, theta_obs, M, a, Q, L, gu);

    const float ca = cos(alpha), sa = sin(alpha);
    const float cb = cos(beta),  sb = sin(beta);

    const float gtt   = gll[0][0];
    const float gtphi = gll[0][3];
    const float grr   = gll[1][1];
    const float gthth = gll[2][2];
    const float gphph = gll[3][3];

    const float sqrt_grr   = sqrt(abs(grr));
    const float sqrt_gthth = sqrt(abs(gthth));
    const float denom_phi  = gphph - (gtphi*gtphi)/gtt;

    float pUt   = 1.0f;
    float pUr   = -ca*cb / max(sqrt_grr, 1e-14f);
    float pUth  = -sb    / max(sqrt_gthth, 1e-14f);
    float pUphi = -sa*cb / sqrt(max(abs(gphph), 1e-14f));

    const bool tetrad_ok =
        (gtt < -1e-14f) &&
        isfinite(denom_phi) && (denom_phi > 1e-14f) &&
        isfinite(sqrt_grr)  && (sqrt_grr  > 1e-14f) &&
        isfinite(sqrt_gthth)&& (sqrt_gthth> 1e-14f);
    if (tetrad_ok) {
        const float ut     = 1.0f / sqrt(-gtt);
        const float ephi_p = 1.0f / sqrt(denom_phi);
        const float ephi_t = -gtphi/gtt * ephi_p;
        const float n_r  = -ca * cb;
        const float n_th = -sb;
        const float n_ph = -sa * cb;
        pUt   = ut + n_ph * ephi_t;
        pUr   = n_r  / sqrt_grr;
        pUth  = n_th / sqrt_gthth;
        pUphi = n_ph * ephi_p;
    }

    float pt   = gtt* pUt + gtphi*pUphi;
    float pr   = grr* pUr;
    float pth  = gthth*pUth;
    float pphi = gtphi*pUt + gphph*pUphi;

    const float A = gu[0][0];
    const float B = 2.0f * gu[0][3] * pphi;
    const float C = gu[1][1]*pr*pr + gu[2][2]*pth*pth + gu[3][3]*pphi*pphi;
    const float disc = B*B - 4.0f*A*C;
    if (disc >= 0.0f && abs(A) > 1e-15f) {
        const float sq  = sqrt(disc);
        const float pt1 = (-B - sq)/(2.0f*A);
        const float pt2 = (-B + sq)/(2.0f*A);
        pt = (pt1 < 0.0f) ? pt1 : pt2;
        if (pt > 0.0f) pt = min(pt1, pt2);
    }

    float r = r_obs, theta = theta_obs, phi = phi_obs;
    float dlam = max(step_init, ADAPT_H_MIN);
    float prev_r = r_obs;
    float prev_theta = theta_obs;
    float prev_phi = phi_obs;
    float prev_pr = pr;
    float prev_pth = pth;
    const float r_escape = r_obs * 1.05f;

    EquatorCrossingsF eqc = eq_cross_start(equator_side_f(theta_obs));
    const int iter_cap = max(max_steps, 1);
    for (int iter = 0; iter < iter_cap; ++iter) {
        // An adaptive RK estimate can miss the narrow centrifugal turning
        // region if all its stages jump across the BL axis. Resolve approach
        // to a pole before the trial, keeping the actual step for Hermite.
        if (abs(pphi) > 1e-8f*max(abs(pt),1e-8f)) {
            const float theta_rate = Delta_th(theta,a,L)*pth/Sigma(r,theta,a);
            const float polar_step = 0.25f*abs(sin(theta))/max(abs(theta_rate),1e-20f);
            dlam = min(dlam,max(ADAPT_H_MIN,polar_step));
        }
        const float step_used = dlam;
        if (!adaptive_step_bl(r, theta, phi, pr, pth, dlam, pt, pphi, M, a, Q, L,
                              integrator_mode, integrator_tol)) {
            continue;
        }

        if (!(isfinite(r) && isfinite(theta) && isfinite(phi) && isfinite(pr) && isfinite(pth))) {
            return res;
        }

        float best_alpha = 2.0f;
        int best_event = 0; // 0 none, 1 disk, 2 horizon, 3 escape

        const EquatorPlaneF plane = nearest_equator_f(prev_theta, theta);
        const float q0 = prev_theta - plane.theta;
        const float q1 = theta - plane.theta;
        const bool maybe_equator = sign_change_f(q0, q1) ||
                                   (intersection_mode != 0 && min(abs(q0), abs(q1)) < 0.35f);
        const bool disk_done = LAYERED && lay.layers > 0 && lay.hits >= lay.layers;
        if (maybe_equator && !disk_done) {
            float dr0=0.0f, dth0=0.0f, dphi0=0.0f, dpr0=0.0f, dpth0=0.0f;
            float dr1=0.0f, dth1=0.0f, dphi1=0.0f, dpr1=0.0f, dpth1=0.0f;
            geodesic_rhs(prev_r, prev_theta, prev_pr, prev_pth, pt, pphi, M, a, Q, L,
                         dr0, dth0, dphi0, dpr0, dpth0);
            geodesic_rhs(r, theta, pr, pth, pt, pphi, M, a, Q, L,
                         dr1, dth1, dphi1, dpr1, dpth1);

            float alpha = 0.0f;
            if (first_event_alpha_mode_f(
                    prev_theta, theta, dth0, dth1, step_used, plane.theta,
                    intersection_mode, alpha)) {
                const float r_hit = interp_scalar_mode_f(
                    prev_r, r, dr0, dr1, step_used, alpha, intersection_mode);
                const float phi_hit = interp_scalar_mode_f(
                    prev_phi, phi, dphi0, dphi1, step_used, alpha, intersection_mode) + plane.phi_shift;
                if (r_hit >= r_isco && r_hit <= r_disk_out) {
                    if (disk_tile_pass_through(r_hit, phi_hit, r_isco, r_disk_out, cp_cfg, cells)) {
                        // Keep tracing: this Interstellar tile is intentionally transparent.
                    } else {
                    const float red = robust_disk_redshift(r_hit, pt, pphi, M, a, Q, L, cp_cfg.observer_ut, cp_cfg.disk_sense);

                    if (LAYERED && lay.hits > 0) {
                        lay.second_r = r_hit;
                        lay.second_redshift = red;
                        lay.second_phi = phi_hit;
                    } else {
                        res.r_hit = r_hit;
                        res.redshift = red;
                        res.phi_hit = phi_hit;
                    }
                    best_alpha = alpha;
                    best_event = 1;
                    }
                }
            }
        }

        const float rh_cut = r_horizon * 1.03f;
        const bool horizon_cross = ((prev_r > rh_cut) && (r <= rh_cut)) || (r <= rh_cut);
        if (horizon_cross) {
            const float denom_h = prev_r - r;
            float alpha_h = (abs(denom_h) > 1e-8f) ? ((prev_r - rh_cut) / denom_h) : 0.0f;
            alpha_h = clamp(alpha_h, 0.0f, 1.0f);
            if (alpha_h < best_alpha) {
                best_alpha = alpha_h;
                best_event = 2;
            }
        }

        const bool escape_cross = ((prev_r < r_escape) && (r >= r_escape)) || (r >= r_escape);
        if (escape_cross) {
            const float denom_e = r - prev_r;
            float alpha_e = (abs(denom_e) > 1e-8f) ? ((r_escape - prev_r) / denom_e) : 1.0f;
            alpha_e = clamp(alpha_e, 0.0f, 1.0f);
            if (alpha_e < best_alpha) {
                best_alpha = alpha_e;
                best_event = 3;
            }
        }

        if (best_event == 1) {
            if (LAYERED && lay.layers > 0) {
                // Record the hit and go on through the disk; a horizon or an
                // escape later in this same step ends the ray behind it.
                if (lay.hits == 0) { res.outcome = 1; res.ring_order = eqc.count; }
                else { lay.second_hit = 1; lay.second_ring_order = eqc.count; }
                ++lay.hits;
                if (escape_cross) {
                    lay.behind = 0;
                    bl_sky_direction(r, theta, phi, pr, pth, pt, pphi, M, a, Q, L,
                                     res.theta_esc, res.phi_esc);
                    return res;
                }
                if (horizon_cross) { lay.behind = 2; return res; }
            } else {
                res.outcome = 1;
                res.ring_order = eqc.count;
                return res;
            }
        }
        if (best_event == 2) {
            if (LAYERED && lay.hits > 0) { lay.behind = 2; return res; }
            res.outcome = 2;
            return res;
        }
        if (best_event == 3) {
            if (LAYERED && lay.hits > 0) lay.behind = 0;
            else res.outcome = 0;
            bl_sky_direction(r, theta, phi, pr, pth, pt, pphi, M, a, Q, L,
                             res.theta_esc, res.phi_esc);
            return res;
        }

        eq_cross_advance(eqc, equator_side_f(theta));
        prev_r = r;
        prev_theta = theta;
        prev_phi = phi;
        prev_pr = pr;
        prev_pth = pth;
    }

    return res;
}

template <bool LAYERED>
static RayTraceResultBL trace_standard_ks_layered(float alpha, float beta,
                                                  float M, float a, float Q, float L,
                                                  float r_obs, float theta_obs, float phi_obs,
                                                  float r_horizon, float r_isco, float r_disk_out,
                                                  int intersection_mode,
                                                  int integrator_mode,
                                                  int max_steps,
                                                  float step_init,
                                                  float integrator_tol,
                                                  CameraParams cp_cfg,
                                                  constant float* cells,
                                                  thread DiskLayers& lay) {
    RayTraceResultBL res{};
    res.outcome = 2;
    res.r_hit = 0.0f;
    res.redshift = 1.0f;
    res.theta_esc = theta_obs;
    res.phi_esc = phi_obs;
    res.phi_hit = phi_obs;

    float gll[4][4];
    gLL_BL(r_obs, theta_obs, M, a, Q, L, gll);

    float gu[4][4];
    gUU(r_obs, theta_obs, M, a, Q, L, gu);

    const float ca = cos(alpha), sa = sin(alpha);
    const float cb = cos(beta),  sb = sin(beta);

    const float gtt   = gll[0][0];
    const float gtphi = gll[0][3];
    const float grr   = gll[1][1];
    const float gthth = gll[2][2];
    const float gphph = gll[3][3];

    const float sqrt_grr   = sqrt(abs(grr));
    const float sqrt_gthth = sqrt(abs(gthth));
    const float denom_phi  = gphph - (gtphi*gtphi)/gtt;

    float pUt   = 1.0f;
    float pUr   = -ca*cb / max(sqrt_grr, 1e-14f);
    float pUth  = -sb    / max(sqrt_gthth, 1e-14f);
    float pUphi = -sa*cb / sqrt(max(abs(gphph), 1e-14f));

    const bool tetrad_ok =
        (gtt < -1e-14f) &&
        isfinite(denom_phi) && (denom_phi > 1e-14f) &&
        isfinite(sqrt_grr)  && (sqrt_grr  > 1e-14f) &&
        isfinite(sqrt_gthth)&& (sqrt_gthth> 1e-14f);
    if (tetrad_ok) {
        const float ut     = 1.0f / sqrt(-gtt);
        const float ephi_p = 1.0f / sqrt(denom_phi);
        const float ephi_t = -gtphi/gtt * ephi_p;
        const float n_r  = -ca * cb;
        const float n_th = -sb;
        const float n_ph = -sa * cb;
        pUt   = ut + n_ph * ephi_t;
        pUr   = n_r  / sqrt_grr;
        pUth  = n_th / sqrt_gthth;
        pUphi = n_ph * ephi_p;
    }

    float pt   = gtt* pUt + gtphi*pUphi;
    float pr   = grr* pUr;
    float pth  = gthth*pUth;
    float pphi = gtphi*pUt + gphph*pUphi;

    const float A = gu[0][0];
    const float B = 2.0f * gu[0][3] * pphi;
    const float C = gu[1][1]*pr*pr + gu[2][2]*pth*pth + gu[3][3]*pphi*pphi;
    const float disc = B*B - 4.0f*A*C;
    if (disc >= 0.0f && abs(A) > 1e-15f) {
        const float sq  = sqrt(disc);
        const float pt1 = (-B - sq)/(2.0f*A);
        const float pt2 = (-B + sq)/(2.0f*A);
        pt = (pt1 < 0.0f) ? pt1 : pt2;
        if (pt > 0.0f) pt = min(pt1, pt2);
    }

    float X, Y, Z;
    const float phi_ks0 = phi_obs + ks_azimuth_twist(r_obs, a, M, Q);
    BL_to_KS_spatial(r_obs, theta_obs, phi_ks0, a, X, Y, Z);
    float pX, pY, pZ;
    const float pr_ks0 = pr + ks_radial_covector_shift(r_obs, a, M, Q, pt, pphi);
    bool ks_ok = BL_covector_to_KS(r_obs, theta_obs, phi_ks0, a, pr_ks0, pth, pphi, pX, pY, pZ);
    float pT = pt;

    if (ks_ok) {
        float gu_ks[4][4];
        gUU_KS(X, Y, Z, M, a, Q, gu_ks);
        const float Aks = gu_ks[0][0];
        const float Bks = 2.0f * (gu_ks[0][1]*pX + gu_ks[0][2]*pY + gu_ks[0][3]*pZ);
        const float Cks = gu_ks[1][1]*pX*pX + gu_ks[2][2]*pY*pY + gu_ks[3][3]*pZ*pZ
                        + 2.0f*gu_ks[1][2]*pX*pY + 2.0f*gu_ks[1][3]*pX*pZ + 2.0f*gu_ks[2][3]*pY*pZ;
        const float dks = Bks*Bks - 4.0f*Aks*Cks;
        if (dks >= 0.0f && abs(Aks) > 1e-12f) {
            const float sq = sqrt(dks);
            const float pT1 = (-Bks - sq) / (2.0f*Aks);
            const float pT2 = (-Bks + sq) / (2.0f*Aks);
            pT = (pT1 < 0.0f) ? pT1 : pT2;
            if (pT > 0.0f) pT = min(pT1, pT2);
            ks_ok = isfinite(pT);
        } else {
            ks_ok = false;
        }
    }
    if (!ks_ok) return res;

    float dlam_ks = max(step_init, ADAPT_H_MIN);
    float prevX = X, prevY = Y, prevZ = Z;
    EquatorCrossingsF eqc = eq_cross_start(Z);   // Z = 0 is the equatorial plane
    float prevPX = pX, prevPY = pY, prevPZ = pZ;
    float prev_r_ks = r_obs;
    const float rh_cut = r_horizon * 1.03f;
    const float r_escape = r_obs * 1.05f;

    const int iter_cap = max(max_steps, 1);
    for (int iter = 0; iter < iter_cap; ++iter) {
        const float step_used_ks = dlam_ks;
        if (!adaptive_step_ks(X, Y, Z, pX, pY, pZ, dlam_ks, pT, M, a, Q,
                              integrator_mode, integrator_tol)) {
            continue;
        }

        if (!(isfinite(X) && isfinite(Y) && isfinite(Z) &&
              isfinite(pX) && isfinite(pY) && isfinite(pZ))) {
            return res;
        }

        const float r_now = r_KS(X, Y, Z, a);
        float best_alpha = 2.0f;
        int best_event = 0; // 0 none, 1 disk, 2 horizon, 3 escape

        {
            const bool disk_done = LAYERED && lay.layers > 0 && lay.hits >= lay.layers;
            const bool maybe_eq_ks = !disk_done && (sign_change_f(prevZ, Z) ||
                                     (intersection_mode != 0 && min(abs(prevZ), abs(Z)) < 0.35f));
            float alpha_evt = 0.0f;
            bool hit_event = false;

            float dX0=0.0f, dY0=0.0f, dZ0=0.0f, dpX0=0.0f, dpY0=0.0f, dpZ0=0.0f;
            float dX1=0.0f, dY1=0.0f, dZ1=0.0f, dpX1=0.0f, dpY1=0.0f, dpZ1=0.0f;
            if (maybe_eq_ks) {
                geodesic_rhs_KS(prevX, prevY, prevZ, pT, prevPX, prevPY, prevPZ,
                                M, a, Q, dX0,dY0,dZ0,dpX0,dpY0,dpZ0);
                geodesic_rhs_KS(X, Y, Z, pT, pX, pY, pZ,
                                M, a, Q, dX1,dY1,dZ1,dpX1,dpY1,dpZ1);
                hit_event = first_event_alpha_mode_f(
                    prevZ, Z, dZ0, dZ1, step_used_ks, 0.0f,
                    intersection_mode, alpha_evt);
            }

            if (hit_event) {
                const float Xh = interp_scalar_mode_f(prevX, X, dX0, dX1, step_used_ks, alpha_evt, intersection_mode);
                const float Yh = interp_scalar_mode_f(prevY, Y, dY0, dY1, step_used_ks, alpha_evt, intersection_mode);
                const float Zh = interp_scalar_mode_f(prevZ, Z, dZ0, dZ1, step_used_ks, alpha_evt, intersection_mode);
                const float pXh = interp_scalar_mode_f(prevPX, pX, dpX0, dpX1, step_used_ks, alpha_evt, intersection_mode);
                const float pYh = interp_scalar_mode_f(prevPY, pY, dpY0, dpY1, step_used_ks, alpha_evt, intersection_mode);
                const float pZh = interp_scalar_mode_f(prevPZ, pZ, dpZ0, dpZ1, step_used_ks, alpha_evt, intersection_mode);
                float r_hit, th_hit, ph_hit;
                KS_to_BL_spatial(Xh, Yh, Zh, a, r_hit, th_hit, ph_hit);
                // ph_hit is the KS azimuth: KS_covector_to_BL wants it as such,
                // everything downstream wants the BL one.
                const float ph_hit_bl = ph_hit - ks_azimuth_twist(r_hit, a, M, Q);
                if (r_hit >= r_isco && r_hit <= r_disk_out) {
                    if (disk_tile_pass_through(r_hit, ph_hit_bl, r_isco, r_disk_out, cp_cfg, cells)) {
                        // Keep tracing: this Interstellar tile is intentionally transparent.
                    } else {
                    float pr_hit, pth_hit, pphi_hit;
                    KS_covector_to_BL(r_hit, th_hit, ph_hit, a, pXh, pYh, pZh,
                                      pr_hit, pth_hit, pphi_hit);
                    const float red = robust_disk_redshift(r_hit, pT, pphi_hit, M, a, Q, L, cp_cfg.observer_ut, cp_cfg.disk_sense);

                    if (LAYERED && lay.hits > 0) {
                        lay.second_r = r_hit;
                        lay.second_redshift = red;
                        lay.second_phi = ph_hit_bl;
                    } else {
                        res.r_hit = r_hit;
                        res.redshift = red;
                        res.phi_hit = ph_hit_bl;
                    }
                    best_alpha = alpha_evt;
                    best_event = 1;
                    }
                }
            }
        }

        const bool horizon_cross = ((prev_r_ks > rh_cut) && (r_now <= rh_cut)) || (r_now <= rh_cut);
        if (horizon_cross) {
            const float denom_h = prev_r_ks - r_now;
            float alpha_h = (abs(denom_h) > 1e-8f) ? ((prev_r_ks - rh_cut) / denom_h) : 0.0f;
            alpha_h = clamp(alpha_h, 0.0f, 1.0f);
            if (alpha_h < best_alpha) {
                best_alpha = alpha_h;
                best_event = 2;
            }
        }

        const bool escape_cross = ((prev_r_ks < r_escape) && (r_now >= r_escape)) || (r_now >= r_escape);
        if (escape_cross) {
            const float denom_e = r_now - prev_r_ks;
            float alpha_e = (abs(denom_e) > 1e-8f) ? ((r_escape - prev_r_ks) / denom_e) : 1.0f;
            alpha_e = clamp(alpha_e, 0.0f, 1.0f);
            if (alpha_e < best_alpha) {
                best_alpha = alpha_e;
                best_event = 3;
            }
        }

        if (best_event == 1) {
            if (LAYERED && lay.layers > 0) {
                // As in the BL tracer: record, go on through the disk.
                if (lay.hits == 0) { res.outcome = 1; res.ring_order = eqc.count; }
                else { lay.second_hit = 1; lay.second_ring_order = eqc.count; }
                ++lay.hits;
                if (escape_cross) {
                    lay.behind = 0;
                    ks_sky_direction(X, Y, Z, pT, pX, pY, pZ, M, a, Q, res.theta_esc, res.phi_esc);
                    return res;
                }
                if (horizon_cross) { lay.behind = 2; return res; }
            } else {
                res.outcome = 1;
                res.ring_order = eqc.count;
                return res;
            }
        }
        if (best_event == 2) {
            if (LAYERED && lay.hits > 0) { lay.behind = 2; return res; }
            res.outcome = 2;
            return res;
        }
        if (best_event == 3) {
            const float X_esc = prevX + best_alpha*(X - prevX);
            const float Y_esc = prevY + best_alpha*(Y - prevY);
            const float Z_esc = prevZ + best_alpha*(Z - prevZ);
            (void)X_esc; (void)Y_esc; (void)Z_esc;
            if (LAYERED && lay.hits > 0) lay.behind = 0;
            else res.outcome = 0;
            ks_sky_direction(X, Y, Z, pT, pX, pY, pZ, M, a, Q, res.theta_esc, res.phi_esc);
            return res;
        }

        eq_cross_advance(eqc, Z);
        prevX = X; prevY = Y; prevZ = Z;
        prevPX = pX; prevPY = pY; prevPZ = pZ;
        prev_r_ks = r_now;
    }

    return res;
}

// The colour kernels' tracers: stop at the first disk hit.
static RayTraceResultBL trace_standard_bl_from_angles(float alpha, float beta,
                                                      float M, float a, float Q, float L,
                                                      float r_obs, float theta_obs, float phi_obs,
                                                      float r_horizon, float r_isco, float r_disk_out,
                                                      int intersection_mode,
                                                      int integrator_mode,
                                                      int max_steps,
                                                      float step_init,
                                                      float integrator_tol,
                                                      CameraParams cp_cfg,
    constant float* cells) {
    DiskLayers none{};
    return trace_standard_bl_layered<false>(alpha, beta, M, a, Q, L, r_obs, theta_obs, phi_obs,
                                            r_horizon, r_isco, r_disk_out, intersection_mode,
                                            integrator_mode, max_steps, step_init, integrator_tol,
                                            cp_cfg, cells, none);
}

static RayTraceResultBL trace_standard_ks_from_angles(float alpha, float beta,
                                                      float M, float a, float Q, float L,
                                                      float r_obs, float theta_obs, float phi_obs,
                                                      float r_horizon, float r_isco, float r_disk_out,
                                                      int intersection_mode,
                                                      int integrator_mode,
                                                      int max_steps,
                                                      float step_init,
                                                      float integrator_tol,
                                                      CameraParams cp_cfg,
    constant float* cells) {
    DiskLayers none{};
    return trace_standard_ks_layered<false>(alpha, beta, M, a, Q, L, r_obs, theta_obs, phi_obs,
                                            r_horizon, r_isco, r_disk_out, intersection_mode,
                                            integrator_mode, max_steps, step_init, integrator_tol,
                                            cp_cfg, cells, none);
}

static RayTraceResultBL trace_standard_chart_from_angles(float alpha, float beta,
                                                         float M, float a, float Q, float L,
                                                         float r_obs, float theta_obs, float phi_obs,
                                                         float r_horizon, float r_isco, float r_disk_out,
                                                         int chart, int intersection_mode,
                                                         int integrator_mode,
                                                         int max_steps,
                                                         float step_init,
                                                         float integrator_tol,
                                                         CameraParams cp_cfg,
    constant float* cells) {
    if (chart == 1 && abs(L) <= 1e-8f) {
        return trace_standard_ks_from_angles(alpha, beta, M, a, Q, L,
                                             r_obs, theta_obs, phi_obs,
                                             r_horizon, r_isco, r_disk_out,
                                             intersection_mode, integrator_mode,
                                             max_steps, step_init, integrator_tol, cp_cfg, cells);
    }
    return trace_standard_bl_from_angles(alpha, beta, M, a, Q, L,
                                         r_obs, theta_obs, phi_obs,
                                         r_horizon, r_isco, r_disk_out,
                                         intersection_mode, integrator_mode,
                                         max_steps, step_init, integrator_tol, cp_cfg, cells);
}

// The bundle's |det J| at a disk hit, from four rays half a pixel away;
// mirrors trace_bundle() in ray_bundle.hpp. With anti-fireflies on it also
// caps the shading redshift at the neighbours' median.
static float bundle_disk_magnif(float alpha, float beta, RayTraceResultBL c,
                                KNdSParams kp, CameraParams cp,
                                thread float& shade_redshift,
    constant float* cells) {
    float magnif = 1.0f;
    const bool anti_fireflies = (cp.anti_fireflies != 0);
    const float M = kp.M, a = kp.a, Q = kp.Q, L = kp.Lambda;
    const float eps = cp.fov_h / float(max(cp.width, 1)) * 0.5f;
    if (eps > 1e-8f) {
        const RayTraceResultBL ap = trace_standard_chart_from_angles(
            alpha + eps, beta, M, a, Q, L,
            cp.r_obs, cp.theta_obs, cp.phi_obs,
            kp.r_horizon, kp.r_isco, kp.r_disk_out,
            cp.chart, cp.intersection_mode, cp.integrator_mode,
            cp.max_steps, cp.step_init, cp.integrator_tol, cp, cells);
        const RayTraceResultBL am = trace_standard_chart_from_angles(
            alpha - eps, beta, M, a, Q, L,
            cp.r_obs, cp.theta_obs, cp.phi_obs,
            kp.r_horizon, kp.r_isco, kp.r_disk_out,
            cp.chart, cp.intersection_mode, cp.integrator_mode,
            cp.max_steps, cp.step_init, cp.integrator_tol, cp, cells);
        const RayTraceResultBL bp = trace_standard_chart_from_angles(
            alpha, beta + eps, M, a, Q, L,
            cp.r_obs, cp.theta_obs, cp.phi_obs,
            kp.r_horizon, kp.r_isco, kp.r_disk_out,
            cp.chart, cp.intersection_mode, cp.integrator_mode,
            cp.max_steps, cp.step_init, cp.integrator_tol, cp, cells);
        const RayTraceResultBL bm = trace_standard_chart_from_angles(
            alpha, beta - eps, M, a, Q, L,
            cp.r_obs, cp.theta_obs, cp.phi_obs,
            kp.r_horizon, kp.r_isco, kp.r_disk_out,
            cp.chart, cp.intersection_mode, cp.integrator_mode,
            cp.max_steps, cp.step_init, cp.integrator_tol, cp, cells);

        if (ap.outcome == 1 && am.outcome == 1 && bp.outcome == 1 && bm.outcome == 1) {
            const float dr_da = (ap.r_hit - am.r_hit) / (2.0f * eps);
            const float dr_db = (bp.r_hit - bm.r_hit) / (2.0f * eps);
            const float dphi_da = wrap_delta_phi(ap.phi_hit - am.phi_hit) / (2.0f * eps);
            const float dphi_db = wrap_delta_phi(bp.phi_hit - bm.phi_hit) / (2.0f * eps);
            // The footprint lives in (dr, r dphi): |det| is a disk area per
            // unit solid angle, as on the CPU.
            const float jac_center = abs(dr_da * dphi_db - dr_db * dphi_da) * c.r_hit;

            if (!anti_fireflies) {
                magnif = max(jac_center, 1e-12f);
            } else {
                const float dr_da_pp = (ap.r_hit - c.r_hit) / eps;
                const float dr_db_pp = (bp.r_hit - c.r_hit) / eps;
                const float dphi_da_pp = wrap_delta_phi(ap.phi_hit - c.phi_hit) / eps;
                const float dphi_db_pp = wrap_delta_phi(bp.phi_hit - c.phi_hit) / eps;
                const float jac_pp = abs(dr_da_pp * dphi_db_pp - dr_db_pp * dphi_da_pp) * c.r_hit;

                const float dr_da_mm = (c.r_hit - am.r_hit) / eps;
                const float dr_db_mm = (c.r_hit - bm.r_hit) / eps;
                const float dphi_da_mm = wrap_delta_phi(c.phi_hit - am.phi_hit) / eps;
                const float dphi_db_mm = wrap_delta_phi(c.phi_hit - bm.phi_hit) / eps;
                const float jac_mm = abs(dr_da_mm * dphi_db_mm - dr_db_mm * dphi_da_mm) * c.r_hit;

                const float jac_robust = median3v(jac_center, jac_pp, jac_mm);
                const float r_med = median5v(c.r_hit, ap.r_hit, am.r_hit, bp.r_hit, bm.r_hit);
                const float red_med = median5v(c.redshift, ap.redshift, am.redshift,
                                               bp.redshift, bm.redshift);
                const float r_dev = max(max(abs(ap.r_hit - c.r_hit), abs(am.r_hit - c.r_hit)),
                                        max(abs(bp.r_hit - c.r_hit), abs(bm.r_hit - c.r_hit)));
                const float red_dev = max(max(abs(ap.redshift - c.redshift), abs(am.redshift - c.redshift)),
                                          max(abs(bp.redshift - c.redshift), abs(bm.redshift - c.redshift)));
                const float phi_dev = max(max(abs(wrap_delta_phi(ap.phi_hit - c.phi_hit)),
                                              abs(wrap_delta_phi(am.phi_hit - c.phi_hit))),
                                          max(abs(wrap_delta_phi(bp.phi_hit - c.phi_hit)),
                                              abs(wrap_delta_phi(bm.phi_hit - c.phi_hit))));
                const float r_tol = max(0.35f, 0.06f * max(c.r_hit, 1.0f));
                const float red_tol = max(0.35f, 0.35f * max(abs(red_med), 1.0f));
                const bool unstable =
                    !isfinite(jac_robust) || !isfinite(r_med) || !isfinite(red_med) ||
                    (jac_robust <= 1e-12f) ||
                    (r_dev > r_tol) ||
                    (red_dev > red_tol) ||
                    (phi_dev > 1.20f);

                magnif = max(jac_robust, 1e-12f);
                if (unstable) {
                    // At branch discontinuities we damp spikes instead of replacing hit data.
                    magnif = max(magnif, 2.0f);
                }
                if (isfinite(red_med)) {
                    const float red_cap = red_med + red_tol;
                    shade_redshift = min(shade_redshift, red_cap);
                }
            }
        }
    }

    return magnif;
}

// --radiance: what each pixel's colour is made of, for the host to average
// before the tone map (LightSample on the CPU): disk light before the tone map,
// sky light in display-linear units. Written only when cp.radiance is set.
struct PixelLight { float3 disk; float3 sky; };
static inline void write_pixel(device uint32_t* output, device float* light_out, int idx,
                               uint32_t colour, PixelLight pl, CameraParams cp) {
    output[idx] = colour;
    if (cp.radiance != 0) {
        device float* o = light_out + 6 * idx;
        o[0] = pl.disk.x; o[1] = pl.disk.y; o[2] = pl.disk.z;
        o[3] = pl.sky.x;  o[4] = pl.sky.y;  o[5] = pl.sky.z;
    }
}

// --gpu-geometry (audit A4): the ray's GeoPixel (render_data.hpp), 80 bytes as
// 20 words, for the host to colour. Single ray: magnif 1, coverage 1, no
// footprints. Behind a hit on a semi-transparent disk, lay says what lies
// there and the second hit; on an opaque disk nothing is traced behind it and
// _pad[1] = 2, the horizon, as the CPU writes it then.
constant uint GEO_WORDS = 20;
static inline void write_geo(device uint* geo_out, int idx, RayTraceResultBL c, DiskLayers lay) {
    device uint* o = geo_out + GEO_WORDS * uint(idx);
    const bool hit = c.outcome == 1;
    const uint order = hit ? uint(clamp(c.ring_order, 0, 255)) : 0u;
    const uint behind = hit ? (lay.layers > 0 ? uint(lay.behind) : 2u) : 0u;
    o[0] = uint(c.outcome) | (behind << 16) | (order << 24);   // outcome, _pad[0], _pad[1], ring_order
    o[1] = as_type<uint>(c.r_hit);
    o[2] = as_type<uint>(c.redshift);
    o[3] = as_type<uint>(1.0f);              // magnif
    o[4] = as_type<uint>(c.phi_hit);
    o[5] = as_type<uint>(c.theta_esc);
    o[6] = as_type<uint>(c.phi_esc);
    for (uint k = 7; k < 11; ++k) o[k] = 0u; // disk footprint
    o[11] = as_type<uint>(1.0f);             // coverage
    for (uint k = 12; k < 16; ++k) o[k] = 0u;  // sky footprint
    const bool second = hit && lay.second_hit != 0;
    o[16] = as_type<uint>(second ? lay.second_r : 0.0f);
    o[17] = as_type<uint>(second ? lay.second_redshift : 0.0f);
    o[18] = as_type<uint>(second ? lay.second_phi : 0.0f);
    o[19] = second ? (1u | (uint(clamp(lay.second_ring_order, 0, 255)) << 8)) : 0u;
}

// The sky's display colour for a direction, and its light for --radiance. A
// photo sky is display-referred: its colour as it is, its light in
// display-linear units. An HDR sky (cp.sky_hdr) is light like the disk's:
// times sky_exposure, through the disk's tone map, and counted with the disk.
static float4 sky_pixel(texture2d<float, access::sample> bg_tex, sampler bg_samp,
                        float theta, float phi, CameraParams cp, thread PixelLight& pl) {
    if (cp.sky_hdr != 0 && cp.ring_order_view == 0) {
        const float3 L = max(cp.sky_exposure, 0.0f) *
                         sample_background(bg_tex, bg_samp, theta, phi, cp.bg_mirror).rgb *
                         (cp.camera_doppler == 1.0f ? float3(1.0f) : sky_doppler_gain(cp.camera_doppler));
        pl.disk = L;
        pl.sky = float3(0.0f);
        const float e = max(cp.exposure, 0.0f), g = max(cp.gamma, 1e-6f);
        return float4(tonemap_ch(L.x, e, g), tonemap_ch(L.y, e, g), tonemap_ch(L.z, e, g), 1.0f);
    }
    const float4 c = clamp(sky_colour(bg_tex, bg_samp, theta, phi, cp), 0.0f, 1.0f);
    const float g = max(cp.gamma, 1e-6f);
    pl.sky = pow(c.rgb, float3(g));
    if (cp.camera_doppler == 1.0f || cp.ring_order_view != 0) return c;
    // From the 8-bit colour, as the CPU does: the gain would magnify the difference.
    pl.sky = pow(floor(c.rgb*255.0f)/255.0f, float3(g)) * sky_doppler_gain(cp.camera_doppler);
    // Rounded as on the CPU, plus a hair for the packers, which truncate.
    return float4((round(255.0f*pow(clamp(pl.sky, 0.0f, 1.0f), float3(1.0f/g))) + 0.1f)/255.0f, 1.0f);
}

// ── Main compute implementation (shared by all entry kernels) ─
static inline void trace_pixel_impl(
    device uint32_t*   output,
    KNdSParams         kp,
    CameraParams       cp,
    RenderParams       rp,
    texture2d<float, access::sample> bg_tex,
    sampler            bg_samp,
    uint2              gid,
    constant float* cells,
    device float* light_out)
{
    PixelLight pl{float3(0.0f), float3(0.0f)};
    const int px_local = (int)gid.x;
    const int py_local = (int)gid.y;
    const int width = (int)rp.width;
    const int height = (int)rp.height;
    if (px_local >= (int)rp.tile_w || py_local >= (int)rp.tile_h) return;
    const int px = px_local + (int)rp.x_offset;
    const int py = py_local + (int)rp.y_offset;
    if (px >= width || py >= height) return;

    const float M = kp.M, a = kp.a, Q = kp.Q, L = kp.Lambda;

    // ── Pixel → (α, β) ───────────────────────────────────────
    const int span = max(width - 1, 1);
    const float pxf = float(px) + cp.pixel_offset_x;
    const float pyf = float(py) + cp.pixel_offset_y;
    float alpha = cp.fov_h*(pxf - 0.5f*(width-1))  / float(span);
    float beta  = cp.fov_h*(0.5f*(height-1) - pyf) / float(span);
    cp.camera_doppler = move_camera(cp, alpha, beta);

    // ── Ray-bundle mode (GPU native, standard solver; BL and KS) ─
    const bool bundle_chart_ok = (cp.chart == 0) || (cp.chart == 1 && abs(L) <= 1e-8f);
    if (cp.use_bundles != 0 && cp.solver_mode == 0 && bundle_chart_ok) {
        uint32_t colour = 0xFF000000u;
        const RayTraceResultBL c = trace_standard_chart_from_angles(
            alpha, beta, M, a, Q, L,
            cp.r_obs, cp.theta_obs, cp.phi_obs,
            kp.r_horizon, kp.r_isco, kp.r_disk_out,
            cp.chart, cp.intersection_mode, cp.integrator_mode,
            cp.max_steps, cp.step_init, cp.integrator_tol, cp, cells);

        if (c.outcome == 0) {
            const float4 bgc = sky_pixel(bg_tex, bg_samp, c.theta_esc, c.phi_esc, cp, pl);
            colour = pack_abgr(bgc.r, bgc.g, bgc.b);
            write_pixel(output, light_out, py * width + px, colour, pl, cp);
            return;
        }

        if (c.outcome == 1) {
            float shade_redshift = c.redshift;
            // Four more rays, wanted only for the anti-fireflies redshift cap.
            if (cp.anti_fireflies != 0)
                (void)bundle_disk_magnif(alpha, beta, c, kp, cp, shade_redshift, cells);
            colour = disk_color_abgr(c.r_hit, c.phi_hit, shade_redshift,
                                     M, a, kp.r_isco, kp.r_disk_out, cp, c.ring_order, cells, pl.disk);
            write_pixel(output, light_out, py * width + px, colour, pl, cp);
            return;
        }

        write_pixel(output, light_out, py * width + px, colour, pl, cp);
        return;
    }

    // ── Initial conditions (approx. flat at large r) ──────────
    const float r0  = cp.r_obs;
    const float th0 = cp.theta_obs;

    float gll[4][4];
    gLL_BL(r0, th0, M, a, Q, L, gll);

    float gu[4][4];
    gUU(r0, th0, M, a, Q, L, gu);

    const float ca = cos(alpha), sa = sin(alpha);
    const float cb = cos(beta),  sb = sin(beta);

    const float gtt   = gll[0][0];
    const float gtphi = gll[0][3];
    const float grr   = gll[1][1];
    const float gthth = gll[2][2];
    const float gphph = gll[3][3];

    const float sqrt_grr   = sqrt(abs(grr));
    const float sqrt_gthth = sqrt(abs(gthth));
    const float denom_phi  = gphph - (gtphi*gtphi)/gtt;

    float pUt   = 1.0f;
    float pUr   = -ca*cb / max(sqrt_grr, 1e-14f);
    float pUth  = -sb    / max(sqrt_gthth, 1e-14f);
    float pUphi = -sa*cb / sqrt(max(abs(gphph), 1e-14f));

    const bool tetrad_ok =
        (gtt < -1e-14f) &&
        isfinite(denom_phi) && (denom_phi > 1e-14f) &&
        isfinite(sqrt_grr)  && (sqrt_grr  > 1e-14f) &&
        isfinite(sqrt_gthth)&& (sqrt_gthth> 1e-14f);
    if (tetrad_ok) {
        const float ut     = 1.0f / sqrt(-gtt);
        const float ephi_p = 1.0f / sqrt(denom_phi);
        const float ephi_t = -gtphi/gtt * ephi_p;
        const float n_r  = -ca * cb;
        const float n_th = -sb;
        const float n_ph = -sa * cb;
        pUt   = ut + n_ph * ephi_t;
        pUr   = n_r  / sqrt_grr;
        pUth  = n_th / sqrt_gthth;
        pUphi = n_ph * ephi_p;
    }

    float pt   = gtt* pUt + gtphi*pUphi;
    float pr   = grr* pUr;
    float pth  = gthth*pUth;
    float pphi = gtphi*pUt + gphph*pUphi;

    // Null condition: solve A pt² + B pt + C = 0
    const float A = gu[0][0];
    const float B = 2.0f*gu[0][3]*pphi;
    const float C = gu[1][1]*pr*pr + gu[2][2]*pth*pth + gu[3][3]*pphi*pphi;
    const float disc = B*B - 4.0f*A*C;
    if (disc >= 0.0f && abs(A) > 1e-15f) {
        const float sq  = sqrt(disc);
        const float pt1 = (-B - sq)/(2.0f*A);
        const float pt2 = (-B + sq)/(2.0f*A);
        pt = (pt1 < 0.0f) ? pt1 : pt2;
        if (pt > 0.0f) pt = min(pt1, pt2);
    }

    // ── Trace ─────────────────────────────────────────────────
    float r = r0, theta = th0, phi = cp.phi_obs;

    uint32_t colour = 0xFF000000u;  // black (ABGR)
    const bool can_separable_kerr = (abs(Q) <= 1e-8f) && (abs(L) <= 1e-8f);
    const bool can_bl_separable = (cp.chart == 0) && can_separable_kerr;

    // ── Elliptic-closed path (Kerr, per-ray fallback) ────────
    if (cp.solver_mode == 2 && !can_separable_kerr && cp.elliptic_fallback_black != 0) {
        write_pixel(output, light_out, py * width + px, colour, pl, cp);
        return;
    }
    if (cp.solver_mode == 2 && can_separable_kerr) {
        SeparableConsts sc{};
        sc.M = M;
        sc.a = a;
        sc.E = -pt;
        sc.Lz = pphi;
        const float st = sin(theta);
        const float ct = cos(theta);
        const float st2 = max(st*st, 1e-14f);
        sc.Qc = pth*pth + ct*ct * (sc.Lz*sc.Lz/st2 - sc.a*sc.a*sc.E*sc.E);

        float dr0=0.0f, dth0=0.0f, dphi0=0.0f, dpr0=0.0f, dpth0=0.0f;
        geodesic_rhs(r, theta, pr, pth, pt, pphi, M, a, Q, L, dr0, dth0, dphi0, dpr0, dpth0);

        float r_hit_ell = 0.0f;
        const int eout = elliptic_closed_first_hit(sc, r, theta, dr0, dth0,
                                                   kp.r_horizon, kp.r_isco, kp.r_disk_out,
                                                   cp.r_obs * 1.05f, r_hit_ell);
        if (eout == 1) {
            // horizon: keep black
            write_pixel(output, light_out, py * width + px, colour, pl, cp);
            return;
        }
        if (eout == 2) {
            // Horizon-precedence safety check against chart-native standard tracer.
            const RayTraceResultBL verify = trace_standard_chart_from_angles(
                alpha, beta, M, a, Q, L,
                cp.r_obs, cp.theta_obs, cp.phi_obs,
                kp.r_horizon, kp.r_isco, kp.r_disk_out,
                cp.chart, cp.intersection_mode, cp.integrator_mode,
                cp.max_steps, cp.step_init, cp.integrator_tol, cp, cells);
            if (verify.outcome == 2) {
                write_pixel(output, light_out, py * width + px, colour, pl, cp);
                return;
            }

            const float red = robust_disk_redshift(r_hit_ell, pt, pphi, M, a, Q, L, cp.observer_ut, cp.disk_sense);
            const float phi_hit_ell = (verify.outcome == 1) ? verify.phi_hit : cp.phi_obs;
            colour = disk_color_abgr(r_hit_ell, phi_hit_ell, red,
                                     M, a, kp.r_isco, kp.r_disk_out, cp, 0, cells, pl.disk);  // first crossing
            write_pixel(output, light_out, py * width + px, colour, pl, cp);
            return;
        }

        // Inconclusive for this ray: optionally force black, otherwise continue on
        // the chart-native standard integrator path.
        if (cp.elliptic_fallback_black != 0) {
            write_pixel(output, light_out, py * width + px, colour, pl, cp);
            return;
        }
    }

    // ── Separable Kerr semi-analytic path (BL only) ──────────
    const bool want_semi_analytic =
        (cp.solver_mode == 1) &&
        can_bl_separable;
    if (want_semi_analytic) {
        SeparableConsts sc{};
        sc.M = M;
        sc.a = a;
        sc.E = -pt;
        sc.Lz = pphi;
        const float st = sin(theta);
        const float ct = cos(theta);
        const float st2 = max(st*st, 1e-14f);
        sc.Qc = pth*pth + ct*ct * (sc.Lz*sc.Lz/st2 - sc.a*sc.a*sc.E*sc.E);

        bool semi_ok = isfinite(sc.E) && isfinite(sc.Lz) && isfinite(sc.Qc) && (sc.E > 0.0f);
        if (semi_ok) {
            // dr/dtau = Delta p_r, dtheta/dtau = p_theta.
            SeparableState s;
            s.r = r; s.theta = theta; s.phi = phi;
            s.ur = kerr_sep_delta(sc, r) * pr;
            s.uth = pth;

            // step_init is an affine step; d tau = d lambda / Sigma.
            float h = max(cp.step_init, ADAPT_H_MIN) / (r*r + a*a*ct*ct);
            const float h_min = 1e-9f * h;
            bool done = false;
            EquatorCrossingsF eqc = eq_cross_start(s.theta - M_PI_2_F);

            const int semi_iter_cap = max(cp.max_steps, 1);
            for (int iter = 0; iter < semi_iter_cap; ++iter) {
                const SeparableState s_prev = s;
                float step_used = h;
                int rejects = 0;
                while (true) {
                    step_used = h;
                    if (rk4_adaptive_separable_kerr(sc, s, h, cp.integrator_tol)) break;
                    if (!isfinite(h) || h < h_min || ++rejects > 64) {
                        semi_ok = false;
                        break;
                    }
                }
                if (!semi_ok) break;

                // Back onto the first integrals where they are positive; past a
                // turning point (potential <= 0) the integrated velocity stands.
                const float Rnow = kerr_sep_R(sc, s.r);
                const float Thnow = kerr_sep_Theta(sc, s.theta);
                if (Rnow > 0.0f)  s.ur  = copysign(sqrt(Rnow),  s.ur);
                if (Thnow > 0.0f) s.uth = copysign(sqrt(Thnow), s.uth);

                // Through a pole (only reachable with Lz = 0): back into [0, pi].
                if (s.theta < 0.0f || s.theta > M_PI_F) {
                    s.theta = (s.theta < 0.0f) ? -s.theta : 2.0f*M_PI_F - s.theta;
                    s.uth = -s.uth;
                    s.phi += M_PI_F;
                }

                if (s.r < kp.r_horizon * 1.03f) {
                    done = true; // black
                    break;
                }

                if (s.r > cp.r_obs * 1.05f) {
                    const float r_escape = cp.r_obs * 1.05f;
                    const float denom = s.r - s_prev.r;
                    float w = (abs(denom) > 1e-8f) ? ((r_escape - s_prev.r) / denom) : 1.0f;
                    w = clamp(w, 0.0f, 1.0f);
                    const SeparableState x = sep_locate_event(sc, s_prev, step_used, w, 1, r_escape);
                    // Direction of travel; Mino velocities share Sigma, which cancels.
                    SeparableRate dx;
                    kerr_sep_rhs(sc, x, dx);
                    const float sx = sin(x.theta), cx = cos(x.theta), cpx = cos(x.phi), spx = sin(x.phi);
                    const float vr = dx.r, vt = x.r * dx.theta, vp = x.r * sx * dx.phi;
                    const float ex = sx*cpx*vr + cx*cpx*vt - spx*vp;
                    const float ey = sx*spx*vr + cx*spx*vt + cpx*vp;
                    const float ez = cx*vr - sx*vt;
                    float4 bgc = sky_pixel(bg_tex, bg_samp, atan2(sqrt(ex*ex + ey*ey), ez),
                                                  atan2(ey, ex), cp, pl);
                    colour = (0xFFu << 24)
                           | (uint32_t(bgc.b*255.0f) << 16)
                           | (uint32_t(bgc.g*255.0f) << 8)
                           |  uint32_t(bgc.r*255.0f);
                    done = true;
                    break;
                }

                const float q0 = s_prev.theta - M_PI_2_F;
                const float q1 = s.theta - M_PI_2_F;
                const bool maybe_equator_sep = sign_change_f(q0, q1) ||
                                               (min(abs(q0), abs(q1)) < 0.35f);
                if (maybe_equator_sep) {
                    float alpha = 0.0f;
                    if (first_event_alpha_hermite_f(
                            s_prev.theta, s.theta, s_prev.uth, s.uth, step_used, M_PI_2_F,
                            alpha, 8, 7)) {
                        const SeparableState x = sep_locate_event(sc, s_prev, step_used, alpha, 0, 0.0f);
                        const float r_hit = x.r;
                        const float phi_hit = x.phi;
                        if (r_hit >= kp.r_isco && r_hit <= kp.r_disk_out &&
                            !disk_tile_pass_through(r_hit, phi_hit, kp.r_isco, kp.r_disk_out, cp, cells)) {
                            const float red = robust_disk_redshift(r_hit, pt, pphi, M, a, Q, L, cp.observer_ut, cp.disk_sense);
                            colour = disk_color_abgr(r_hit, phi_hit, red,
                                                     M, a, kp.r_isco, kp.r_disk_out, cp, eqc.count, cells, pl.disk);
                            done = true;
                            break;
                        }
                    }
                }
                eq_cross_advance(eqc, s.theta - M_PI_2_F);
            }

            if (semi_ok && done) {
                write_pixel(output, light_out, py * width + px, colour, pl, cp);
                return;
            }
        }
    }

    // ── KS chart path (Lambda=0 only) ─────────────────────────
    const bool want_ks = (cp.chart == 1 && abs(L) <= 1e-8f);
    if (want_ks) {
        float X, Y, Z;
        const float phi_ks0 = cp.phi_obs + ks_azimuth_twist(r0, a, M, Q);
        BL_to_KS_spatial(r0, th0, phi_ks0, a, X, Y, Z);
        float pX, pY, pZ;
        const float pr_ks0 = pr + ks_radial_covector_shift(r0, a, M, Q, pt, pphi);
        bool ks_ok = BL_covector_to_KS(r0, th0, phi_ks0, a, pr_ks0, pth, pphi, pX, pY, pZ);

        float pT = pt;
        if (ks_ok) {
            float gu_ks[4][4];
            gUU_KS(X, Y, Z, M, a, Q, gu_ks);
            const float Aks = gu_ks[0][0];
            const float Bks = 2.0f * (gu_ks[0][1]*pX + gu_ks[0][2]*pY + gu_ks[0][3]*pZ);
            const float Cks = gu_ks[1][1]*pX*pX + gu_ks[2][2]*pY*pY + gu_ks[3][3]*pZ*pZ
                            + 2.0f*gu_ks[1][2]*pX*pY + 2.0f*gu_ks[1][3]*pX*pZ + 2.0f*gu_ks[2][3]*pY*pZ;
            const float dks = Bks*Bks - 4.0f*Aks*Cks;
            if (dks >= 0.0f && abs(Aks) > 1e-12f) {
                const float sq = sqrt(dks);
                const float pT1 = (-Bks - sq) / (2.0f*Aks);
                const float pT2 = (-Bks + sq) / (2.0f*Aks);
                pT = (pT1 < 0.0f) ? pT1 : pT2;
                if (pT > 0.0f) pT = min(pT1, pT2);
                ks_ok = isfinite(pT);
            } else {
                ks_ok = false;
            }
        }

        if (ks_ok) {
            float dlam_ks = max(cp.step_init, ADAPT_H_MIN);
            float prevX = X, prevY = Y, prevZ = Z;
            float prevPX = pX, prevPY = pY, prevPZ = pZ;
            float prev_r_ks = r0;
            EquatorCrossingsF eqc = eq_cross_start(Z);

            const int ks_iter_cap = max(cp.max_steps, 1);
            for (int iter = 0; iter < ks_iter_cap; ++iter) {
                const float step_used_ks = dlam_ks;
                if (!adaptive_step_ks(X, Y, Z, pX, pY, pZ, dlam_ks, pT, M, a, Q,
                                      cp.integrator_mode, cp.integrator_tol)) {
                    continue;
                }

                if (!(isfinite(X) && isfinite(Y) && isfinite(Z) &&
                      isfinite(pX) && isfinite(pY) && isfinite(pZ))) {
                    break;
                }

                const float r_now = r_KS(X, Y, Z, a);
                const float rh_cut = kp.r_horizon * 1.03f;
                const float r_escape = cp.r_obs * 1.05f;
                float best_alpha = 2.0f;
                int best_event = 0; // 0 none, 1 disk, 2 horizon, 3 escape

                {
                    const bool maybe_eq_ks = sign_change_f(prevZ, Z) ||
                                             (cp.intersection_mode != 0 && min(abs(prevZ), abs(Z)) < 0.35f);
                    float alpha = 0.0f;
                    bool hit_event = false;

                    float dX0=0.0f, dY0=0.0f, dZ0=0.0f, dpX0=0.0f, dpY0=0.0f, dpZ0=0.0f;
                    float dX1=0.0f, dY1=0.0f, dZ1=0.0f, dpX1=0.0f, dpY1=0.0f, dpZ1=0.0f;
                    if (maybe_eq_ks) {
                        geodesic_rhs_KS(prevX, prevY, prevZ, pT, prevPX, prevPY, prevPZ,
                                        M, a, Q, dX0,dY0,dZ0,dpX0,dpY0,dpZ0);
                        geodesic_rhs_KS(X, Y, Z, pT, pX, pY, pZ,
                                        M, a, Q, dX1,dY1,dZ1,dpX1,dpY1,dpZ1);
                        hit_event = first_event_alpha_mode_f(
                            prevZ, Z, dZ0, dZ1, step_used_ks, 0.0f,
                            cp.intersection_mode, alpha);
                    }

                    if (hit_event) {
                        const float Xh = interp_scalar_mode_f(prevX, X, dX0, dX1, step_used_ks, alpha, cp.intersection_mode);
                        const float Yh = interp_scalar_mode_f(prevY, Y, dY0, dY1, step_used_ks, alpha, cp.intersection_mode);
                        const float Zh = interp_scalar_mode_f(prevZ, Z, dZ0, dZ1, step_used_ks, alpha, cp.intersection_mode);
                        const float pXh = interp_scalar_mode_f(prevPX, pX, dpX0, dpX1, step_used_ks, alpha, cp.intersection_mode);
                        const float pYh = interp_scalar_mode_f(prevPY, pY, dpY0, dpY1, step_used_ks, alpha, cp.intersection_mode);
                        const float pZh = interp_scalar_mode_f(prevPZ, pZ, dpZ0, dpZ1, step_used_ks, alpha, cp.intersection_mode);
                        float r_hit, th_hit, ph_hit;
                        KS_to_BL_spatial(Xh, Yh, Zh, a, r_hit, th_hit, ph_hit);
                        // ph_hit is the KS azimuth: KS_covector_to_BL wants it as
                        // such, everything downstream wants the BL one.
                        const float ph_hit_bl = ph_hit - ks_azimuth_twist(r_hit, a, M, Q);
                        // A transparent Interstellar edge lets the ray through: it must still
                        // reach the horizon/escape checks and the prev-state update at the end
                        // of this iteration. A `continue` here skipped both, so the stale prevZ
                        // re-detected the same crossing every step and the ray ran to max_steps.
                        if (r_hit >= kp.r_isco && r_hit <= kp.r_disk_out &&
                            !disk_tile_pass_through(r_hit, ph_hit_bl, kp.r_isco, kp.r_disk_out, cp, cells)) {
                            float pr_hit, pth_hit, pphi_hit;
                            KS_covector_to_BL(r_hit, th_hit, ph_hit, a, pXh, pYh, pZh,
                                              pr_hit, pth_hit, pphi_hit);
                            const float red = robust_disk_redshift(r_hit, pT, pphi_hit, M, a, Q, L, cp.observer_ut, cp.disk_sense);
                            colour = disk_color_abgr(r_hit, ph_hit_bl, red,
                                                     M, a, kp.r_isco, kp.r_disk_out, cp, eqc.count, cells, pl.disk);
                            best_alpha = alpha;
                            best_event = 1;
                        }
                    }
                }

                const bool horizon_cross = ((prev_r_ks > rh_cut) && (r_now <= rh_cut)) || (r_now <= rh_cut);
                if (horizon_cross) {
                    const float denom_h = prev_r_ks - r_now;
                    float alpha_h = (abs(denom_h) > 1e-8f) ? ((prev_r_ks - rh_cut) / denom_h) : 0.0f;
                    alpha_h = clamp(alpha_h, 0.0f, 1.0f);
                    if (alpha_h < best_alpha) {
                        best_alpha = alpha_h;
                        best_event = 2;
                    }
                }

                const bool escape_cross = ((prev_r_ks < r_escape) && (r_now >= r_escape)) || (r_now >= r_escape);
                if (escape_cross) {
                    const float denom_e = r_now - prev_r_ks;
                    float alpha_e = (abs(denom_e) > 1e-8f) ? ((r_escape - prev_r_ks) / denom_e) : 1.0f;
                    alpha_e = clamp(alpha_e, 0.0f, 1.0f);
                    if (alpha_e < best_alpha) {
                        best_alpha = alpha_e;
                        best_event = 3;
                    }
                }

                if (best_event == 1) break;
                if (best_event == 2) break;
                if (best_event == 3) {
                    const float X_esc = prevX + best_alpha*(X - prevX);
                    const float Y_esc = prevY + best_alpha*(Y - prevY);
                    const float Z_esc = prevZ + best_alpha*(Z - prevZ);
                    (void)X_esc; (void)Y_esc; (void)Z_esc;
                    float th_esc, ph_esc;
                    ks_sky_direction(X, Y, Z, pT, pX, pY, pZ, M, a, Q, th_esc, ph_esc);
                    float4 bgc = sky_pixel(bg_tex, bg_samp, th_esc, ph_esc, cp, pl);
                    colour = (0xFFu << 24)
                           | (uint32_t(bgc.b*255.0f) << 16)
                           | (uint32_t(bgc.g*255.0f) << 8)
                           |  uint32_t(bgc.r*255.0f);
                    break;
                }

                eq_cross_advance(eqc, Z);
                prevX = X; prevY = Y; prevZ = Z;
                prevPX = pX; prevPY = pY; prevPZ = pZ;
                prev_r_ks = r_now;
            }

            write_pixel(output, light_out, py * width + px, colour, pl, cp);
            return;
        }
    }

    // Use the shared BL event tracer for single rays and numerical fallbacks.
    // The former duplicate loop always interpolated linearly in cos(theta),
    // ignoring cp.intersection_mode and bending the disk edge at coarse steps.
    const RayTraceResultBL result = trace_standard_bl_from_angles(
        alpha, beta, M, a, Q, L,
        cp.r_obs, cp.theta_obs, cp.phi_obs,
        kp.r_horizon, kp.r_isco, kp.r_disk_out,
        cp.intersection_mode, cp.integrator_mode,
        cp.max_steps, cp.step_init, cp.integrator_tol, cp, cells);
    if (result.outcome == 1) {
        colour = disk_color_abgr(result.r_hit, result.phi_hit, result.redshift,
                                 M, a, kp.r_isco, kp.r_disk_out, cp, result.ring_order, cells, pl.disk);
    } else if (result.outcome == 0) {
        const float4 bgc = sky_pixel(bg_tex, bg_samp,
                                            result.theta_esc, result.phi_esc, cp, pl);
        colour = pack_abgr(bgc.r,bgc.g,bgc.b);
    }

    write_pixel(output, light_out, py * width + px, colour, pl, cp);
}

// ── Kernel entrypoints (selectable) ──────────────────────────
// --gpu-geometry (audit A4): GeoPixels only, for the host to colour. A kernel
// of its own, so the colour kernels do not carry a second tracer: inside
// trace_pixel_single it made the kernel too large for the CI's virtual GPU.
// Pixel to (alpha, beta) as in trace_pixel_impl.
kernel void trace_pixel_geometry(
    constant KNdSParams& kp      [[buffer(1)]],
    constant CameraParams& cp    [[buffer(2)]],
    constant RenderParams& rp    [[buffer(3)]],
    constant float*    cells     [[buffer(6)]],   // stratified cells
    device uint*       geo_out   [[buffer(8)]],   // 20 words per pixel
    uint2               gid       [[thread_position_in_grid]])
{
    if ((int)gid.x >= (int)rp.tile_w || (int)gid.y >= (int)rp.tile_h) return;
    const int width = (int)rp.width, height = (int)rp.height;
    const int px = (int)gid.x + (int)rp.x_offset;
    const int py = (int)gid.y + (int)rp.y_offset;
    if (px >= width || py >= height) return;
    const int span = max(width - 1, 1);
    const float pxf = float(px) + cp.pixel_offset_x;
    const float pyf = float(py) + cp.pixel_offset_y;
    float alpha = cp.fov_h*(pxf - 0.5f*(width-1))  / float(span);
    float beta  = cp.fov_h*(0.5f*(height-1) - pyf) / float(span);
    (void)move_camera(cp, alpha, beta);   // the host multiplies the redshifts, see apply_camera_doppler
    // A semi-transparent disk: record one hit, or two, and go on through it.
    DiskLayers lay{};
    lay.layers = cp.disk_opacity < 1.0f - 1e-6f || cp.disk_edge > 0.0f ? max(cp.disk_layers, 1) : 0;
    lay.behind = 2;
    const RayTraceResultBL c = (cp.chart == 1 && abs(kp.Lambda) <= 1e-8f)
        ? trace_standard_ks_layered<true>(alpha, beta, kp.M, kp.a, kp.Q, kp.Lambda,
              cp.r_obs, cp.theta_obs, cp.phi_obs, kp.r_horizon, kp.r_isco, kp.r_disk_out,
              cp.intersection_mode, cp.integrator_mode, cp.max_steps, cp.step_init,
              cp.integrator_tol, cp, cells, lay)
        : trace_standard_bl_layered<true>(alpha, beta, kp.M, kp.a, kp.Q, kp.Lambda,
              cp.r_obs, cp.theta_obs, cp.phi_obs, kp.r_horizon, kp.r_isco, kp.r_disk_out,
              cp.intersection_mode, cp.integrator_mode, cp.max_steps, cp.step_init,
              cp.integrator_tol, cp, cells, lay);
    write_geo(geo_out, py * width + px, c, lay);
}

kernel void trace_pixel(
    device uint32_t*   output    [[buffer(0)]],
    constant KNdSParams& kp      [[buffer(1)]],
    constant CameraParams& cp    [[buffer(2)]],
    constant RenderParams& rp    [[buffer(3)]],
    constant float*    cells     [[buffer(6)]],   // stratified cells
    device float*      light_out [[buffer(7)]],   // --radiance pixel light
    texture2d<float, access::sample> bg_tex [[texture(0)]],
    sampler             bg_samp   [[sampler(0)]],
    uint2               gid       [[thread_position_in_grid]])
{
    trace_pixel_impl(output, kp, cp, rp, bg_tex, bg_samp, gid, cells, light_out);
}

kernel void trace_pixel_single(
    device uint32_t*   output    [[buffer(0)]],
    constant KNdSParams& kp      [[buffer(1)]],
    constant CameraParams& cp    [[buffer(2)]],
    constant RenderParams& rp    [[buffer(3)]],
    constant float*    cells     [[buffer(6)]],   // stratified cells
    device float*      light_out [[buffer(7)]],   // --radiance pixel light
    texture2d<float, access::sample> bg_tex [[texture(0)]],
    sampler             bg_samp   [[sampler(0)]],
    uint2               gid       [[thread_position_in_grid]])
{
    CameraParams local = cp;
    local.use_bundles = 0;
    trace_pixel_impl(output, kp, local, rp, bg_tex, bg_samp, gid, cells, light_out);
}

kernel void trace_pixel_bundle(
    device uint32_t*   output    [[buffer(0)]],
    constant KNdSParams& kp      [[buffer(1)]],
    constant CameraParams& cp    [[buffer(2)]],
    constant RenderParams& rp    [[buffer(3)]],
    constant float*    cells     [[buffer(6)]],   // stratified cells
    device float*      light_out [[buffer(7)]],   // --radiance pixel light
    texture2d<float, access::sample> bg_tex [[texture(0)]],
    sampler             bg_samp   [[sampler(0)]],
    uint2               gid       [[thread_position_in_grid]])
{
    CameraParams local = cp;
    local.use_bundles = 1;
    // Bundle GPU path uses the requested chart when supported.
    local.solver_mode = 0;
    if (local.chart == 1 && abs(kp.Lambda) > 1e-8f) local.chart = 0;
    trace_pixel_impl(output, kp, local, rp, bg_tex, bg_samp, gid, cells, light_out);
}

// Only the listed pixels (flat indices into the full frame), one thread each:
// ring refinement traces the pixels on a ring-order boundary again at each
// sub-pixel offset. Each thread runs the single-ray path on a one-pixel tile,
// so it writes the same output slot a full-frame dispatch would.
kernel void trace_pixel_list(
    device uint32_t*   output    [[buffer(0)]],
    constant KNdSParams& kp      [[buffer(1)]],
    constant CameraParams& cp    [[buffer(2)]],
    constant RenderParams& rp    [[buffer(3)]],
    device const uint32_t* pixels [[buffer(4)]],
    constant uint&     npixels   [[buffer(5)]],
    constant float*    cells     [[buffer(6)]],   // stratified cells
    device float*      light_out [[buffer(7)]],   // --radiance pixel light
    texture2d<float, access::sample> bg_tex [[texture(0)]],
    sampler             bg_samp   [[sampler(0)]],
    uint                tid       [[thread_position_in_grid]])
{
    if (tid >= npixels) return;
    const uint flat = pixels[tid];
    RenderParams one = rp;
    one.x_offset = flat % rp.width;
    one.y_offset = flat / rp.width;
    one.tile_w = 1;
    one.tile_h = 1;
    CameraParams local = cp;
    local.use_bundles = 0;
    trace_pixel_impl(output, kp, local, one, bg_tex, bg_samp, uint2(0, 0), cells, light_out);
}
