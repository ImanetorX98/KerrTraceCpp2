#pragma once
// ============================================================
//  Ray Bundle — geodesic-deviation approach
//
//  For every pixel we trace a small pencil of photons to model
//  the finite angular size of the pixel on the sky.  The bundle
//  deforms as it propagates through the curved spacetime; its
//  shape at the disk tells us:
//    • which region of the disk contributes to this pixel
//    • how much disk area one unit of solid angle covers
//    • a smooth, flicker-free luminosity estimate
//
//  ── Implementation: variational (Jacobi-field) equations ─────
//
//  Instead of tracing 5 separate rays we integrate the
//  linearised Hamiltonian flow alongside the main geodesic.
//
//  State:   z = (r, θ, p_r, p_θ)  (p_t, p_φ conserved)
//  Flow:    dz/dλ = f(z)   from Hamilton's equations
//  Variation: d(δz)/dλ = M(z) δz
//
//  M is the 4×4 symplectic-gradient matrix of H:
//         ┌  H_{p,q}   H_{p,p} ┐
//    M  = │                    │   (block notation)
//         └ −H_{q,q}  −H_{q,p} ┘
//
//  where  H_{ab} = ∂²H/∂z^a∂z^b  (Hessian, computed by
//  central finite differences — 9 metric evaluations total).
//
//  We evolve a 4×2 matrix of deviation vectors W = [δz_u | δz_v]
//  whose columns correspond to displacements along the two
//  orthogonal screen directions (α, β).
//
//  Initial conditions  (at the camera, large r, approx. flat):
//    δz_u(0) = ∂z/∂α  at pixel centre  (numerical)
//    δz_v(0) = ∂z/∂β  at pixel centre  (numerical)
//
//  At disk crossing the 4×2 matrix W projects onto the disk's
//  (r, φ) plane, giving a 2×2 Jacobi map J.
//  |det J| is disk area per unit solid angle, in M^2/sr: the
//  in-plane displacement (dr, r dphi) per screen angle (alpha, beta).
//  Not a dimensionless magnification and not normalised; values of
//  10^3 to 10^6 are ordinary for a camera at r = 60
//  (tests/magnif_regression.cpp checks it against neighbouring rays).
//
//  References:
//    James et al. (2015) CQG 32 065001  [DNGR / Interstellar]
//    Luminet (2019) Universe 5(1) 9      [historical review]
//    Pihajoki et al. (2018) ApJ 863 8    [Arcmancer]
// ============================================================
#include "camera.hpp"
#include "renderer/palette_math.hpp"
#include "geodesic.hpp"
#include "knds_metric.hpp"
#include <array>
#include <cmath>

// ── Deviation operator ───────────────────────────────────────
//  The bundle is a family of geodesics parameterised by the screen angles
//  (alpha, beta). Its deviation obeys the variational equation of the flow, and
//  the two things that were wrong before are both visible in the state list:
//
//    z = (r, theta, phi, p_r, p_theta),   parameters (p_t, p_phi)
//
//  1. p_t and p_phi are conserved ALONG a ray but DIFFER BETWEEN the rays of the
//     bundle, so they are parameters of the flow, not constants of the family.
//     The deviation is therefore inhomogeneous:
//
//       d(dz)/dl = (df/dz) dz + (df/dp_t) dp_t + (df/dp_phi) dp_phi
//
//     with dp_t and dp_phi constant per screen direction. The previous code
//     integrated only the homogeneous part, from the first step onward.
//
//  2. phi was not part of the deviation at all, yet the footprint on the disk
//     lives in the (dr, r dphi) plane. The old code substituted dtheta, which at
//     theta = pi/2 does not even lie in that plane.
//
//  Measured consequence: |det J| was ANTI-correlated with the finite-difference
//  Jacobian d(r,phi)/d(alpha,beta) -- log-log correlation -0.416 over 16 279
//  clean disk pixels, ratio spread 37x. See docs/PLAN-2026-09-05.md.
//
//  H = 1/2 g^{mu nu} p_mu p_nu is exactly quadratic in the momenta, so no
//  Hessian of H is needed: the momentum-momentum block IS the inverse metric,
//  and the mixed blocks are first derivatives of it contracted with p. Only
//  g^{mu nu} and its first and second derivatives in (r, theta) are required,
//  which is both cheaper and far better conditioned than differencing H itself.
//
//    r'      = g^{r nu} p_nu
//    theta'  = g^{th nu} p_nu
//    phi'    = g^{ph nu} p_nu
//    p_r'    = -1/2 d_r  g^{mu nu} p_mu p_nu
//    p_th'   = -1/2 d_th g^{mu nu} p_mu p_nu
//
//  Index order for the metric is BL: (t, r, theta, phi) = (0, 1, 2, 3).
struct BundleOps {
    double A[5][5];   ///< df/dz
    double B[5][2];   ///< df/d(p_t, p_phi)
    double f[5];      ///< the flow itself
};

static KT_RAY_INLINE void bundle_ops(const kt::MetricMath& g,
                       double r, double theta,
                       double pr, double pth,
                       double pt, double pphi,
                       BundleOps& op) {
    const double hr = 1e-5 * (::fabs(r) + 1.0);
    const double ht = 1e-5;

    double G[4][4], Gr_p[4][4], Gr_m[4][4], Gt_p[4][4], Gt_m[4][4];
    double Gpp[4][4], Gpm[4][4], Gmp[4][4], Gmm[4][4];
    g.contravariant_BL(r,      theta,      G);
    g.contravariant_BL(r + hr, theta,      Gr_p);
    g.contravariant_BL(r - hr, theta,      Gr_m);
    g.contravariant_BL(r,      theta + ht, Gt_p);
    g.contravariant_BL(r,      theta - ht, Gt_m);
    g.contravariant_BL(r + hr, theta + ht, Gpp);
    g.contravariant_BL(r + hr, theta - ht, Gpm);
    g.contravariant_BL(r - hr, theta + ht, Gmp);
    g.contravariant_BL(r - hr, theta - ht, Gmm);

    double dGr[4][4], dGt[4][4], d2Grr[4][4], d2Gtt[4][4], d2Grt[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            dGr[i][j]   = (Gr_p[i][j] - Gr_m[i][j]) / (2.0*hr);
            dGt[i][j]   = (Gt_p[i][j] - Gt_m[i][j]) / (2.0*ht);
            d2Grr[i][j] = (Gr_p[i][j] - 2.0*G[i][j] + Gr_m[i][j]) / (hr*hr);
            d2Gtt[i][j] = (Gt_p[i][j] - 2.0*G[i][j] + Gt_m[i][j]) / (ht*ht);
            d2Grt[i][j] = (Gpp[i][j] - Gpm[i][j] - Gmp[i][j] + Gmm[i][j])
                        / (4.0*hr*ht);
        }

    const double p[4] = {pt, pr, pth, pphi};
    // V_a(D) = D^{a nu} p_nu ,  Q(D) = D^{mu nu} p_mu p_nu
    auto V = [&](const double D[4][4], int a) {
        double s = 0.0;
        for (int n = 0; n < 4; ++n) s += D[a][n] * p[n];
        return s;
    };
    auto Q = [&](const double D[4][4]) {
        double s = 0.0;
        for (int m = 0; m < 4; ++m)
            for (int n = 0; n < 4; ++n) s += D[m][n] * p[m] * p[n];
        return s;
    };

    op.f[0] = V(G, 1);
    op.f[1] = V(G, 2);
    op.f[2] = V(G, 3);
    op.f[3] = -0.5 * Q(dGr);
    op.f[4] = -0.5 * Q(dGt);

    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) op.A[i][j] = 0.0;
        op.B[i][0] = op.B[i][1] = 0.0;
    }

    // Positions: d(x^a)'/dz. Column 2 (phi) stays zero -- H is axisymmetric.
    op.A[0][0] = V(dGr, 1);  op.A[0][1] = V(dGt, 1);
    op.A[0][3] = G[1][1];    op.A[0][4] = G[1][2];
    op.A[1][0] = V(dGr, 2);  op.A[1][1] = V(dGt, 2);
    op.A[1][3] = G[2][1];    op.A[1][4] = G[2][2];
    op.A[2][0] = V(dGr, 3);  op.A[2][1] = V(dGt, 3);
    op.A[2][3] = G[3][1];    op.A[2][4] = G[3][2];

    // Momenta: d(p_a)'/dz.
    op.A[3][0] = -0.5 * Q(d2Grr);  op.A[3][1] = -0.5 * Q(d2Grt);
    op.A[3][3] = -V(dGr, 1);       op.A[3][4] = -V(dGr, 2);
    op.A[4][0] = -0.5 * Q(d2Grt);  op.A[4][1] = -0.5 * Q(d2Gtt);
    op.A[4][3] = -V(dGt, 1);       op.A[4][4] = -V(dGt, 2);

    // Forcing by the conserved parameters, which differ across the bundle.
    op.B[0][0] = G[1][0];      op.B[0][1] = G[1][3];
    op.B[1][0] = G[2][0];      op.B[1][1] = G[2][3];
    op.B[2][0] = G[3][0];      op.B[2][1] = G[3][3];
    op.B[3][0] = -V(dGr, 0);   op.B[3][1] = -V(dGr, 3);
    op.B[4][0] = -V(dGt, 0);   op.B[4][1] = -V(dGt, 3);
}

// ── Bundle state: main geodesic + 5×2 deviation matrix W ─────
//  W rows are (dr, dtheta, dphi, dp_r, dp_theta); columns are the two screen
//  directions. dpt and dpphi are the constant parameter deviations of the same
//  two directions.
struct BundleState {
    GeodesicState geo;
    double W[5][2];
    double dpt[2];
    double dpphi[2];
};

static KT_RAY_INLINE void bundle_rhs(const kt::MetricMath& g,
                       const GeodesicState& s,
                       const double W[5][2],
                       const double dpt[2],
                       const double dpphi[2],
                       double dz[5],
                       double dW[5][2])
{
    BundleOps op;
    bundle_ops(g, s.r, s.theta, s.pr, s.ptheta, s.pt, s.pphi, op);
    for (int i = 0; i < 5; ++i) dz[i] = op.f[i];

    for (int i = 0; i < 5; ++i)
        for (int k = 0; k < 2; ++k) {
            double acc = op.B[i][0]*dpt[k] + op.B[i][1]*dpphi[k];
            for (int j = 0; j < 5; ++j) acc += op.A[i][j] * W[j][k];
            dW[i][k] = acc;
        }
}

// ── RK4 step for bundle ───────────────────────────────────────
//  phi is now integrated as part of the state (dz[2]) rather than by a separate
//  quadrature, so that the deviation and the ray see exactly the same phi.
static KT_RAY_INLINE void bundle_rk4(const kt::MetricMath& g, BundleState& bs, double dlam) {
    const GeodesicState s0 = bs.geo;
    double W0[5][2];
    for (int i = 0; i < 5; ++i) for (int k = 0; k < 2; ++k) W0[i][k] = bs.W[i][k];

    double dz[4][5], dW[4][2][2];
    double dWs[4][5][2];

    GeodesicState st = s0;
    double Wt[5][2];
    const double frac[4] = {0.0, 0.5, 0.5, 1.0};

    for (int stage = 0; stage < 4; ++stage) {
        if (stage == 0) {
            st = s0;
            for (int i = 0; i < 5; ++i) for (int k = 0; k < 2; ++k) Wt[i][k] = W0[i][k];
        } else {
            const double f = frac[stage] * dlam;
            const int prev = stage - 1;
            st = s0;
            st.r      = s0.r      + f*dz[prev][0];
            st.theta  = s0.theta  + f*dz[prev][1];
            st.phi    = s0.phi    + f*dz[prev][2];
            st.pr     = s0.pr     + f*dz[prev][3];
            st.ptheta = s0.ptheta + f*dz[prev][4];
            for (int i = 0; i < 5; ++i)
                for (int k = 0; k < 2; ++k)
                    Wt[i][k] = W0[i][k] + f*dWs[prev][i][k];
        }
        bundle_rhs(g, st, Wt, bs.dpt, bs.dpphi, dz[stage], dWs[stage]);
    }
    (void)dW;

    auto comb = [&](int i) {
        return (dz[0][i] + 2.0*dz[1][i] + 2.0*dz[2][i] + dz[3][i]) * dlam / 6.0;
    };
    bs.geo.r      += comb(0);
    bs.geo.theta  += comb(1);
    bs.geo.phi    += comb(2);
    bs.geo.pr     += comb(3);
    bs.geo.ptheta += comb(4);
    for (int i = 0; i < 5; ++i)
        for (int k = 0; k < 2; ++k)
            bs.W[i][k] += (dWs[0][i][k] + 2.0*dWs[1][i][k]
                         + 2.0*dWs[2][i][k] + dWs[3][i][k]) * dlam / 6.0;
}

// ── Adaptive bundle step (RK4 + step-doubling) ───────────────
static KT_RAY_INLINE bool bundle_adaptive(const kt::MetricMath& g, BundleState& bs,
                            double& dlam, double tol = 1e-7) {
    const BundleState s0 = bs;

    BundleState sA = s0;
    bundle_rk4(g, sA, dlam);

    BundleState sB = s0;
    bundle_rk4(g, sB, 0.5*dlam);
    bundle_rk4(g, sB, 0.5*dlam);

    const double err = ::sqrt(
        (sA.geo.r      - sB.geo.r)      * (sA.geo.r      - sB.geo.r)      +
        (sA.geo.theta  - sB.geo.theta)  * (sA.geo.theta  - sB.geo.theta)  +
        (sA.geo.pr     - sB.geo.pr)     * (sA.geo.pr     - sB.geo.pr)     +
        (sA.geo.ptheta - sB.geo.ptheta) * (sA.geo.ptheta - sB.geo.ptheta)
    ) / 15.0;

    if (!kt::RayCamera::finite_value(err)) {
        bs = s0;
        dlam = (kt::RayCamera::finite_value(dlam) && dlam > 1e-10) ? dlam * 0.5 : 1e-6;
        if (dlam < 1e-10) dlam = 1e-10;
        return false;
    }

    const bool accepted = (err < tol || dlam < 1e-10);
    if (accepted) {
        bs = sB;
        const double scale = (err > 1e-14)
                           ? 0.9 * ::pow(tol/err, 0.2)
                           : 4.0;
        double hnew = dlam * scale;
        if (!kt::RayCamera::finite_value(hnew)) hnew = dlam;
        dlam = hnew;
        if (dlam > 100.0) dlam = 100.0;
        if (dlam < 1e-10) dlam = 1e-10;
    } else {
        bs = s0;
        const double half = dlam * 0.5;
        double hnew = dlam * 0.9 * ::pow(tol/err, 0.25);
        if (!kt::RayCamera::finite_value(hnew)) hnew = half;
        dlam = hnew;
        if (dlam > half)  dlam = half;
        if (dlam < 1e-10) dlam = 1e-10;
    }
    return accepted;
}

// No host callbacks or frame pointers in the device copy.
struct DiskTransparency {
    ColorParams colors{};
    double rin = 0, rout = 0;
    KT_RAY_INLINE bool see_through(double r, double phi) const {
        return rout > rin && kt::disk_gap(r, phi, rin, rout, colors);
    }
};

// ── Bundle result ─────────────────────────────────────────────
struct BundleResult {
    bool   disk_hit    = false;
    double r_hit       = 0.0;
    double redshift    = 1.0;
    double magnif      = 1.0;  ///< |det d(r, r phi)/d(alpha, beta)|: disk area per steradian
    double theta_esc   = 0.0;  ///< final θ on escape (for background lookup)
    double phi_esc     = 0.0;  ///< final φ on escape
    double phi_disk    = 0.0;  ///< BL azimuthal angle at disk crossing
    // Edge vectors of the pixel's footprint on the disk, in (r, φ), already
    // scaled by the pixel's angular size. DNGR §2.2(iii) integrates the emission
    // over this region rather than sampling the centre.
    // Footprint of the pixel, per pixel rather than per radian.
    //   fp_*  : (dr, dphi) in the equatorial plane, at a disk hit
    //   sky_* : (dtheta, dphi) on the celestial sphere, where the ray escapes
    // A rim pixel that is only partly covered needs BOTH: the disk footprint to
    // shade and to measure coverage, the sky footprint to filter the background
    // it composites behind itself.
    double fp_dr_a = 0.0, fp_dphi_a = 0.0;
    double fp_dr_b = 0.0, fp_dphi_b = 0.0;
    double sky_dth_a = 0.0, sky_dph_a = 0.0;
    double sky_dth_b = 0.0, sky_dph_b = 0.0;
    /// Fraction of the pixel's footprint that actually lands on the disk. 1 in
    /// the interior; below 1 only where the footprint straddles r_disk_in or
    /// r_disk_out. Whether a ray hits the disk is otherwise a binary decision,
    /// and that is what makes the silhouette alias.
    double coverage = 1.0;
    /// Equatorial crossings before the disk hit (ring order, see EquatorCrossings).
    int ring_order = 0;
    /// The ray fell into the horizon. Without it a horizon ray looked like an
    /// escape towards (theta, phi) = (0, 0), and the shadow was filled with the
    /// sky at the north pole whenever a background was set.
    bool horizon = false;
    bool   behind_escaped = false;   ///< the uncovered part sees the background
    double behind_theta = 0.0, behind_phi = 0.0;
};

// ── Initial deviation of the bundle ──────────────────────────
//  Every ray of the bundle leaves the SAME event (the camera), so the position
//  deviations all start at zero and the whole bundle is born in the momenta:
//
//      dz(0) = (0, 0, 0, dp_r, dp_theta) ,  plus the constants dp_t, dp_phi.
//
//  dp_t and dp_phi are what the old code dropped. They are conserved along each
//  ray but differ between rays, so they enter the deviation as a constant
//  forcing rather than as part of the evolving vector.
static KT_RAY_INLINE void init_bundle(const kt::RayCamera& cam,
                        double alpha, double beta,
                        const kt::MetricMath& g,
                        double W[5][2], double dpt[2], double dpphi[2]) {
    const double eps = cam.fov_h / cam.width * 0.5;  // half a pixel, in radians

    const GeodesicState s_ap = cam.angle_ray(alpha+eps, beta,   g);
    const GeodesicState s_am = cam.angle_ray(alpha-eps, beta,   g);
    const GeodesicState s_bp = cam.angle_ray(alpha,   beta+eps, g);
    const GeodesicState s_bm = cam.angle_ray(alpha,   beta-eps, g);
    const double inv = 1.0 / (2.0*eps);

    for (int i = 0; i < 3; ++i) { W[i][0] = 0.0; W[i][1] = 0.0; }
    W[3][0] = (s_ap.pr     - s_am.pr)     * inv;
    W[4][0] = (s_ap.ptheta - s_am.ptheta) * inv;
    W[3][1] = (s_bp.pr     - s_bm.pr)     * inv;
    W[4][1] = (s_bp.ptheta - s_bm.ptheta) * inv;

    dpt[0]   = (s_ap.pt   - s_am.pt)   * inv;
    dpphi[0] = (s_ap.pphi - s_am.pphi) * inv;
    dpt[1]   = (s_bp.pt   - s_bm.pt)   * inv;
    dpphi[1] = (s_bp.pphi - s_bm.pphi) * inv;
}

// Footprint on the celestial sphere: how the escape direction changes across
// the pixel, in (dtheta, dphi) per pixel.
static KT_RAY_INLINE void sky_footprint(const kt::MetricMath& g, const GeodesicState& st,
                          const double W[5][2], const double dpt[2], const double dpphi[2],
                          double dang,
                          double& dth_a, double& dph_a,
                          double& dth_b, double& dph_b) {
    // The sky is looked up by direction of travel (sky_direction), so the
    // footprint is the change of that direction across the pixel: the state is
    // moved along each Jacobi column (with its dp_t, dp_phi) and differenced.
    // A direction barely changes along the ray this far out, so the lambda
    // offset between neighbours needs no projection here.
    double out[2][2] = {{0, 0}, {0, 0}};
    for (int col = 0; col < 2; ++col) {
        const double e = 1e-3;
        double th[2], ph[2];
        for (int k = 0; k < 2; ++k) {
            const double sgn = k ? -e : e;
            GeodesicState p = st;
            p.r += sgn*W[0][col]; p.theta += sgn*W[1][col]; p.phi += sgn*W[2][col];
            p.pr += sgn*W[3][col]; p.ptheta += sgn*W[4][col];
            p.pt += sgn*dpt[col];  p.pphi += sgn*dpphi[col];
            sky_direction(g, p, th[k], ph[k]);
        }
        out[col][0] = (th[0] - th[1]) / (2*e) * dang;
        out[col][1] = ::remainder(ph[0] - ph[1], 2*M_PI) / (2*e) * dang;
    }
    if (!(kt::RayCamera::finite_value(out[0][0]) && kt::RayCamera::finite_value(out[0][1]) &&
          kt::RayCamera::finite_value(out[1][0]) && kt::RayCamera::finite_value(out[1][1]))) {
        dth_a = dph_a = dth_b = dph_b = 0.0;
        return;
    }
    dth_a = out[0][0]; dph_a = out[0][1];
    dth_b = out[1][0]; dph_b = out[1][1];
}

// ── Main bundle trace ─────────────────────────────────────────
static KT_RAY_INLINE BundleResult trace_bundle_at(int px, int py, double observer_ut, double horizon, double sense,
                                  const kt::RayCamera& cam,
                                  const kt::MetricMath& g,
                                  double r_disk_in,
                                  double r_disk_out,
                                  double r_escape,
                                  int max_steps,
                                  double step_init,
                                  double tol,
                                  double pixel_offset_x,
                                  double pixel_offset_y,
                                  const DiskTransparency& transp) {
    const int span = (cam.width > 1) ? (cam.width - 1) : 1;
    const double x = (double)px + pixel_offset_x;
    const double y = (double)py + pixel_offset_y;
    const double alpha = cam.fov_h*(x - 0.5*(cam.width-1))  / span;
    const double beta  = cam.fov_h*(0.5*(cam.height-1) - y) / span;
    const double dang  = cam.fov_h / span;   // angular size of one pixel

    BundleState bs;
    bs.geo = cam.angle_ray(alpha, beta, g);
    init_bundle(cam, alpha, beta, g, bs.W, bs.dpt, bs.dpphi);
    const double observer_frequency = -bs.geo.pt * observer_ut;

    const double rh  = horizon;
    const double rh_cut = rh * 1.03;
    double dlam      = kt::palette_max(step_init, 1e-10);
    const int max_iter = max_steps > 0 ? max_steps : 1;
    EquatorCrossings crossings(equator_side(bs.geo.theta));

    for (int iter = 0; iter < max_iter; ++iter) {
        const BundleState bs_prev = bs;
        double step_used = dlam;
        int rejects = 0;
        while (true) {
            step_used = dlam;
            if (bundle_adaptive(g, bs, dlam, tol)) break;
            if (!kt::RayCamera::finite_value(dlam) || ++rejects > 64) {
                // Stuck integrator: an escape where the ray is, as trace_single does.
                BundleResult stuck{false, bs.geo.r, 1.0, 1.0, bs.geo.theta, bs.geo.phi};
                return stuck;
            }
        }

        const double r = bs.geo.r;

        double best_alpha = 2.0;
        enum class StepEvent { NONE, DISK, HORIZON, ESCAPE };
        StepEvent best_event = StepEvent::NONE;

        double disk_r_hit  = 0.0;
        double disk_red    = 1.0;
        double disk_det    = 1.0;
        double disk_phi    = 0.0;
        double disk_fp_dr_a = 0.0, disk_fp_dphi_a = 0.0;
        double disk_fp_dr_b = 0.0, disk_fp_dphi_b = 0.0;

        const EquatorPlane plane = nearest_equator(bs_prev.geo.theta, bs.geo.theta);
        const double q0 = bs_prev.geo.theta - plane.theta;
        const double q1 = bs.geo.theta      - plane.theta;
        const bool maybe_equator = sign_change(q0, q1) ||
                                   (kt::palette_min(::fabs(q0), ::fabs(q1)) < 0.35);
        if (maybe_equator) {
            double dr0,dth0,dpr0,dpth0;
            double dr1,dth1,dpr1,dpth1;
            geodesic_rhs(g, bs_prev.geo.r, bs_prev.geo.theta, bs_prev.geo.pr, bs_prev.geo.ptheta,
                         bs_prev.geo.pt, bs_prev.geo.pphi, dr0,dth0,dpr0,dpth0);
            geodesic_rhs(g, bs.geo.r, bs.geo.theta, bs.geo.pr, bs.geo.ptheta,
                         bs.geo.pt, bs.geo.pphi, dr1,dth1,dpr1,dpth1);
            double alpha = 0.0;
            // NOT a `continue`: this block only decides whether the step crossed
            // the disk. The horizon and escape tests live below, and skipping
            // them left the ray unable to terminate. maybe_equator is true
            // whenever the ray is within 0.35 rad of the equatorial plane, which
            // for a near-equatorial camera is almost every step, so almost every
            // ray ran to max_steps instead of stopping after a few hundred.
            const bool crossed_equator = first_event_alpha_hermite(
                    bs_prev.geo.theta, bs.geo.theta, dth0, dth1, step_used, plane.theta,
                    alpha, 8, 8);
            const double r_hit = crossed_equator
                ? hermite_interp_scalar(bs_prev.geo.r, bs.geo.r, dr0, dr1, step_used, alpha)
                : 0.0;
            const double phi_cross = crossed_equator
                ? bs_prev.geo.phi + alpha * (bs.geo.phi - bs_prev.geo.phi) + plane.phi_shift : 0.0;
            // A transparent patch is not a hit: keep going, exactly as the
            // single-ray tracers do, or the fade at the rim renders as black.
            const bool see_through = crossed_equator &&
                                     transp.see_through(r_hit, phi_cross);
            if (crossed_equator && !see_through &&
                r_hit >= r_disk_in && r_hit <= r_disk_out) {
                // Same invariant frequency ratio as the single-ray tracers.
                const double red = g.frequency_shift(
                    r_hit, bs.geo.pt, bs.geo.pphi, observer_frequency, -g.keplerian_omega(r_hit,sense));

                // ── Jacobi map  J: screen (α,β) → disk (r, r φ) ────
                // Footprint in the plane of the disk.
                //
                // Two corrections over the old code, both needed. First, the
                // displacement of a bundle edge in the disk is (dr, r dphi), not
                // (dr, dtheta): at theta = pi/2 the dtheta direction is normal to
                // the disk and describes no area in it.
                //
                // Second, and this is the one that is easy to miss: W is the
                // deviation at equal affine parameter, but neighbouring rays do
                // not cross the equator at the same lambda. The footprint is the
                // deviation on the CROSSING SURFACE, so the flow direction has to
                // be projected out. Requiring the neighbour to be on theta = pi/2
                // as well fixes its lambda offset,
                //
                //     dtheta + theta' dl = 0   =>   dl = -dtheta/theta' ,
                //
                // and the in-plane displacement is then
                //
                //     dr_surf   = dr   + r'   dl ,
                //     dphi_surf = dphi + phi' dl .
                //
                // Without this the matrix mixes in the motion along the ray and
                // its determinant is unrelated to the area the pixel covers.
                double f_r, f_th, f_pr, f_pth;
                geodesic_rhs(g, r_hit, plane.theta, bs.geo.pr, bs.geo.ptheta,
                             bs.geo.pt, bs.geo.pphi, f_r, f_th, f_pr, f_pth);
                const double f_phi = dphi_vel(g, r_hit, plane.theta,
                                              bs.geo.pt, bs.geo.pphi);

                auto Wi = [&](int row, int col) {
                    return bs_prev.W[row][col]
                         + alpha * (bs.W[row][col] - bs_prev.W[row][col]);
                };
                double J00 = 0.0, J01 = 0.0, J10 = 0.0, J11 = 0.0;
                if (::fabs(f_th) > 1e-14) {
                    const double dl_a = -Wi(1,0) / f_th;
                    const double dl_b = -Wi(1,1) / f_th;
                    J00 = Wi(0,0) + f_r   * dl_a;
                    J01 = Wi(0,1) + f_r   * dl_b;
                    J10 = r_hit * (Wi(2,0) + f_phi * dl_a);
                    J11 = r_hit * (Wi(2,1) + f_phi * dl_b);
                } else {
                    J00 = Wi(0,0);            J01 = Wi(0,1);
                    J10 = r_hit * Wi(2,0);    J11 = r_hit * Wi(2,1);
                }

                double det = ::fabs(J00*J11 - J01*J10);
                det = det < 1e-12 ? 1e-12 : det;
                // Per-pixel footprint: J is per unit (alpha, beta), so scale by
                // the angular size of one pixel. J10/J11 carry a factor r_hit
                // (they are r*dphi), which is removed to store a plain dphi.
                const double inv_r = 1.0 / kt::palette_max(r_hit, 1e-12);
                disk_fp_dr_a   = J00 * dang;
                disk_fp_dphi_a = J10 * dang * inv_r;
                disk_fp_dr_b   = J01 * dang;
                disk_fp_dphi_b = J11 * dang * inv_r;
                disk_r_hit  = r_hit;
                disk_red    = red;
                disk_det    = det;
                disk_phi    = phi_cross;
                best_alpha  = alpha;
                best_event  = StepEvent::DISK;
            }
        }
        const bool horizon_cross = ((bs_prev.geo.r > rh_cut) && (r <= rh_cut)) || (r <= rh_cut);
        if (horizon_cross) {
            const double denom_h = bs_prev.geo.r - r;
            double alpha_h = (::fabs(denom_h) > 1e-12) ? ((bs_prev.geo.r - rh_cut) / denom_h) : 0.0;
            alpha_h = alpha_h < 0.0 ? 0.0 : alpha_h > 1.0 ? 1.0 : alpha_h;
            if (alpha_h < best_alpha) {
                best_alpha = alpha_h;
                best_event = StepEvent::HORIZON;
            }
        }

        const bool escape_cross = ((bs_prev.geo.r < r_escape) && (r >= r_escape)) || (r >= r_escape);
        if (escape_cross) {
            const double denom_e = r - bs_prev.geo.r;
            double alpha_e = (::fabs(denom_e) > 1e-12) ? ((r_escape - bs_prev.geo.r) / denom_e) : 1.0;
            alpha_e = alpha_e < 0.0 ? 0.0 : alpha_e > 1.0 ? 1.0 : alpha_e;
            if (alpha_e < best_alpha) {
                best_alpha = alpha_e;
                best_event = StepEvent::ESCAPE;
            }
        }

        if (best_event == StepEvent::DISK) {
            BundleResult out{true, disk_r_hit, disk_red, disk_det, 0.0, 0.0, disk_phi,
                             disk_fp_dr_a, disk_fp_dphi_a, disk_fp_dr_b, disk_fp_dphi_b};
            out.ring_order = crossings.count;

            // Coverage of the pixel by the disk, sampled on the same footprint.
            // Measured at 480x270, a=0.9: all 1536 boundary pixels border the
            // background and none the horizon, and 1446 of them sit against
            // r_disk_out or r_disk_in rather than the silhouette -- so the
            // radial bounds are what has to be resolved. The footprint straddles
            // the edge by construction there: median radial extent 0.243 M
            // against a median distance to r_out of 0.118 M.
            {
                const double ha_r = 0.5*disk_fp_dr_a, hb_r = 0.5*disk_fp_dr_b;
                int inside = 0, total = 0;
                const int N = 4;
                for (int i = -N; i <= N; ++i)
                    for (int j = -N; j <= N; ++j) {
                        const double u = double(i)/double(N), v = double(j)/double(N);
                        if (u*u + v*v > 1.0) continue;      // stay inside the ellipse
                        const double rr = disk_r_hit + u*ha_r + v*hb_r;
                        ++total;
                        if (rr >= r_disk_in && rr <= r_disk_out) ++inside;
                    }
                out.coverage = (total > 0) ? double(inside)/double(total) : 1.0;
            }

            // If the pixel is only partly covered, the rest of it sees whatever
            // lies beyond, so the ray has to be continued past the disk. Without
            // this the uncovered fraction would composite against black and the
            // rim would darken instead of blending. Only boundary pixels pay for
            // it -- 1.2% of the frame in the measurement above.
            if (out.coverage < 1.0 - 1e-6) {
                BundleState cont = bs;
                double h = kt::palette_max(step_used, 1e-8);
                for (int j = 0; j < max_iter; ++j) {
                    const double r_prev = cont.geo.r;
                    int rej = 0;
                    while (true) {
                        if (bundle_adaptive(g, cont, h, tol)) break;
                        if (!kt::RayCamera::finite_value(h) || ++rej > 64) break;
                    }
                    if (cont.geo.r <= rh_cut) break;               // swallowed
                    if (cont.geo.r >= r_escape || r_prev >= r_escape) {
                        out.behind_escaped = true;
                        sky_direction(g, cont.geo, out.behind_theta, out.behind_phi);
                        // The uncovered part of the pixel looks at the sky, so it
                        // needs the sky footprint as much as a fully escaping
                        // ray does; without it the background behind the rim was
                        // the only thing left point-sampled.
                        sky_footprint(g, cont.geo, cont.W, cont.dpt, cont.dpphi, dang,
                                      out.sky_dth_a, out.sky_dph_a,
                                      out.sky_dth_b, out.sky_dph_b);
                        break;
                    }
                    if (!kt::RayCamera::finite_value(cont.geo.r)) break;
                }
            }
            return out;
        }
        if (best_event == StepEvent::HORIZON) {
            BundleResult h{};
            h.horizon = true;
            return h;
        }
        if (best_event == StepEvent::ESCAPE) {
            double th_esc, ph_esc;
            sky_direction(g, bs.geo, th_esc, ph_esc);
            BundleResult out{false, r_escape, 1.0, 1.0, th_esc, ph_esc};
            // The background is an equirectangular bitmap, i.e. a resolved
            // texture, so what it needs from the beam is a resampling footprint
            // -- A.3.1's treatment of extended structures. The magnification
            // factor in the same appendix is for unresolved point stars, which
            // this renderer does not have.
            sky_footprint(g, bs.geo, bs.W, bs.dpt, bs.dpphi, dang,
                          out.sky_dth_a, out.sky_dph_a,
                          out.sky_dth_b, out.sky_dph_b);
            return out;
        }
        crossings.advance(equator_side(bs.geo.theta));
    }
    // Step cap: an escape where the ray is, as trace_single does.
    return {false, bs.geo.r, 1.0, 1.0, bs.geo.theta, bs.geo.phi};
}

// One pixel's bundle. Through the axis (L_z = 0) or just beside it the azimuth
// deviation is lost: dphi/dL_z diverges at the pole, though the footprint is
// regular there. Against finite differences in KS the area is off by e^1.5 at
// 0.01 pixels from L_z = 0, by 12% at 0.03, and right (4%, as elsewhere) from
// 0.1. Such a pixel keeps its own centre and takes the footprint of a bundle a
// tenth of a pixel aside.
static KT_RAY_INLINE BundleResult trace_bundle_core(int px, int py, double observer_ut, double horizon, double sense,
                                  const kt::RayCamera& cam,
                                  const kt::MetricMath& g,
                                  double r_disk_in,
                                  double r_disk_out,
                                  double r_escape,
                                  int max_steps = 500000,
                                  double step_init = 1.0,
                                  double tol = 1e-7,
                                  double pixel_offset_x = 0.0,
                                  double pixel_offset_y = 0.0,
                                  const DiskTransparency& transp = DiskTransparency{}) {
    BundleResult out = trace_bundle_at(px, py, observer_ut, horizon, sense, cam, g,
        r_disk_in, r_disk_out, r_escape, max_steps, step_init, tol,
        pixel_offset_x, pixel_offset_y, transp);
    const GeodesicState ray = cam.pixel_ray(px, py, g, pixel_offset_x, pixel_offset_y);
    const double pixel = cam.fov_h / (cam.width > 1 ? cam.width - 1 : 1);
    if (out.horizon || ::fabs(ray.pphi) >= 0.05 * pixel * ::fabs(ray.pt) * cam.r_obs) return out;
    const BundleResult aside = trace_bundle_at(px, py, observer_ut, horizon, sense, cam, g,
        r_disk_in, r_disk_out, r_escape, max_steps, step_init, tol,
        pixel_offset_x + (ray.pphi > 0.0 ? -0.1 : 0.1), pixel_offset_y, transp);
    if (aside.horizon || aside.disk_hit != out.disk_hit || aside.ring_order != out.ring_order) return out;
    out.magnif = aside.magnif;
    out.fp_dr_a = aside.fp_dr_a;       out.fp_dphi_a = aside.fp_dphi_a;
    out.fp_dr_b = aside.fp_dr_b;       out.fp_dphi_b = aside.fp_dphi_b;
    out.sky_dth_a = aside.sky_dth_a;   out.sky_dph_a = aside.sky_dph_a;
    out.sky_dth_b = aside.sky_dth_b;   out.sky_dph_b = aside.sky_dph_b;
    out.coverage = aside.coverage;
    out.behind_escaped = aside.behind_escaped;
    out.behind_theta = aside.behind_theta;
    out.behind_phi = aside.behind_phi;
    return out;
}

static BundleResult trace_bundle(int px, int py,
                                  const Camera& cam,
                                  const KNdSMetric& g,
                                  double r_disk_in,
                                  double r_disk_out,
                                  double r_escape,
                                  int max_steps = 500000,
                                  double step_init = 1.0,
                                  double tol = 1e-7,
                                  double pixel_offset_x = 0.0,
                                  double pixel_offset_y = 0.0,
                                  const DiskTransparency& transp = DiskTransparency{}) {
    return trace_bundle_core(px, py, g.static_observer_ut(cam.r_obs, cam.theta_obs),
        g.r_horizon(), g.orbit_sign(), cam.ray_camera(), {g.M,g.a,g.Q,g.Lambda},
        r_disk_in, r_disk_out, r_escape, max_steps, step_init, tol,
        pixel_offset_x, pixel_offset_y, transp);
}
