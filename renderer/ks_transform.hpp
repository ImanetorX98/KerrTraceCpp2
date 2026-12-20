#pragma once
#include "ks_spatial.hpp"
#include "ray_frame.hpp"

namespace kt {
struct Triple {
    double values[3];
    KT_RAY_INLINE double& operator[](int i) { return values[i]; }
    KT_RAY_INLINE double operator[](int i) const { return values[i]; }
};

struct KSState {
    double X, Y, Z;
    double pX, pY, pZ;
    double pT; // conserved (stationary metric)
};

static constexpr bool KS_INGOING = true;

KT_RAY_INLINE bool solve_3x3(const double A_in[3][3], const double b_in[3], double x[3]) {
    double A[3][4] = {
        {A_in[0][0], A_in[0][1], A_in[0][2], b_in[0]},
        {A_in[1][0], A_in[1][1], A_in[1][2], b_in[1]},
        {A_in[2][0], A_in[2][1], A_in[2][2], b_in[2]},
    };

    for (int col = 0; col < 3; ++col) {
        int piv = col;
        double best = ::fabs(A[piv][col]);
        for (int r = col + 1; r < 3; ++r) {
            const double v = ::fabs(A[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-14) return false;
        if (piv != col) {
            for (int k = col; k < 4; ++k) {
                const double tmp = A[col][k];
                A[col][k] = A[piv][k];
                A[piv][k] = tmp;
            }
        }

        const double inv = 1.0 / A[col][col];
        for (int k = col; k < 4; ++k) A[col][k] *= inv;
        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            const double f = A[r][col];
            for (int k = col; k < 4; ++k) A[r][k] -= f * A[col][k];
        }
    }

    x[0] = A[0][3];
    x[1] = A[1][3];
    x[2] = A[2][3];
    return true;
}

KT_RAY_INLINE void jacobian_bl_to_ks(double r, double theta, double phi, double a_spin, double J[3][3]) {
    const double er  = 1e-6 * (::fabs(r) + 1.0);
    const double eth = 1e-6;
    const double eph = 1e-6;

    auto f = [&](double rr, double tt, double pp) {
        double X, Y, Z;
        BL_to_KS_spatial(rr, tt, pp, a_spin, X, Y, Z);
        return Triple{X, Y, Z};
    };

    const auto xr_p = f(r + er, theta, phi);
    const auto xr_m = f(r - er, theta, phi);
    const auto xt_p = f(r, theta + eth, phi);
    const auto xt_m = f(r, theta - eth, phi);
    const auto xp_p = f(r, theta, phi + eph);
    const auto xp_m = f(r, theta, phi - eph);

    for (int i = 0; i < 3; ++i) {
        J[i][0] = (xr_p[i] - xr_m[i]) / (2.0 * er);   // d(X,Y,Z)/dr
        J[i][1] = (xt_p[i] - xt_m[i]) / (2.0 * eth);  // d(X,Y,Z)/dtheta
        J[i][2] = (xp_p[i] - xp_m[i]) / (2.0 * eph);  // d(X,Y,Z)/dphi
    }
}

// Ingoing Kerr-Schild is NOT a purely spatial relabelling of Boyer-Lindquist:
//
//     dT       = dt   + (2Mr - Q^2)/Delta_r dr
//     dphi_KS  = dphi + a/Delta_r          dr
//
// so both the BL time and the BL azimuth depend on the KS *spatial* coordinates
// through r(X,Y,Z). The chain rule for the covector therefore carries two extra
// terms along dr/dX^i:
//
//     p_{X^i} = [p_r - F' p_t - G' p_phi] dr/dX^i
//             + p_theta dtheta/dX^i + p_phi dphi_KS/dX^i ,
//     F' = (2Mr - Q^2)/Delta_r ,  G' = a/Delta_r ,
//
// which is the same 3x3 Jacobian as before applied to a corrected radial
// component. Passing the raw p_r instead put a spurious radial momentum into the
// KS ray: at r = 40M, a = 0, the missing F' p_t term is 5.3% of E, and the KS
// chart rendered the Schwarzschild shadow 4.88% too large (7.6289 deg against the
// analytic 7.2740 deg) while BL got it to 0.05%. The error was independent of the
// integrator tolerance, because it is in the initial data, not the integration.
// The azimuth of the Kerr-Schild chart is not the Boyer-Lindquist one either:
// dphi_KS = dphi + (a/Delta_r) dr integrates to
//
//     phi_KS = phi_BL + G(r),   G(r) = a/(r+ - r-) ln|(r - r+)/(r - r-)| ,
//
// with the extremal limit G(r) = -a/(r - M) when r+ = r-. BL_to_KS_spatial takes
// the KS azimuth (its embedding X = sin(theta)(r cos phi - a sin phi) is the
// standard Kerr-Schild one), so a BL azimuth must be twisted on the way in and
// untwisted on the way out. Without this the two charts disagreed on phi_disk by
// 0.155 rad at a = 0.998 -- zero at a = 0, growing with spin -- which rotated the
// procedural disk textures and the star field between charts. G vanishes at
// infinity, so the effect on an escaping ray is the camera-radius value alone.
KT_RAY_INLINE double ks_azimuth_twist(double r, double a_spin, double M, double Q) {
    if (::fabs(a_spin) < 1e-15) return 0.0;
    const double disc = M*M - a_spin*a_spin - Q*Q;
    if (disc <= 1e-14) {                      // extremal (and near-extremal) limit
        const double d = r - M;
        return (::fabs(d) > 1e-12) ? (-a_spin / d) : 0.0;
    }
    const double root = ::sqrt(disc);
    const double rp = M + root, rm = M - root;
    const double num = r - rp, den = r - rm;
    if (!(::fabs(num) > 1e-12) || !(::fabs(den) > 1e-12)) return 0.0;
    return a_spin / (rp - rm) * ::log(::fabs(num / den));
}

KT_RAY_INLINE double ks_radial_covector_shift(double r, double a_spin, double M, double Q,
                                       double pt, double pphi) {
    const double Delta = r*r - 2.0*M*r + a_spin*a_spin + Q*Q;
    if (!(::fabs(Delta) > 1e-14)) return 0.0;
    const double Fp = (2.0*M*r - Q*Q) / Delta;   // dT/dr   at fixed t
    const double Gp = a_spin / Delta;            // dphi_KS/dr at fixed phi_BL
    return -Fp*pt - Gp*pphi;
}

KT_RAY_INLINE bool bl_covector_to_ks(double r, double theta, double phi, double a_spin,
                              double pr, double ptheta, double pphi,
                              double& pX, double& pY, double& pZ) {
    double J[3][3];
    jacobian_bl_to_ks(r, theta, phi, a_spin, J);

    // p_q = J^T p_xyz
    double A[3][3];
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 3; ++i)
            A[j][i] = J[i][j];
    const double b[3] = {pr, ptheta, pphi};
    double x[3];
    if (!solve_3x3(A, b, x)) return false;
    pX = x[0]; pY = x[1]; pZ = x[2];
    return true;
}

KT_RAY_INLINE Triple ks_covector_to_bl(double r, double theta, double phi, double a_spin,
                                                double pX, double pY, double pZ) {
    double J[3][3];
    jacobian_bl_to_ks(r, theta, phi, a_spin, J);
    Triple pbl{};
    const double pxyz[3] = {pX, pY, pZ};
    // p_q = J^T p_xyz
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 3; ++i)
            pbl[j] += J[i][j] * pxyz[i];
    return pbl;
}

KT_RAY_INLINE bool init_ks_state(const GeodesicState& s_bl, const MetricMath& g, KSState& s_ks) {
    if (::fabs(g.Lambda) > 1e-15) return false;

    const double phi_ks = s_bl.phi + ks_azimuth_twist(s_bl.r, g.a, g.M, g.Q);
    BL_to_KS_spatial(s_bl.r, s_bl.theta, phi_ks, g.a, s_ks.X, s_ks.Y, s_ks.Z);
    const double pr_ks = s_bl.pr + ks_radial_covector_shift(s_bl.r, g.a, g.M, g.Q,
                                                            s_bl.pt, s_bl.pphi);
    // The Jacobian is d(X,Y,Z)/d(r,theta,phi_KS), so it is evaluated at the KS
    // azimuth; the twist between the two azimuths is already carried by the
    // -G' p_phi term inside ks_radial_covector_shift.
    if (!bl_covector_to_ks(s_bl.r, s_bl.theta, phi_ks, g.a,
                           pr_ks, s_bl.ptheta, s_bl.pphi,
                           s_ks.pX, s_ks.pY, s_ks.pZ)) {
        return false;
    }

    double gUU[4][4];
    g.contravariant_KS(0.0, s_ks.X, s_ks.Y, s_ks.Z, KS_INGOING, gUU);
    const double A = gUU[0][0];
    const double B = 2.0 * (gUU[0][1] * s_ks.pX + gUU[0][2] * s_ks.pY + gUU[0][3] * s_ks.pZ);
    const double C =
        gUU[1][1] * s_ks.pX * s_ks.pX + gUU[2][2] * s_ks.pY * s_ks.pY + gUU[3][3] * s_ks.pZ * s_ks.pZ +
        2.0 * gUU[1][2] * s_ks.pX * s_ks.pY + 2.0 * gUU[1][3] * s_ks.pX * s_ks.pZ + 2.0 * gUU[2][3] * s_ks.pY * s_ks.pZ;
    const double disc = B * B - 4.0 * A * C;
    if (disc < 0.0 || ::fabs(A) < 1e-15) return false;

    const double sq = ::sqrt(disc);
    const double pT1 = (-B - sq) / (2.0 * A);
    const double pT2 = (-B + sq) / (2.0 * A);
    s_ks.pT = (pT1 < 0.0) ? pT1 : pT2;
    if (s_ks.pT > 0.0) s_ks.pT = ::fmin(pT1, pT2);
    return RayCamera::finite_value(s_ks.pT);
}

KT_RAY_INLINE double dopri_error(const KSState& s, const KSState& a, const KSState& b, double tol) {
    const double ref[] = {s.X, s.Y, s.Z, s.pX, s.pY, s.pZ};
    const double diff[] = {a.X-b.X, a.Y-b.Y, a.Z-b.Z, a.pX-b.pX, a.pY-b.pY, a.pZ-b.pZ};
    double sum = 0;
    for (int i = 0; i < 6; ++i) {
        const double ratio = diff[i] / (tol * (1.0 + ::fabs(ref[i])));
        sum += ratio*ratio;
    }
    return ::sqrt(sum / 6.0);
}

} // namespace kt
