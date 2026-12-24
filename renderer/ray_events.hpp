#pragma once
#include "ray_inline.hpp"
#include <cmath>

// ── Event interpolation helpers (Hermite + bisection) ────────
// For robust crossing localization inside an accepted integrator step.
KT_RAY_INLINE double clamp01(double x) {
    if (x < 0.0) return 0.0;
    if (x > 1.0) return 1.0;
    return x;
}

KT_RAY_INLINE double hermite_interp_scalar(double y0, double y1,
                                    double dy0, double dy1,
                                    double h, double alpha) {
    alpha = clamp01(alpha);
    const double a2 = alpha * alpha;
    const double a3 = a2 * alpha;
    const double h00 =  2.0*a3 - 3.0*a2 + 1.0;
    const double h10 =        a3 - 2.0*a2 + alpha;
    const double h01 = -2.0*a3 + 3.0*a2;
    const double h11 =        a3 -       a2;
    return h00*y0 + h10*(h*dy0) + h01*y1 + h11*(h*dy1);
}

KT_RAY_INLINE bool sign_change(double f0, double f1) {
    return ((f0 <= 0.0 && f1 >= 0.0) || (f0 >= 0.0 && f1 <= 0.0));
}

// A ray with L_z = 0 goes through the axis, and its BL theta leaves [0, pi]
// instead of turning back: past a pole the disk is at pi/2 + k pi, not pi/2, and
// for odd k the azimuth is pi away from phi. Any other ray stays inside, where
// both functions below return exactly pi/2, 0 and theta - pi/2.
struct EquatorPlane {
    double theta;
    double phi_shift;
};

// The equatorial plane nearest to a step from theta0 to theta1.
KT_RAY_INLINE EquatorPlane nearest_equator(double theta0, double theta1) {
    constexpr double pi = 3.14159265358979323846;
    const double k = ::floor(0.5 * (theta0 + theta1) / pi);
    if (k == 0.0) return {0.5 * pi, 0.0};
    return {(k + 0.5) * pi, ::fmod(k, 2.0) == 0.0 ? 0.0 : pi};
}

// Signed distance from the equatorial plane, theta first brought into [0, pi].
KT_RAY_INLINE double equator_side(double theta) {
    constexpr double pi = 3.14159265358979323846;
    if (theta < 0.0 || theta > pi) {
        theta = ::fmod(::fabs(theta), 2.0 * pi);
        if (theta > pi) theta = 2.0 * pi - theta;
    }
    return theta - 0.5 * pi;
}

// Completed crossings of the equatorial plane along a ray, for the ring order of
// a disk hit (the n-th image comes from the (n+1)-th crossing, Gralla, Lupsasca
// & Marrone 2020). q is the signed distance from the plane (theta - pi/2, or Z
// in Kerr-Schild). A crossing counts once, when the side changes: a step that
// ends exactly on the plane and the one leaving it are one crossing, and a ray
// that starts on the plane takes the side it first moves to. A step that
// touches the plane and comes back to the same side is not a crossing.
struct EquatorCrossings {
    int count = 0;
    int side = 0;   // +1 / -1: side last seen off the plane; 0 until then
    KT_RAY_INLINE explicit EquatorCrossings(double q0) { advance(q0); }
    KT_RAY_INLINE void advance(double q) {
        const int s = (q > 0.0) - (q < 0.0);
        if (s == 0) return;
        if (side != 0 && s != side) ++count;
        side = s;
    }
};

KT_RAY_INLINE double refine_event_alpha_hermite(double y0, double y1,
                                         double dy0, double dy1,
                                         double h, double target,
                                         int iterations = 8) {
    const double f0 = y0 - target;
    const double f1 = y1 - target;
    double alpha = ::fabs(f0) / (::fabs(f0) + ::fabs(f1) + 1e-12);
    alpha = clamp01(alpha);

    if (!sign_change(f0, f1)) return alpha;

    double lo = 0.0;
    double hi = 1.0;
    for (int i = 0; i < iterations; ++i) {
        const double mid = 0.5 * (lo + hi);
        const double y_mid = hermite_interp_scalar(y0, y1, dy0, dy1, h, mid);
        const double f_mid = y_mid - target;
        if (sign_change(f0, f_mid)) hi = mid;
        else lo = mid;
    }
    return 0.5 * (lo + hi);
}

// Find the first root in [0,1] by scanning Hermite-interpolated sub-intervals.
// This is more robust than a pure endpoint sign check when multiple crossings
// occur inside one accepted integration step.
KT_RAY_INLINE bool first_event_alpha_hermite(double y0, double y1,
                                      double dy0, double dy1,
                                      double h, double target,
                                      double& alpha_out,
                                      int bins = 8,
                                      int iterations = 8) {
    bins = bins < 2 ? 2 : bins;
    const double f_eps = 1e-12;
    auto f = [&](double a) {
        return hermite_interp_scalar(y0, y1, dy0, dy1, h, a) - target;
    };

    double a0 = 0.0;
    double f0 = y0 - target;
    if (::fabs(f0) <= f_eps) {
        alpha_out = 0.0;
        return true;
    }

    for (int i = 1; i <= bins; ++i) {
        const double a1 = double(i) / double(bins);
        const double f1 = (i == bins) ? (y1 - target) : f(a1);
        if (::fabs(f1) <= f_eps) {
            alpha_out = a1;
            return true;
        }
        if (sign_change(f0, f1)) {
            double lo = a0;
            double hi = a1;
            for (int k = 0; k < iterations; ++k) {
                const double mid = 0.5 * (lo + hi);
                const double fm = f(mid);
                if (sign_change(f0, fm)) hi = mid;
                else lo = mid;
            }
            alpha_out = 0.5 * (lo + hi);
            return true;
        }
        a0 = a1;
        f0 = f1;
    }
    return false;
}
