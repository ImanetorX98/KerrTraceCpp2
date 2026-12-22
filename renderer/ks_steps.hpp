#pragma once
#include "ks_events.hpp"
#include "rk4.hpp"
#include "rk4_adaptive.hpp"
#include "dopri5.hpp"

namespace kt {
KT_RAY_INLINE void geodesic_rhs_ks(const MetricMath& g, const KSState& s,
                            double& dX, double& dY, double& dZ,
                            double& dpX, double& dpY, double& dpZ) {
    const kt::KsHamiltonian H{{g.M, g.a, g.Q, g.Lambda}, {s.pT, s.pX, s.pY, s.pZ}, KS_INGOING};
    H.rhs(s.X, s.Y, s.Z, dX, dY, dZ, dpX, dpY, dpZ);
}

KT_RAY_INLINE void ks_sky_direction(const MetricMath& g, const KSState& s,
                             double& theta_sky, double& phi_sky) {
    double dX, dY, dZ, dpX, dpY, dpZ;
    geodesic_rhs_ks(g, s, dX, dY, dZ, dpX, dpY, dpZ);
    theta_sky = ::atan2(::sqrt(dX*dX + dY*dY), dZ);
    phi_sky   = ::atan2(dY, dX);
}

KT_RAY_INLINE void rk4_step_ks(const MetricMath& g, KSState& s, double dlam) {
    double y[] = {s.X, s.Y, s.Z, s.pX, s.pY, s.pZ};
    kt::rk4_advance(y, dlam, [&](const double* x, double* k) {
        const KSState stage{x[0], x[1], x[2], x[3], x[4], x[5], s.pT};
        geodesic_rhs_ks(g, stage, k[0], k[1], k[2], k[3], k[4], k[5]);
    });
    s.X = y[0];
    s.Y = y[1];
    s.Z = y[2];
    s.pX = y[3];
    s.pY = y[4];
    s.pZ = y[5];
}

struct KSRate {
    double v[6] = {};
    bool valid = false;
};

KT_RAY_INLINE void eval_rhs(const MetricMath& g, const KSState& s, KSRate& k) {
    geodesic_rhs_ks(g, s, k.v[0], k.v[1], k.v[2], k.v[3], k.v[4], k.v[5]);
    k.valid = true;
    for (double value : k.v) k.valid = k.valid && RayCamera::finite_value(value);
}

KT_RAY_INLINE KSState advance(KSState s, double h, const KSRate* k, const double* w, int n) {
    for (int i = 0; i < n; ++i) {
        const double scale = h*w[i];
        s.X  += scale*k[i].v[0];
        s.Y  += scale*k[i].v[1];
        s.Z  += scale*k[i].v[2];
        s.pX += scale*k[i].v[3];
        s.pY += scale*k[i].v[4];
        s.pZ += scale*k[i].v[5];
    }
    return s; // pT is conserved.
}

KT_RAY_INLINE bool rk4_adaptive_ks(const MetricMath& g, KSState& s, double& dlam, double tol = 1e-7) {
    return kt::rk4_doubling<kt::StepPolicy::Affine>(s, dlam, tol,
        [&](KSState& x, double dt) {
            rk4_step_ks(g, x, dt);
            return true;
        },
        [&](const KSState& sA, const KSState& sB) {
            return ::sqrt(
                (sA.X  - sB.X)  * (sA.X  - sB.X)  +
                (sA.Y  - sB.Y)  * (sA.Y  - sB.Y)  +
                (sA.Z  - sB.Z)  * (sA.Z  - sB.Z)  +
                (sA.pX - sB.pX) * (sA.pX - sB.pX) +
                (sA.pY - sB.pY) * (sA.pY - sB.pY) +
                (sA.pZ - sB.pZ) * (sA.pZ - sB.pZ));
        });
}

} // namespace kt
