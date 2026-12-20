#pragma once
#include "rk4.hpp"
#include "rk4_adaptive.hpp"

// Preserve std::max's NaN behaviour: invalid stages must be rejected.
static KT_RAY_INLINE double sep_floor(double x, double lower) {
    return x < lower ? lower : x;
}

static KT_RAY_INLINE bool sep_finite(double x) {
#ifdef KT_USE_KOKKOS
    return Kokkos::isfinite(x);
#else
    return std::isfinite(x);
#endif
}

struct SeparableKerrConsts {
    double M, a;
    double E;   // E = -p_t
    double Lz;  // p_phi
    double Qc;  // Carter constant
};

struct SeparableState {
    double r, theta, phi;
    double ur, uth;   // dr/dtau, dtheta/dtau
};

static KT_RAY_INLINE double kerr_sep_delta(const SeparableKerrConsts& c, double r) {
    return r*r - 2.0*c.M*r + c.a*c.a;
}

struct SeparableRate { double r, theta, phi, ur, uth; };

static KT_RAY_INLINE bool kerr_sep_rhs(const SeparableKerrConsts& c, const SeparableState& s,
                         SeparableRate& d) {
    const double st = sep_floor(::sin(s.theta), 1e-7);
    const double ct = ::cos(s.theta);
    const double delta = kerr_sep_delta(c, s.r);
    const double P = c.E*(s.r*s.r + c.a*c.a) - c.a*c.Lz;
    const double K = c.Qc + (c.Lz - c.a*c.E)*(c.Lz - c.a*c.E);

    d.r     = s.ur;
    d.theta = s.uth;
    d.phi   = c.Lz/(st*st) + c.a*(P/sep_floor(delta, 1e-14) - c.E);
    d.ur    = 2.0*c.E*s.r*P - (s.r - c.M)*K;                               // R'/2
    d.uth   = c.Lz*c.Lz*ct/(st*st*st) - c.a*c.a*c.E*c.E*st*ct;             // Theta'/2
    return sep_finite(d.phi) && sep_finite(d.ur) && sep_finite(d.uth);
}

static KT_RAY_INLINE bool rk4_step_separable_kerr(const SeparableKerrConsts& c, SeparableState& s, double h) {
    double y[] = {s.r, s.theta, s.phi, s.ur, s.uth};
    const bool accepted = kt::rk4_advance(y, h, [&](const double* x, double* k) {
        SeparableRate d;
        if (!kerr_sep_rhs(c, {x[0], x[1], x[2], x[3], x[4]}, d)) return false;
        k[0] = d.r;
        k[1] = d.theta;
        k[2] = d.phi;
        k[3] = d.ur;
        k[4] = d.uth;
        return true;
    });
    if (!accepted) return false;
    s = {y[0], y[1], y[2], y[3], y[4]};
    return sep_finite(s.r) && sep_finite(s.theta) && sep_finite(s.phi)
        && sep_finite(s.ur) && sep_finite(s.uth);
}

// Step doubling; h is a Mino-time step.
static KT_RAY_INLINE bool rk4_adaptive_separable_kerr(const SeparableKerrConsts& c, SeparableState& s,
                                        double& h, double tol = 1e-8) {
    return kt::rk4_doubling<kt::StepPolicy::Mino>(s, h, tol,
        [&](SeparableState& x, double dt) {
            return rk4_step_separable_kerr(c, x, dt);
        },
        [&](const SeparableState& sA, const SeparableState& sB) {
            // Same phase-space norm as the BL integrator: p_r = ur/Delta, p_theta = uth.
            const double delta = sep_floor(::fabs(kerr_sep_delta(c, sB.r)), 1e-14);
            const double dpr = (sA.ur - sB.ur) / delta;
            return ::sqrt(
                (sA.r     - sB.r)     * (sA.r     - sB.r) +
                (sA.theta - sB.theta) * (sA.theta - sB.theta) +
                (sA.phi   - sB.phi)   * (sA.phi   - sB.phi) +
                dpr * dpr +
                (sA.uth   - sB.uth)   * (sA.uth   - sB.uth)
            );
        });
}
