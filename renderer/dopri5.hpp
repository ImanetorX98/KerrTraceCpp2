#pragma once
#include "ray_inline.hpp"
#include <cmath>

// Shared Dormand-Prince tableau. Each chart supplies its own rate and norm.
template<class Metric, class State, class Rate>
KT_RAY_INLINE bool dopri5_step(const Metric& g, State& s, double& h,
                        Rate& k1_fsal, double tol) {
#ifdef KT_USE_KOKKOS
    const auto finite_stage = [](double x) { return Kokkos::isfinite(x); };
#else
    const auto finite_stage = [](double x) { return std::isfinite(x); };
#endif
    // k1: reuse FSAL from previous step if valid
    Rate k1;
    if (k1_fsal.valid) {
        k1 = k1_fsal;
    } else {
        eval_rhs(g, s, k1);
    }

    // ── Stage evaluations ─────────────────���────────────────
    // k2
    // Named array rather than a compound literal: (const double[]){...} is a C99
    // construct that Clang accepts as an extension but GCC rejects in C++ with
    // "taking address of temporary array", which is why the Linux CI job has
    // never built. Matches the style of the stages below.
    const double a2[] = {1.0/5.0};
    const State s2 = advance(s, h, &k1, a2, 1);
    Rate k2; eval_rhs(g, s2, k2);

    // k3
    const double a3[] = {3.0/40.0, 9.0/40.0};
    const Rate ks3[] = {k1, k2};
    const State s3 = advance(s, h, ks3, a3, 2);
    Rate k3; eval_rhs(g, s3, k3);

    // k4
    const double a4[] = {44.0/45.0, -56.0/15.0, 32.0/9.0};
    const Rate ks4[] = {k1, k2, k3};
    const State s4 = advance(s, h, ks4, a4, 3);
    Rate k4; eval_rhs(g, s4, k4);

    // k5
    const double a5[] = {19372.0/6561.0, -25360.0/2187.0,
                          64448.0/6561.0,   -212.0/729.0};
    const Rate ks5[] = {k1, k2, k3, k4};
    const State s5 = advance(s, h, ks5, a5, 4);
    Rate k5; eval_rhs(g, s5, k5);

    // k6
    const double a6[] = {9017.0/3168.0, -355.0/33.0,
                          46732.0/5247.0,    49.0/176.0, -5103.0/18656.0};
    const Rate ks6[] = {k1, k2, k3, k4, k5};
    const State s6 = advance(s, h, ks6, a6, 5);
    Rate k6; eval_rhs(g, s6, k6);

    // ── 5th-order solution  y5  (= FSAL k7 base) ──────────
    const double b5[] = {35.0/384.0,   0.0,  500.0/1113.0,
                          125.0/192.0, -2187.0/6784.0, 11.0/84.0};
    const Rate  ks_b5[] = {k1, k2, k3, k4, k5, k6};
    const State y5 = advance(s, h, ks_b5, b5, 6);

    // FSAL: k7 = f(y5)
    Rate k7; eval_rhs(g, y5, k7);

    // ── 4th-order solution  y4 ────────────────────────────
    const double b4[] = {5179.0/57600.0,   0.0,   7571.0/16695.0,
                          393.0/640.0, -92097.0/339200.0,
                          187.0/2100.0,   1.0/40.0};
    const Rate ks_b4[] = {k1, k2, k3, k4, k5, k6, k7};
    const State y4 = advance(s, h, ks_b4, b4, 7);

    // ── Error: ||y5 − y4||  (mixed absolute/relative) ─────
    const double err = dopri_error(s, y5, y4, tol);

    if (!finite_stage(err)) {
        h = (finite_stage(h) && h > 1e-10) ? h * 0.5 : 1e-6;
        if (h < 1e-10) h = 1e-10;
        k1_fsal.valid = false;
        return false;
    }

    const bool accepted = (err <= 1.0 || h < 1e-10);

    if (accepted) {
        s        = y5;          // accept 5th-order result
        k1_fsal  = k7;          // FSAL carry-over
        // PI controller step growth (Hairer §II.4)
        const double fac = (err > 1e-12)
                           ? 0.9 * ::pow(1.0/err, 0.2)
                           : 4.0;
        double hnew = h * fac;
        if (!finite_stage(hnew)) hnew = h;
        if (hnew > 100.0) hnew = 100.0;
        if (hnew < 1e-10) hnew = 1e-10;
        h = hnew;
    } else {
        // Reject; shrink and do NOT advance state
        double hnew = h * 0.9 * ::pow(1.0/err, 0.25);
        if (!finite_stage(hnew)) hnew = h * 0.5;
        h = ::fmax(hnew, 1e-10);
        k1_fsal = k1; // rejected step leaves the starting state unchanged
    }
    return accepted;
}
