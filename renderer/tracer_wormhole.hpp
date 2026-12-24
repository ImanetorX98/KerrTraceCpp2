#pragma once
// DNEG wormhole tracer.
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.

#include "frame.hpp"
#include "trace_types.hpp"

// ── Wormhole (DNEG) single-ray tracer ────────────────────────
// Returns outcome ESCAPED (Universe A, ℓ>0), ESCAPED_B (Universe B, ℓ<0).
template<class Layers>
static KT_RAY_INLINE TraceResult trace_wormhole_path(
    WormholeState s, const DnegParams& dp,
    double escape_radius,
    const IntegratorControls& ctl, Layers& layers)
{
#ifdef KT_USE_KOKKOS
    using Kokkos::isfinite;
#else
    using std::isfinite;
#endif
    double h = ctl.step_init > 1e-10 ? ctl.step_init : 1e-10;
    const int max_steps = ctl.max_steps > 0 ? ctl.max_steps : 500000;
    const auto initial = s;
    double tolerance = ctl.tol;
    if (dp.teo && (dp.spherical || dp.spin == 0) && s.l*s.p_l < 0 && s.E < 0) {
        // For N=K=1 the angular momentum norm is conserved. Locate
        // the radial barrier on the incident leg, not beyond the camera.
        const double xi = s.L/(s.E*dp.rho);
        const double st = ::sin(s.theta);
        const double q = ::sqrt(s.p_theta*s.p_theta + s.L*s.L/::fmax(1e-20,st*st))
                         /(-s.E*dp.rho);
        const double u = ::fmax(1., ::cbrt(-4*dp.spin*xi));
        const double barrier = u-2*dp.spin*xi/(u*u);
        if (::fabs(q-barrier) < 0.005*barrier && teo_profile(s.l,dp.rho).r >= u*dp.rho)
            tolerance = ::fmin(tolerance,1e-11);
    }
    for (int it = 0; it < max_steps; ++it) {
        // Near a critical curve loose RK4 steps can trap a ray spuriously.
        // Restart once within the same budget, never from the drifted orbit.
        if (dp.teo && it == 1024 && max_steps >= 4096 && tolerance > 1e-8
            && ::fabs(s.l) < 40*dp.rho) {
            layers.reset();
            s = initial;
            h = ::fmin(1.0, ::fmax(1e-10, ctl.step_init));
            tolerance = 1e-11;
        }
        const WormholeState s_prev = s;
        // Land close to the sky sphere instead of interpolating over a long arc.
        if (dp.teo && h > 50.0 && s.l*s.p_l > 0) {
            const double remaining = escape_radius - ::fabs(s.l);
            if (remaining > 0)
                h = ::fmin(h, ::fmax(1e-10, 1.00001*remaining/::fabs(s.p_l)));
        }
        int rejects = 0;
        double accepted=h;
        while (!rk4_adaptive_wormhole(dp, s, h, tolerance)) {
            accepted=h;
            if (!isfinite(h) || ++rejects > 64)
                return {Outcome::NUMERICAL_FAILURE, ::fabs(s_prev.l), 0.0};
        }

        if (!isfinite(s.l) || !isfinite(s.theta) || !isfinite(s.phi))
            return {Outcome::NUMERICAL_FAILURE, ::fabs(s_prev.l), 0.0};

        if (layers.cross(s_prev,s,accepted,dp))
            return {Outcome::DISK_HIT, ::fabs(s.l), 1.0};
        const double abs_prev = s_prev.l >= 0 ? s_prev.l : -s_prev.l;
        const double abs_now  = s.l      >= 0 ? s.l      : -s.l;
        if (abs_prev < escape_radius && abs_now >= escape_radius) {
            // interpolate crossing point
            const double denom = abs_now - abs_prev;
            const double alpha = (denom > 1e-12) ? (escape_radius - abs_prev) / denom : 1.0;
            const double th_esc = s_prev.theta + alpha * (s.theta - s_prev.theta);
            // Stars of B are at rest in B's own frame.
            const bool in_b = dp.drag && s.l < 0;
            const double ph0 = in_b ? s_prev.phi_b : s_prev.phi, ph1 = in_b ? s.phi_b : s.phi;
            double ph_esc = ph0 + alpha * (ph1 - ph0);
            // wrap phi to [0, 2π)
            ph_esc = ::fmod(ph_esc, 2.0*M_PI);
            if (ph_esc < 0.0) ph_esc += 2.0*M_PI;
            Outcome out = (s.l >= 0.0) ? Outcome::ESCAPED : Outcome::ESCAPED_B;
            return {out, abs_now, 1.0, 0.0, th_esc, ph_esc};
        }
    }
    return {Outcome::MAX_STEPS_REACHED, ::fabs(s.l), 0.0};
}

struct WormholeVacuum {
    KT_RAY_INLINE void reset() {}
    KT_RAY_INLINE bool cross(const WormholeState&,const WormholeState&,double,const DnegParams&) {
        return false;
    }
};

static KT_RAY_INLINE TraceResult trace_single_wormhole(
    WormholeState s, const DnegParams& dp, double escape_radius,
    const IntegratorControls& ctl = IntegratorControls{}) {
    WormholeVacuum vacuum;
    return trace_wormhole_path(s,dp,escape_radius,ctl,vacuum);
}
