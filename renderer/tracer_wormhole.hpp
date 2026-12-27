#pragma once
// DNEG wormhole tracer.
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.

#include "dneg_ray.hpp"
#include "frame.hpp"
#include "trace_types.hpp"

// ── DNEG: three equations, DOP853 ────────────────────────────
// No cap on the step: far from the throat a few cover the way to the sky sphere.
template<class Layers>
static KT_RAY_INLINE TraceResult trace_dneg_path(
    const WormholeState& start, const DnegParams& dp, double escape_radius,
    const IntegratorControls& ctl, Layers& layers)
{
#ifdef KT_USE_KOKKOS
    using Kokkos::isfinite;
#else
    using std::isfinite;
#endif
    const DnegRay ray(start,dp);
    DnegStep step{ray,0,{start.l,start.p_l,0,0,0},{},{},{},false};
    double h = ::fmax(1e-10,ctl.step_init);
    const int max_steps = ctl.max_steps > 0 ? ctl.max_steps : 500000;
    // Far away only the direction matters: l may err in proportion to itself.
    const auto scale = [&](int i, double a, double b) {
        return ctl.tol*(i==0 ? ::fmax(1.,::fmin(::fabs(a),::fabs(b))) : 1.);
    };
    ray(step.from,step.k[0]);
    WormholeState before = start;
    if (!dp.drag) before.phi_b = start.phi;
    int rejects = 0;
    for (int it = 0; it < max_steps;) {
        const double err = kt::dop853_try(step.from,h,step.k,step.to,ray,scale);
        if (!isfinite(err) || (err >= 1 && h > 1e-10)) {
            if (++rejects > 64) return {Outcome::NUMERICAL_FAILURE, ::fabs(step.from[0]), 0.0};
            h = ::fmax(1e-10,h*(isfinite(err) ? ::fmax(0.2,0.9*::pow(err,-0.125)) : 0.2));
            continue;
        }
        rejects = 0;
        ++it;
        step.h = h;
        step.built = false;

        if (layers.active()) {
            // The ray meets a disk's plane about every half turn: look in pieces
            // of less than a radian, so that no two crossings hide each other.
            const int pieces = 1+int(::fmin(1e6,step.to[2]-step.from[2]));
            for (int i=0;i<pieces;++i) {
                const double a = double(i)/pieces, b = double(i+1)/pieces;
                const WormholeState after = i+1==pieces ? ray.state(step.to) : step.state(b);
                if (layers.cross(step,before,a,after,b,dp))
                    return {Outcome::DISK_HIT, ::fabs(after.l), 1.0};
                before = after;
            }
        }
        if (::fabs(step.from[0]) < escape_radius && ::fabs(step.to[0]) >= escape_radius) {
            const auto beyond = [&](const WormholeState& s) { return ::fabs(s.l)/escape_radius-1; };
            const double s = step.root(0,::fabs(step.from[0])/escape_radius-1,
                                       1,::fabs(step.to[0])/escape_radius-1,beyond);
            const WormholeState sky = step.state(s);
            // Stars of B are at rest in B's own frame.
            double phi = ::fmod(sky.l < 0 ? sky.phi_b : sky.phi, 2.0*M_PI);
            if (phi < 0.0) phi += 2.0*M_PI;
            return {sky.l < 0 ? Outcome::ESCAPED_B : Outcome::ESCAPED,
                    ::fabs(sky.l), 1.0, 0.0, sky.theta, phi};
        }
        for (int j=0;j<DnegRay::size;++j) {
            step.from[j] = step.to[j];
            step.k[0][j] = step.k[12][j];
        }
        h *= err > 0 ? ::fmin(6.,0.9*::pow(err,-0.125)) : 6.;
    }
    return {Outcome::MAX_STEPS_REACHED, ::fabs(step.from[0]), 0.0};
}

// ── Teo single-ray tracer, RK4 with step doubling ────────────
template<class Layers>
static KT_RAY_INLINE TraceResult trace_teo_path(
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
    if ((dp.spherical || dp.spin == 0) && s.l*s.p_l < 0 && s.E < 0) {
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
        if (it == 1024 && max_steps >= 4096 && tolerance > 1e-8
            && ::fabs(s.l) < 40*dp.rho) {
            layers.reset();
            s = initial;
            h = ::fmin(1.0, ::fmax(1e-10, ctl.step_init));
            tolerance = 1e-11;
        }
        const WormholeState s_prev = s;
        // Land close to the sky sphere instead of interpolating over a long arc.
        if (h > 50.0 && s.l*s.p_l > 0) {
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
            double ph_esc = s_prev.phi + alpha * (s.phi - s_prev.phi);
            // wrap phi to [0, 2π)
            ph_esc = ::fmod(ph_esc, 2.0*M_PI);
            if (ph_esc < 0.0) ph_esc += 2.0*M_PI;
            Outcome out = (s.l >= 0.0) ? Outcome::ESCAPED : Outcome::ESCAPED_B;
            return {out, abs_now, 1.0, 0.0, th_esc, ph_esc};
        }
    }
    return {Outcome::MAX_STEPS_REACHED, ::fabs(s.l), 0.0};
}

// Returns ESCAPED (universe A, l > 0) or ESCAPED_B (universe B, l < 0).
template<class Layers>
static KT_RAY_INLINE TraceResult trace_wormhole_path(
    const WormholeState& s, const DnegParams& dp, double escape_radius,
    const IntegratorControls& ctl, Layers& layers)
{
    return dp.teo ? trace_teo_path(s,dp,escape_radius,ctl,layers)
                  : trace_dneg_path(s,dp,escape_radius,ctl,layers);
}

struct WormholeVacuum {
    KT_RAY_INLINE void reset() {}
    KT_RAY_INLINE bool active() const { return false; }
    KT_RAY_INLINE bool cross(DnegStep&,const WormholeState&,double,const WormholeState&,double,const DnegParams&) {
        return false;
    }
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
