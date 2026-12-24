#pragma once
#include "separable_steps.hpp"
// Separable Kerr fast path (Q=0, Lambda=0).
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.

#include "tracer_bl.hpp"

// ── Separable Kerr fast path (Q=0, Lambda=0, BL chart) ──────
// Uses first integrals from Hamilton-Jacobi separation: R(r), Theta(theta) and
// the Carter constants. Integrated in Mino time tau (d lambda = Sigma d tau) in
// second-order form,
//   r'' = R'(r)/2,  theta'' = Theta'(theta)/2,  phi' = Lz/sin^2 + a(P/Delta - E),
// with r'^2 = R and theta'^2 = Theta as first integrals. The first-order form
// r' = +-sqrt(R) has r' = 0 as a solution at every turning point: a step into
// R < 0 left the ray frozen there until the step cap (audit A1).
static KT_RAY_INLINE bool init_separable_consts(const GeodesicState& s, const kt::MetricMath& g,
                                  SeparableKerrConsts& c) {
    if (::fabs(g.Q) > 1e-15 || ::fabs(g.Lambda) > 1e-15) return false;
    c.M  = g.M;
    c.a  = g.a;
    c.E  = -s.pt;
    c.Lz = s.pphi;
    if (!(sep_finite(c.E) && sep_finite(c.Lz) && c.E > 0.0)) return false;

    const double st  = ::sin(s.theta);
    const double ct  = ::cos(s.theta);
    const double st2 = sep_floor(st*st, 1e-14);
    c.Qc = s.ptheta*s.ptheta + ct*ct * (c.Lz*c.Lz/st2 - c.a*c.a*c.E*c.E);
    return sep_finite(c.Qc);
}

static KT_RAY_INLINE double kerr_sep_R(const SeparableKerrConsts& c, double r) {
    const double r2 = r*r;
    const double P = c.E*(r2 + c.a*c.a) - c.a*c.Lz;
    const double K = c.Qc + (c.Lz - c.a*c.E)*(c.Lz - c.a*c.E);
    return P*P - kerr_sep_delta(c, r) * K;
}

static KT_RAY_INLINE double kerr_sep_Theta(const SeparableKerrConsts& c, double theta) {
    const double st = ::sin(theta);
    const double ct = ::cos(theta);
    const double st2 = sep_floor(st*st, 1e-14);
    return c.Qc - ct*ct * (c.Lz*c.Lz/st2 - c.a*c.a*c.E*c.E);
}

// The state at an event inside the accepted step s_prev -> s_prev + h: an RK4
// sub-step of alpha*h from s_prev, alpha corrected by Newton on f(state) = 0
// with df the rate of f. Cubic interpolation across a long Mino step is off by
// O(h^4); this keeps the integrator's own accuracy.
template <class F, class DF>
static KT_RAY_INLINE SeparableState sep_locate_event(const SeparableKerrConsts& c, const SeparableState& s_prev,
                                       double h, double& alpha, F f, DF df) {
    SeparableState x = s_prev;
    for (int it = 0; it < 6; ++it) {
        x = s_prev;
        if (!rk4_step_separable_kerr(c, x, alpha*h)) return x;
        const double rate = df(x) * h;
        if (!(::fabs(rate) > 0.0)) return x;
        const double next = clamp01(alpha - f(x)/rate);
        const bool done = ::fabs(next - alpha) < 1e-13;
        alpha = next;
        if (done) break;
    }
    x = s_prev;
    rk4_step_separable_kerr(c, x, alpha*h);
    return x;
}

// A failed attempt requests the chart-native BL integration on the same backend.
static KT_RAY_INLINE TraceResult try_separable(GeodesicState s_bl, const kt::MetricMath& g,
        double r_disk_in, double r_disk_out, double r_escape, const IntegratorControls& ctl,
        const ColorParams* cp_ptr, double observer_frequency, double orbit_sign, double rh_cut,
        bool& retry, double& horizon_theta) {
    retry = false;
    auto fallback = [&]() -> TraceResult {
        retry = true;
        return {Outcome::NUMERICAL_FAILURE, s_bl.r, 0.0};
    };
    if (cp_ptr && clamp01(cp_ptr->disk_opacity) < (1.0 - 1e-9)) {
        // Semi-analytic path currently does not carry post-disk continuation metadata
        // required for alpha compositing; defer to standard BL tracer.
        return fallback();
    }

    SeparableKerrConsts c{};
    if (!init_separable_consts(s_bl, g, c))
        return fallback();

    // Mino-time velocities: dr/dtau = Delta p_r and dtheta/dtau = p_theta exactly.
    SeparableState s{ s_bl.r, s_bl.theta, s_bl.phi,
                      kerr_sep_delta(c, s_bl.r) * s_bl.pr, s_bl.ptheta };

    // step_init is an affine step; d tau = d lambda / Sigma.
    const double sigma0 = s.r*s.r + c.a*c.a*::cos(s.theta)*::cos(s.theta);
    double h = sep_floor(ctl.step_init, 1e-10) / sigma0;
    const double h_min = 1e-12 * h;

    EquatorCrossings crossings(s.theta - M_PI/2.0);
    const int max_steps = ctl.max_steps > 1 ? ctl.max_steps : 1;
    for (int it = 0; it < max_steps; ++it) {
        const SeparableState s_prev = s;
        double step_used = h;
        int rejects = 0;
        while (true) {
            step_used = h;
            if (rk4_adaptive_separable_kerr(c, s, h, ctl.tol)) break;
            if (!sep_finite(h) || h < h_min || ++rejects > 64)
                return fallback();
        }

        // Back onto the first integrals: the second-order form keeps any error
        // in ur forever (ur' = R'/2 does not depend on ur), so an error made at
        // r_obs, where ur ~ E r^2, ruins the ray near the hole where ur ~ 1.
        // Where R <= 0 (a step past the turning point) the integrated value
        // stands: it is what carries the ray through the turn.
        const double Rnow = kerr_sep_R(c, s.r);
        const double Thnow = kerr_sep_Theta(c, s.theta);
        if (Rnow > 0.0)  s.ur  = ::copysign(::sqrt(Rnow),  s.ur);
        if (Thnow > 0.0) s.uth = ::copysign(::sqrt(Thnow), s.uth);

        // Through a pole (only reachable with Lz = 0): back into [0, pi].
        if (s.theta < 0.0 || s.theta > M_PI) {
            s.theta = (s.theta < 0.0) ? -s.theta : 2.0*M_PI - s.theta;
            s.uth = -s.uth;
            s.phi += M_PI;
        }

        double best_alpha = 2.0;
        enum class StepEvent { NONE, DISK, HORIZON, ESCAPE };
        StepEvent best_event = StepEvent::NONE;
        double disk_r_hit = 0.0;
        double disk_red_hit = 1.0;
        double disk_phi_hit = 0.0;

        const double q0 = s_prev.theta - M_PI/2.0;
        const double q1 = s.theta      - M_PI/2.0;
        const bool maybe_equator = sign_change(q0, q1) ||
                                   (::fmin(::fabs(q0), ::fabs(q1)) < 0.35);
        if (maybe_equator) {
            double alpha = 0.0;
            if (first_event_alpha_hermite(
                    s_prev.theta, s.theta, s_prev.uth, s.uth, step_used, M_PI/2.0,
                    alpha, 8, 8)) {
                const SeparableState x = sep_locate_event(c, s_prev, step_used, alpha,
                    [](const SeparableState& v) { return v.theta - M_PI/2.0; },
                    [](const SeparableState& v) { return v.uth; });
                const double r_hit = x.r;
                if (r_hit >= r_disk_in && r_hit <= r_disk_out) {
                    const double phi_hit = x.phi;
                    if (!cp_ptr || !kt::disk_gap(r_hit, phi_hit, r_disk_in, r_disk_out, *cp_ptr)) {
                        disk_r_hit = r_hit;
                        disk_red_hit = g.frequency_shift(r_hit, s_bl.pt, s_bl.pphi, observer_frequency,
                            -g.keplerian_omega(r_hit, orbit_sign));
                        disk_phi_hit = phi_hit;
                        best_alpha = alpha;
                        best_event = StepEvent::DISK;
                    }
                }
            }
        }

        const bool horizon_cross = ((s_prev.r > rh_cut) && (s.r <= rh_cut)) || (s.r <= rh_cut);
        if (horizon_cross) {
            const double denom_h = s_prev.r - s.r;
            double alpha_h = (::fabs(denom_h) > 1e-12) ? ((s_prev.r - rh_cut) / denom_h) : 0.0;
            alpha_h = clamp01(alpha_h);
            if (alpha_h < best_alpha) {
                best_alpha = alpha_h;
                best_event = StepEvent::HORIZON;
            }
        }

        const bool escape_cross = ((s_prev.r < r_escape) && (s.r >= r_escape)) || (s.r >= r_escape);
        if (escape_cross) {
            const double denom_e = s.r - s_prev.r;
            double alpha_e = (::fabs(denom_e) > 1e-12) ? ((r_escape - s_prev.r) / denom_e) : 1.0;
            alpha_e = clamp01(alpha_e);
            if (alpha_e < best_alpha) {
                best_alpha = alpha_e;
                best_event = StepEvent::ESCAPE;
            }
        }

        if (best_event == StepEvent::DISK) {
            TraceResult out{Outcome::DISK_HIT, disk_r_hit, disk_red_hit, disk_phi_hit};
            out.ring_order = crossings.count;
            return out;
        }
        if (best_event == StepEvent::HORIZON) {
            const double r_h = s_prev.r + best_alpha * (s.r - s_prev.r);
            TraceResult out{Outcome::HORIZON, r_h, 0.0};
            horizon_theta = s_prev.theta + best_alpha * (s.theta - s_prev.theta);
            return out;
        }
        if (best_event == StepEvent::ESCAPE) {
            const SeparableState x = sep_locate_event(c, s_prev, step_used, best_alpha,
                [r_escape](const SeparableState& v) { return v.r - r_escape; },
                [](const SeparableState& v) { return v.ur; });
            // Direction of travel (see sky_direction): Mino-time velocities
            // share the factor Sigma, which drops out of a direction.
            SeparableRate d;
            kerr_sep_rhs(c, x, d);
            const double st = ::sin(x.theta), ct = ::cos(x.theta);
            const double cph = ::cos(x.phi), sph = ::sin(x.phi);
            const double vr = d.r, vt = x.r * d.theta, vp = x.r * st * d.phi;
            const double X = st*cph*vr + ct*cph*vt - sph*vp;
            const double Y = st*sph*vr + ct*sph*vt + cph*vp;
            const double Z = ct*vr - st*vt;
            return {Outcome::ESCAPED, r_escape, 1.0, 0.0,
                    ::atan2(::sqrt(X*X + Y*Y), Z), ::atan2(Y, X)};
        }
        crossings.advance(s.theta - M_PI/2.0);
    }

    // The step cap is not evidence of escape: let BL decide.
    return fallback();
}

static TraceResult trace_single_separable_kerr(GeodesicState s_bl, const KNdSMetric& g,
                                               double r_disk_in, double r_disk_out,
                                               double r_escape,
                                               const IntegratorControls& ctl = IntegratorControls{},
                                               const ColorParams* cp_ptr = nullptr) {
    const double observer_frequency = -s_bl.pt * g.static_observer_ut(s_bl.r, s_bl.theta);
    bool retry;
    double theta = 0.0;
    auto result = try_separable(s_bl, {g.M,g.a,g.Q,g.Lambda}, r_disk_in, r_disk_out,
        r_escape, ctl, cp_ptr, observer_frequency, g.orbit_sign(), g.r_horizon()*1.03, retry, theta);
    if (retry)
        return trace_single(s_bl, g, r_disk_in, r_disk_out, r_escape, Integrator::RK4_DOUBLING, ctl, cp_ptr);
    if (result.out == Outcome::HORIZON && cp_ptr && cp_ptr->white_hole)
        result.redshift = white_hole_redshift(s_bl, theta, g, observer_frequency);
    return result;
}

[[maybe_unused]] static bool init_separable_consts(const GeodesicState& s, const KNdSMetric& g, SeparableKerrConsts& c) {
    return init_separable_consts(s, kt::MetricMath{g.M,g.a,g.Q,g.Lambda}, c);
}
