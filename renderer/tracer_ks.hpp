#pragma once
#include "ks_steps.hpp"
#include "ray_frame.hpp"
#include "rk4_adaptive.hpp"
// Kerr-Schild Cartesian tracer, horizon-penetrating.
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.

#include "rk4.hpp"
#include "tracer_bl.hpp"

// ── KS single-ray tracing (CPU) ───────────────────────────────
// Uses Kerr-Schild Cartesian coordinates (Lambda=0 chart) with
// numerical Hamiltonian gradients in (X,Y,Z).
using kt::KSState;
using kt::KS_INGOING;
using kt::ks_covector_to_bl;
using kt::ks_radial_covector_shift;
using kt::ks_azimuth_twist;

static bool init_ks_state(const GeodesicState& ray, const KNdSMetric& g, KSState& state) {
    return kt::init_ks_state(ray, {g.M, g.a, g.Q, g.Lambda}, state);
}

using kt::KSRate;
static void geodesic_rhs_ks(const KNdSMetric& g, const KSState& s,
                            double& x, double& y, double& z, double& px, double& py, double& pz) {
    kt::geodesic_rhs_ks({g.M,g.a,g.Q,g.Lambda},s,x,y,z,px,py,pz);
}
static void eval_rhs(const KNdSMetric& g, const KSState& s, KSRate& k) {
    kt::eval_rhs({g.M, g.a, g.Q, g.Lambda}, s, k);
}

static bool ks_disk_gap(const kt::DiskCrossing& hit, double r_disk_in, double r_disk_out,
                        const ColorParams* cp_ptr) {
    bool pass_through = false;
    if (cp_ptr && cp_ptr->palette == DiskPalette::STRATIFIED) {
        pass_through = stratified_disk_tile_transparent(
            hit.r, hit.phi, r_disk_in, r_disk_out, *cp_ptr);
    } else if (cp_ptr && (cp_ptr->palette == DiskPalette::INTERSTELLAR ||
                          cp_ptr->palette == DiskPalette::INTERSTELLAR_NASA)) {
        pass_through = interstellar_disk_soft_mask(
            hit.r, hit.phi, r_disk_in, r_disk_out, *cp_ptr) < std::max(0.0, cp_ptr->interstellar_edge_transparency);
    }
    return pass_through;
}

// Preserve the exact pre-crossing state for the optional second disk layer.
static TraceResult ks_disk_result(const kt::DiskCrossing& hit, int ring_order,
                                  const KSState& s_prev, const KSState& s,
                                  double step_used, double best_alpha, const KNdSMetric& g,
                                  double observer_frequency, double r_disk_in, double r_disk_out,
                                  double r_escape, Integrator intg, const IntegratorControls& ctl,
                                  const ColorParams* cp_ptr) {
    const double redshift = clamp(disk_redshift(hit.r, hit.pt, hit.pphi, g, observer_frequency), 0.0, 20.0);
    TraceResult out{Outcome::DISK_HIT, hit.r, redshift, hit.phi};
    out.ring_order = ring_order;
    const double opacity = cp_ptr ? clamp(cp_ptr->disk_opacity, 0.0, 1.0) : 1.0;
    if (opacity < (1.0 - 1e-9)) {
        const double alpha = clamp(best_alpha, 0.0, 1.0);
        // A KS point and covector as a BL state: pbl[0] is the KS radial
        // component p_r - F' p_t - G' p_phi; undo the shift to get a
        // genuine BL momentum, and untwist the azimuth for the same reason.
        auto to_bl = [&](double X, double Y, double Z, double pX, double pY, double pZ) {
            double rb, thb, phb;
            KNdSMetric::KS_to_BL_spatial(X, Y, Z, g.a, rb, thb, phb);
            const auto pbl = ks_covector_to_bl(rb, thb, phb, g.a, pX, pY, pZ);
            const double pr_bl = pbl[0] - ks_radial_covector_shift(rb, g.a, g.M, g.Q,
                                                                   s_prev.pT, pbl[2]);
            const double ph_bl = phb - ks_azimuth_twist(rb, g.a, g.M, g.Q);
            return GeodesicState{rb, thb, ph_bl, pr_bl, pbl[1], s_prev.pT, pbl[2]};
        };
        GeodesicState s_hit = to_bl(s_prev.X + alpha * (s.X - s_prev.X),
                                    s_prev.Y + alpha * (s.Y - s_prev.Y),
                                    s_prev.Z + alpha * (s.Z - s_prev.Z),
                                    s_prev.pX + alpha * (s.pX - s_prev.pX),
                                    s_prev.pY + alpha * (s.pY - s_prev.pY),
                                    s_prev.pZ + alpha * (s.pZ - s_prev.pZ));
        // Restart just past the plane, on the side the ray is heading to:
        // Z = r cos(theta), so a rising Z means a falling theta. (This used
        // to add +eps for a rising Z, i.e. step back; harmless while the
        // tail ignored the disk.)
        const double th_eps = 1e-6;
        s_hit.theta = M_PI/2.0 + ((s.Z - s_prev.Z) >= 0.0 ? -th_eps : th_eps);
        // The exact state before the crossing step, for a continuation
        // that looks for the disk again.
        const GeodesicState s_before = to_bl(s_prev.X, s_prev.Y, s_prev.Z,
                                             s_prev.pX, s_prev.pY, s_prev.pZ);

        const int layers = std::max(1, cp_ptr->disk_layers);
        IntegratorControls tail_ctl = ctl;
        tail_ctl.step_init = std::max(1e-10, step_used * std::max(1e-3, 1.0 - alpha));
        if (layers >= 2) tail_ctl.step_init = std::max(1e-10, step_used);
        disk_continuation(out, s_before, s_hit, g, r_disk_in, r_disk_out, r_escape,
                          intg, tail_ctl, cp_ptr, observer_frequency,
                          layers);
    }
    return out;
}

static TraceResult trace_single_ks(GeodesicState s_bl, const KNdSMetric& g,
                                   double r_disk_in, double r_disk_out,
                                   double r_escape,
                                   Integrator intg,
                                   const IntegratorControls& ctl,
                                   const ColorParams* cp_ptr) {
    const double observer_frequency = -s_bl.pt * g.static_observer_ut(s_bl.r, s_bl.theta);
    KSState s{};
    if (!init_ks_state(s_bl, g, s))
        return trace_single(s_bl, g, r_disk_in, r_disk_out, r_escape, intg, ctl, cp_ptr);

    KSRate fsal{}; // Private to this ray, including retries.
    const kt::MetricMath metric{g.M, g.a, g.Q, g.Lambda};
    const double rh = g.r_horizon();
    const double rh_cut = rh * 1.03;
    double dlam = std::max(ctl.step_init, 1e-10);
    double prev_r_ks = KNdSMetric::r_KS(s.X, s.Y, s.Z, g.a);
    EquatorCrossings crossings(s.Z);   // Z = 0 is the equatorial plane

    const int max_steps = std::max(1, ctl.max_steps);
    for (int it = 0; it < max_steps; ++it) {
        const KSState s_prev = s;
        double step_used = dlam;
        int rejects = 0;
        while (true) {
            step_used = dlam;
            const bool accepted = intg == Integrator::DOPRI5
                ? dopri5_step(metric, s, dlam, fsal, ctl.tol)
                : rk4_adaptive_ks(metric, s, dlam, ctl.tol);
            if (accepted) break;
            if (!std::isfinite(dlam) || ++rejects > 64) {
                return {Outcome::NUMERICAL_FAILURE, prev_r_ks, 0.0};
            }
        }

        const double r_now = KNdSMetric::r_KS(s.X, s.Y, s.Z, g.a);
        using kt::StepEvent;
        kt::DiskCrossing hit{};
        double disk_alpha = 2.0;
        if (kt::disk_crossing(s_prev, s, metric, step_used, r_disk_in, r_disk_out, hit)) {
            const bool pass_through = ks_disk_gap(hit, r_disk_in, r_disk_out, cp_ptr);
            if (!pass_through) disk_alpha = hit.alpha;
        }
        double best_alpha;
        const auto best_event = kt::first_ks_event(prev_r_ks, r_now, rh_cut, r_escape,
                                                   disk_alpha, best_alpha);
        if (best_event == StepEvent::DISK) {
            return ks_disk_result(hit, crossings.count, s_prev, s, step_used, best_alpha,
                                  g, observer_frequency, r_disk_in, r_disk_out, r_escape,
                                  intg, ctl, cp_ptr);
        }
        if (best_event == StepEvent::HORIZON) {
            const double r_h = prev_r_ks + best_alpha * (r_now - prev_r_ks);
            TraceResult out{Outcome::HORIZON, r_h, 0.0};
            if (cp_ptr && cp_ptr->white_hole) {   // light out of the past horizon
                double rb, thb, phb;
                KNdSMetric::KS_to_BL_spatial(s_prev.X + best_alpha * (s.X - s_prev.X),
                                             s_prev.Y + best_alpha * (s.Y - s_prev.Y),
                                             s_prev.Z + best_alpha * (s.Z - s_prev.Z), g.a, rb, thb, phb);
                out.redshift = white_hole_redshift(s_bl, thb, g, observer_frequency);
            }
            return out;
        }
        if (best_event == StepEvent::ESCAPE) {
            const double X_esc = s_prev.X + best_alpha * (s.X - s_prev.X);
            const double Y_esc = s_prev.Y + best_alpha * (s.Y - s_prev.Y);
            const double Z_esc = s_prev.Z + best_alpha * (s.Z - s_prev.Z);
            double th_esc, ph_esc;
            ks_sky_direction(metric, s, th_esc, ph_esc);
            return {Outcome::ESCAPED, KNdSMetric::r_KS(X_esc, Y_esc, Z_esc, g.a), 1.0, 0.0, th_esc, ph_esc};
        }

        prev_r_ks = r_now;
        crossings.advance(s.Z);
    }

    return {Outcome::MAX_STEPS_REACHED, prev_r_ks, 0.0};
}
