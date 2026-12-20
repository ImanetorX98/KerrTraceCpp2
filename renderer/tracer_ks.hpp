#pragma once
#include "ks_events.hpp"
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

static void geodesic_rhs_ks(const KNdSMetric& g, const KSState& s,
                            double& dX, double& dY, double& dZ,
                            double& dpX, double& dpY, double& dpZ) {
    const kt::KsHamiltonian H{{g.M, g.a, g.Q, g.Lambda}, {s.pT, s.pX, s.pY, s.pZ}, KS_INGOING};
    H.rhs(s.X, s.Y, s.Z, dX, dY, dZ, dpX, dpY, dpZ);
}

static void ks_sky_direction(const KNdSMetric& g, const KSState& s,
                             double& theta_sky, double& phi_sky) {
    double dX, dY, dZ, dpX, dpY, dpZ;
    geodesic_rhs_ks(g, s, dX, dY, dZ, dpX, dpY, dpZ);
    theta_sky = std::atan2(std::sqrt(dX*dX + dY*dY), dZ);
    phi_sky   = std::atan2(dY, dX);
}

static void rk4_step_ks(const KNdSMetric& g, KSState& s, double dlam) {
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

static void eval_rhs(const KNdSMetric& g, const KSState& s, KSRate& k) {
    geodesic_rhs_ks(g, s, k.v[0], k.v[1], k.v[2], k.v[3], k.v[4], k.v[5]);
    k.valid = true;
    for (double value : k.v) k.valid = k.valid && std::isfinite(value);
}

static KSState advance(KSState s, double h, const KSRate* k, const double* w, int n) {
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

static bool rk4_adaptive_ks(const KNdSMetric& g, KSState& s, double& dlam, double tol = 1e-7) {
    return kt::rk4_doubling<kt::StepPolicy::Affine>(s, dlam, tol,
        [&](KSState& x, double dt) {
            rk4_step_ks(g, x, dt);
            return true;
        },
        [&](const KSState& sA, const KSState& sB) {
            return std::sqrt(
                (sA.X  - sB.X)  * (sA.X  - sB.X)  +
                (sA.Y  - sB.Y)  * (sA.Y  - sB.Y)  +
                (sA.Z  - sB.Z)  * (sA.Z  - sB.Z)  +
                (sA.pX - sB.pX) * (sA.pX - sB.pX) +
                (sA.pY - sB.pY) * (sA.pY - sB.pY) +
                (sA.pZ - sB.pZ) * (sA.pZ - sB.pZ));
        });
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
                ? dopri5_step(g, s, dlam, fsal, ctl.tol)
                : rk4_adaptive_ks(g, s, dlam, ctl.tol);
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
            bool pass_through = false;
            if (cp_ptr && cp_ptr->palette == DiskPalette::STRATIFIED) {
                pass_through = stratified_disk_tile_transparent(
                    hit.r, hit.phi, r_disk_in, r_disk_out, *cp_ptr);
            } else if (cp_ptr && (cp_ptr->palette == DiskPalette::INTERSTELLAR ||
                                  cp_ptr->palette == DiskPalette::INTERSTELLAR_NASA)) {
                pass_through = interstellar_disk_soft_mask(
                    hit.r, hit.phi, r_disk_in, r_disk_out, *cp_ptr) < std::max(0.0, cp_ptr->interstellar_edge_transparency);
            }
            if (!pass_through) disk_alpha = hit.alpha;
        }
        double best_alpha;
        const auto best_event = kt::first_ks_event(prev_r_ks, r_now, rh_cut, r_escape,
                                                   disk_alpha, best_alpha);
        if (best_event == StepEvent::DISK) {
            const double redshift = clamp(disk_redshift(hit.r, hit.pt, hit.pphi, g, observer_frequency), 0.0, 20.0);
            TraceResult out{Outcome::DISK_HIT, hit.r, redshift, hit.phi};
            out.ring_order = crossings.count;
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
            ks_sky_direction(g, s, th_esc, ph_esc);
            return {Outcome::ESCAPED, KNdSMetric::r_KS(X_esc, Y_esc, Z_esc, g.a), 1.0, 0.0, th_esc, ph_esc};
        }

        prev_r_ks = r_now;
        crossings.advance(s.Z);
    }

    return {Outcome::MAX_STEPS_REACHED, prev_r_ks, 0.0};
}
