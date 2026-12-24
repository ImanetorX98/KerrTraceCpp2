#pragma once
// Boyer-Lindquist numerical tracer: the reference path.
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.

#include "trace_types.hpp"
#include "disk_physics.hpp"
#include "white_hole.hpp"

static TraceResult trace_terminal_no_disk(GeodesicState s, const KNdSMetric& g,
                                          double r_escape,
                                          Integrator intg,
                                          IntegratorControls ctl) {
    double dlam = std::max(ctl.step_init, 1e-10);
    const double rh_cut = g.r_horizon() * 1.03;
    Vec4d fsal = Vec4d::invalid();
    const int max_steps = std::max(1, ctl.max_steps);
    for (int it = 0; it < max_steps; ++it) {
        const GeodesicState s_prev = s;
        int rejects = 0;
        while (true) {
            if (adaptive_step(g, s, dlam, intg, fsal, ctl.tol)) break;
            if (!std::isfinite(dlam) || ++rejects > 64)
                return {Outcome::NUMERICAL_FAILURE, s.r, 0.0};
        }

        double best_alpha = 2.0;
        enum class TailEvent { NONE, HORIZON, ESCAPE };
        TailEvent best_event = TailEvent::NONE;

        const bool horizon_cross = ((s_prev.r > rh_cut) && (s.r <= rh_cut)) || (s.r <= rh_cut);
        if (horizon_cross) {
            const double denom_h = s_prev.r - s.r;
            double alpha_h = (std::abs(denom_h) > 1e-12) ? ((s_prev.r - rh_cut) / denom_h) : 0.0;
            alpha_h = clamp(alpha_h, 0.0, 1.0);
            if (alpha_h < best_alpha) {
                best_alpha = alpha_h;
                best_event = TailEvent::HORIZON;
            }
        }

        const bool escape_cross = ((s_prev.r < r_escape) && (s.r >= r_escape)) || (s.r >= r_escape);
        if (escape_cross) {
            const double denom_e = s.r - s_prev.r;
            double alpha_e = (std::abs(denom_e) > 1e-12) ? ((r_escape - s_prev.r) / denom_e) : 1.0;
            alpha_e = clamp(alpha_e, 0.0, 1.0);
            if (alpha_e < best_alpha) {
                best_alpha = alpha_e;
                best_event = TailEvent::ESCAPE;
            }
        }

        if (best_event == TailEvent::HORIZON) {
            const double r_h = s_prev.r + best_alpha * (s.r - s_prev.r);
            return {Outcome::HORIZON, r_h, 0.0};
        }
        if (best_event == TailEvent::ESCAPE) {
            double th_esc, ph_esc;
            sky_direction(g, s, th_esc, ph_esc);
            return {Outcome::ESCAPED, r_escape, 1.0, 0.0, th_esc, ph_esc};
        }
    }
    return {Outcome::MAX_STEPS_REACHED, s.r, 0.0};
}

static TraceResult trace_single(GeodesicState s, const KNdSMetric& g,
                                double r_disk_in, double r_disk_out,
                                double r_escape,
                                Integrator intg,
                                const IntegratorControls& ctl,
                                const ColorParams* cp_ptr,
                                double camera_frequency,
                                int disk_layers,
                                bool skip_first_crossing);

// What a ray sees after a semi-transparent disk hit `out`. One layer: the sky
// or the horizon from s_hit, just past the plane, ignoring the disk (the old
// behaviour). Two: the ray is traced on with the disk, one layer deep, from
// s_before -- the exact state at the start of the step that crossed the
// disk, not an interpolated one, whose error a ring orbit amplifies -- with
// that first crossing skipped. A second hit is stored with its order counted
// from the camera, and what lies behind it becomes the pixel's background.
static void disk_continuation(TraceResult& out, const GeodesicState& s_before,
                              const GeodesicState& s_hit, const KNdSMetric& g,
                              double r_disk_in, double r_disk_out, double r_escape,
                              Integrator intg, const IntegratorControls& tail_ctl,
                              const ColorParams* cp_ptr, double camera_frequency, int disk_layers) {
    if (disk_layers < 2) {
        const TraceResult behind = trace_terminal_no_disk(s_hit, g, r_escape, intg, tail_ctl);
        out.behind_out = behind.out;
        out.theta_esc = behind.theta_esc;
        out.phi_esc = behind.phi_esc;
        return;
    }
    const TraceResult next = trace_single(s_before, g, r_disk_in, r_disk_out, r_escape, intg, tail_ctl,
                                          cp_ptr, camera_frequency, disk_layers - 1, true);
    if (next.out == Outcome::DISK_HIT) {
        out.second_hit = true;
        out.second_r = next.r;
        out.second_redshift = next.redshift;
        out.second_phi = next.phi_disk;
        // The continuation counts the skipped first hit among its crossings.
        out.second_ring_order = out.ring_order + next.ring_order;
        out.behind_out = next.behind_out;
    } else {
        out.behind_out = next.out;
    }
    out.theta_esc = next.theta_esc;
    out.phi_esc = next.phi_esc;
}

static TraceResult trace_single(GeodesicState s, const KNdSMetric& g,
                                double r_disk_in, double r_disk_out,
                                double r_escape,
                                Integrator intg=Integrator::RK4_DOUBLING,
                                const IntegratorControls& ctl = IntegratorControls{},
                                const ColorParams* cp_ptr = nullptr,
                                double camera_frequency = 0.0,
                                int disk_layers = -1,
                                bool skip_first_crossing = false) {
    // A continuation after a disk hit starts at the disk, not at the camera:
    // it must measure redshifts against the camera's frequency, passed in.
    const double observer_frequency = camera_frequency > 0.0
        ? camera_frequency : -s.pt * g.static_observer_ut(s.r, s.theta);
    if (disk_layers < 0) disk_layers = cp_ptr ? std::max(1, cp_ptr->disk_layers) : 1;
    double rh=g.r_horizon(), dlam=std::max(ctl.step_init, 1e-10);
    const double rh_cut = rh * 1.03;
    Vec4d fsal=Vec4d::invalid();
    EquatorCrossings crossings(equator_side(s.theta));
    const int max_steps = std::max(1, ctl.max_steps);
    for (int it=0; it<max_steps; ++it) {
        const GeodesicState s_prev = s;
        double step_used = dlam;
        int rejects = 0;
        while (true) {
            step_used = dlam;
            if (adaptive_step(g, s, dlam, intg, fsal, ctl.tol)) break;
            if (!std::isfinite(dlam) || ++rejects > 64)
                return {Outcome::NUMERICAL_FAILURE, s.r, 0.0};
        }

        double best_alpha = 2.0;
        enum class StepEvent { NONE, DISK, HORIZON, ESCAPE };
        StepEvent best_event = StepEvent::NONE;

        double disk_r_hit = 0.0;
        double disk_redshift_hit = 1.0;
        double disk_phi_hit = 0.0;

        const EquatorPlane plane = nearest_equator(s_prev.theta, s.theta);
        const double q0 = s_prev.theta - plane.theta;
        const double q1 = s.theta      - plane.theta;
        const bool maybe_equator = sign_change(q0, q1) ||
                                   (std::min(std::abs(q0), std::abs(q1)) < 0.35);
        if (maybe_equator) {
            double dr0,dth0,dpr0,dpth0;
            double dr1,dth1,dpr1,dpth1;
            geodesic_rhs(g, s_prev.r, s_prev.theta, s_prev.pr, s_prev.ptheta,
                         s_prev.pt, s_prev.pphi, dr0,dth0,dpr0,dpth0);
            geodesic_rhs(g, s.r, s.theta, s.pr, s.ptheta,
                         s.pt, s.pphi, dr1,dth1,dpr1,dpth1);
            double alpha = 0.0;
            const bool crossed = first_event_alpha_hermite(
                    s_prev.theta, s.theta, dth0, dth1, step_used, plane.theta, alpha, 8, 8);
            // A continuation restarts before the hit it continues from: that
            // crossing is not a new event.
            const bool skip = crossed && skip_first_crossing;
            if (skip) skip_first_crossing = false;
            if (crossed && !skip) {
                const double r_hit = hermite_interp_scalar(
                    s_prev.r, s.r, dr0, dr1, step_used, alpha);
                if (r_hit>=r_disk_in && r_hit<=r_disk_out) {
                    const double phi_hit = s_prev.phi + alpha * (s.phi - s_prev.phi) + plane.phi_shift;
                    bool pass_through = false;
                    if (cp_ptr && cp_ptr->palette == DiskPalette::STRATIFIED) {
                        pass_through = stratified_disk_tile_transparent(
                            r_hit, phi_hit, r_disk_in, r_disk_out, *cp_ptr);
                    } else if (cp_ptr && (cp_ptr->palette == DiskPalette::INTERSTELLAR ||
                                          cp_ptr->palette == DiskPalette::INTERSTELLAR_NASA)) {
                        pass_through = interstellar_disk_soft_mask(
                            r_hit, phi_hit, r_disk_in, r_disk_out, *cp_ptr) < std::max(0.0, cp_ptr->interstellar_edge_transparency);
                    }
                    if (!pass_through) {
                        disk_r_hit = r_hit;
                        disk_redshift_hit = clamp(disk_redshift(r_hit, s.pt, s.pphi, g, observer_frequency), 0.0, 20.0);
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
            double alpha_h = (std::abs(denom_h) > 1e-12) ? ((s_prev.r - rh_cut) / denom_h) : 0.0;
            alpha_h = clamp(alpha_h, 0.0, 1.0);
            if (alpha_h < best_alpha) {
                best_alpha = alpha_h;
                best_event = StepEvent::HORIZON;
            }
        }

        const bool escape_cross = ((s_prev.r < r_escape) && (s.r >= r_escape)) || (s.r >= r_escape);
        if (escape_cross) {
            const double denom_e = s.r - s_prev.r;
            double alpha_e = (std::abs(denom_e) > 1e-12) ? ((r_escape - s_prev.r) / denom_e) : 1.0;
            alpha_e = clamp(alpha_e, 0.0, 1.0);
            if (alpha_e < best_alpha) {
                best_alpha = alpha_e;
                best_event = StepEvent::ESCAPE;
            }
        }

        if (best_event == StepEvent::DISK) {
            TraceResult out{Outcome::DISK_HIT, disk_r_hit, disk_redshift_hit, disk_phi_hit};
            out.ring_order = crossings.count;
            const double alpha = clamp(best_alpha, 0.0, 1.0);
            const double opacity = cp_ptr ? clamp(cp_ptr->disk_opacity, 0.0, 1.0) : 1.0;
            if (opacity < (1.0 - 1e-9)) {
                GeodesicState s_hit = s_prev;
                s_hit.r      = s_prev.r      + alpha * (s.r      - s_prev.r);
                s_hit.theta  = s_prev.theta  + alpha * (s.theta  - s_prev.theta);
                s_hit.phi    = s_prev.phi    + alpha * (s.phi    - s_prev.phi);
                s_hit.pr     = s_prev.pr     + alpha * (s.pr     - s_prev.pr);
                s_hit.ptheta = s_prev.ptheta + alpha * (s.ptheta - s_prev.ptheta);
                s_hit.pt     = s_prev.pt;
                s_hit.pphi   = s_prev.pphi;

                // The hit is on the plane: restart just past it, on the side the
                // ray is heading to. Linear interpolation at the Hermite alpha can
                // leave theta short of the plane, and a continuation that looks for
                // the disk again would then find this same crossing a second time.
                const double th_eps = 1e-6;
                const double q_dir = (s.theta - s_prev.theta);
                s_hit.theta = plane.theta + (q_dir >= 0.0 ? th_eps : -th_eps);

                IntegratorControls tail_ctl = ctl;
                tail_ctl.step_init = std::max(1e-10, step_used * std::max(1e-3, 1.0 - alpha));
                IntegratorControls cont_ctl = ctl;
                cont_ctl.step_init = std::max(1e-10, step_used);
                disk_continuation(out, s_prev, s_hit, g, r_disk_in, r_disk_out, r_escape, intg,
                                  disk_layers < 2 ? tail_ctl : cont_ctl,
                                  cp_ptr, observer_frequency, disk_layers);
            }
            return out;
        }
        if (best_event == StepEvent::HORIZON) {
            const double r_h = s_prev.r + best_alpha * (s.r - s_prev.r);
            TraceResult out{Outcome::HORIZON, r_h, 0.0};
            if (cp_ptr && cp_ptr->white_hole)   // light out of the past horizon
                out.redshift = white_hole_redshift(
                    s_prev, s_prev.theta + best_alpha * (s.theta - s_prev.theta), g, observer_frequency);
            return out;
        }
        if (best_event == StepEvent::ESCAPE) {
            double th_esc, ph_esc;
            sky_direction(g, s, th_esc, ph_esc);
            return {Outcome::ESCAPED, r_escape, 1.0, 0.0, th_esc, ph_esc};
        }
        crossings.advance(equator_side(s.theta));
    }
    return {Outcome::MAX_STEPS_REACHED, s.r, 0.0};
}
