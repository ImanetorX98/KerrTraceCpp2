#pragma once
#include "ks_transform.hpp"
#include "ray_events.hpp"

namespace kt {
enum class StepEvent { NONE, DISK, HORIZON, ESCAPE };
struct DiskCrossing {
    double alpha, r, phi, pt, pphi;
};

KT_RAY_INLINE bool disk_crossing(const KSState& s_prev, const KSState& s,
                                 const MetricMath& g, double step_used,
                                 double r_disk_in, double r_disk_out, DiskCrossing& hit) {
    if (!sign_change(s_prev.Z, s.Z) && ::fmin(::fabs(s_prev.Z), ::fabs(s.Z)) >= 0.35)
        return false;
    double dX0,dY0,dZ0,dpX0,dpY0,dpZ0,dX1,dY1,dZ1,dpX1,dpY1,dpZ1;
    const KsHamiltonian start{g, {s_prev.pT,s_prev.pX,s_prev.pY,s_prev.pZ}, KS_INGOING};
    const KsHamiltonian end{g, {s.pT,s.pX,s.pY,s.pZ}, KS_INGOING};
    start.rhs(s_prev.X,s_prev.Y,s_prev.Z,dX0,dY0,dZ0,dpX0,dpY0,dpZ0);
    end.rhs(s.X,s.Y,s.Z,dX1,dY1,dZ1,dpX1,dpY1,dpZ1);
    double alpha = 0.0;
    // Resolve the crossing before testing sharp radial and opacity cutoffs.
    // Eight bins and 32 bisections bound the bracket width to 2^-35 of a step.
    bool has_equator_hit = first_event_alpha_hermite(
        s_prev.Z, s.Z, dZ0, dZ1, step_used, 0.0, alpha, 8, 32);
    if (!has_equator_hit && sign_change(s_prev.Z, s.Z)) {
        // Fallback: if Hermite misses a genuine sign-crossing,
        // recover with linear interpolation instead of losing the event.
        const double denom = s_prev.Z - s.Z;
        alpha = (::fabs(denom) > 1e-12) ? (s_prev.Z / denom) : 0.5;
        alpha = clamp01(alpha);
        has_equator_hit = true;
    }
    if (has_equator_hit) {
        const double Xh = hermite_interp_scalar(s_prev.X,  s.X,  dX0,  dX1,  step_used, alpha);
        const double Yh = hermite_interp_scalar(s_prev.Y,  s.Y,  dY0,  dY1,  step_used, alpha);
        const double Zh = hermite_interp_scalar(s_prev.Z,  s.Z,  dZ0,  dZ1,  step_used, alpha);
        const double pXh = hermite_interp_scalar(s_prev.pX, s.pX, dpX0, dpX1, step_used, alpha);
        const double pYh = hermite_interp_scalar(s_prev.pY, s.pY, dpY0, dpY1, step_used, alpha);
        const double pZh = hermite_interp_scalar(s_prev.pZ, s.pZ, dpZ0, dpZ1, step_used, alpha);

        double r_hit, th_hit, ph_hit;
        KS_to_BL_spatial(Xh, Yh, Zh, g.a, r_hit, th_hit, ph_hit);
        // ph_hit is the KS azimuth: the Jacobian inside ks_covector_to_bl
        // wants it as such, everything downstream wants the BL one.
        const double ph_hit_bl = ph_hit - ks_azimuth_twist(r_hit, g.a, g.M, g.Q);
        if (r_hit >= r_disk_in && r_hit <= r_disk_out) {
            const auto pbl = ks_covector_to_bl(r_hit, th_hit, ph_hit, g.a, pXh, pYh, pZh);
            hit = {alpha, r_hit, ph_hit_bl, s_prev.pT, pbl[2]};
            return true;
        }
    }
    return false;
}

// A transparent disk crossing is not a terminal event. Disk wins exact ties.
KT_RAY_INLINE StepEvent first_ks_event(double prev_r_ks, double r_now,
                                       double rh_cut, double r_escape,
                                       double disk_alpha, double& best_alpha) {
    best_alpha = disk_alpha;
    StepEvent best_event = disk_alpha <= 1.0 ? StepEvent::DISK : StepEvent::NONE;
    const bool horizon_cross = (r_now <= rh_cut);
    if (horizon_cross) {
        const double denom_h = prev_r_ks - r_now;
        double alpha_h = (::fabs(denom_h) > 1e-12) ? ((prev_r_ks - rh_cut) / denom_h) : 0.0;
        alpha_h = clamp01(alpha_h);
        if (alpha_h < best_alpha) {
            best_alpha = alpha_h;
            best_event = StepEvent::HORIZON;
        }
    }

    const bool escape_cross = (r_now >= r_escape);
    if (escape_cross) {
        const double denom_e = r_now - prev_r_ks;
        double alpha_e = (::fabs(denom_e) > 1e-12) ? ((r_escape - prev_r_ks) / denom_e) : 1.0;
        alpha_e = clamp01(alpha_e);
        if (alpha_e < best_alpha) {
            best_alpha = alpha_e;
            best_event = StepEvent::ESCAPE;
        }
    }

    return best_event;
}
} // namespace kt
