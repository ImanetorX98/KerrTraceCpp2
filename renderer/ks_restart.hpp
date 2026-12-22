#pragma once
#include "ks_transform.hpp"
#include "ks_spatial.hpp"

namespace kt {
// Two layers need the exact pre-step state. For one, start just beyond the plane.
KT_RAY_INLINE GeodesicState disk_restart(const MetricMath& g, const KSState& s_prev,
                                         const KSState& s, double alpha, bool search) {
    constexpr double half_pi = 1.57079632679489661923;
    // A KS point and covector as a BL state: pbl[0] is the KS radial
    // component p_r - F' p_t - G' p_phi; undo the shift to get a
    // genuine BL momentum, and untwist the azimuth for the same reason.
    auto to_bl = [&](double X, double Y, double Z, double pX, double pY, double pZ) {
        double rb, thb, phb;
        kt::KS_to_BL_spatial(X, Y, Z, g.a, rb, thb, phb);
        const auto pbl = ks_covector_to_bl(rb, thb, phb, g.a, pX, pY, pZ);
        const double pr_bl = pbl[0] - ks_radial_covector_shift(rb, g.a, g.M, g.Q,
                                                               s_prev.pT, pbl[2]);
        const double ph_bl = phb - ks_azimuth_twist(rb, g.a, g.M, g.Q);
        return GeodesicState{rb, thb, ph_bl, pr_bl, pbl[1], s_prev.pT, pbl[2]};
    };
    if (search) return to_bl(s_prev.X,s_prev.Y,s_prev.Z,s_prev.pX,s_prev.pY,s_prev.pZ);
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
    s_hit.theta = half_pi + ((s.Z - s_prev.Z) >= 0.0 ? -th_eps : th_eps);
    return s_hit;
}
} // namespace kt
