#pragma once
// White hole (--white-hole): what comes out of the past horizon.
//
// Part of the single-translation-unit renderer included by main.cpp;
// see docs/ARCHITETTURA.md for how the modules fit together.
//
// Outside the horizon a Kerr white hole is the same spacetime as a Kerr black
// hole. A ray that, traced back from the camera, reaches the horizon comes out
// of the past horizon instead of ending in the dark. The source chosen here is
// matter flowing out of the white hole: the time reverse of Doran's raindrop,
// which falls from rest at infinity with E = 1, L = 0. In Boyer-Lindquist,
//     u_mu = (-1, +sqrt(2 M r (r^2 + a^2)) / Delta, 0, 0),
// and for a photon (E, L, Q) leaving the past horizon (Sigma k^r = +sqrt(R))
//     -k.u Sigma = (r^2 + a^2) P / Delta - a (a E sin^2 th - L) - sqrt(R) sqrt(2 M r (r^2 + a^2)) / Delta,
// P = E (r^2 + a^2) - a L. The two 1/Delta terms cancel at the horizon; their
// limit is the closed form
//     -k.u = [ (r+^2 + a^2) K / (2P) + P/2 - a (a E sin^2 th - L) ] / Sigma,
// with K = Q + (L - a E)^2. P >= 0 for every photon that crosses the horizon
// (k is future directed along the horizon generator), so it is finite. In
// Schwarzschild it is (E/2)(1 + b^2/4M^2): seen from far away the centre of the
// white hole is blueshifted by 2, the edge of its shadow (b = 3 sqrt 3 M)
// redshifted to 0.26.

#include "trace_types.hpp"

// -k.u at the past horizon, closed form. theta: where the ray meets the horizon.
static KT_RAY_INLINE double white_hole_emitter_energy(double E, double L, double Q, double theta, double M, double a) {
    const double rp = M + ::sqrt(kt::palette_max(M * M - a * a, 0.0));
    const double s = ::sin(theta), c = ::cos(theta);
    const double P = kt::palette_max(2 * M * rp * E - a * L, 1e-300);
    const double K = Q + (L - a * E) * (L - a * E);
    const double Sigma = rp * rp + a * a * c * c;
    return ((rp * rp + a * a) * K / (2 * P) + 0.5 * P - a * (a * E * s * s - L)) / Sigma;
}

// The same -k.u at radius r outside the horizon, from the full expression
// (for the test of the closed form).
[[maybe_unused]] static double white_hole_emitter_energy_at(double E, double L, double Q, double theta,
                                           double M, double a, double r) {
    const double s = ::sin(theta), c = ::cos(theta);
    const double Delta = r * r - 2 * M * r + a * a, Sigma = r * r + a * a * c * c;
    const double P = E * (r * r + a * a) - a * L;
    const double K = Q + (L - a * E) * (L - a * E);
    const double R = kt::palette_max(P * P - Delta * K, 0.0);
    return ((r * r + a * a) * P / Delta - a * (a * E * s * s - L)
            - ::sqrt(R) * ::sqrt(2 * M * r * (r * r + a * a)) / Delta) / Sigma;
}

// g = nu_camera / nu_emitted for a ray that reached the horizon at theta_h.
// state: any point of the ray (its constants of motion), observer_frequency:
// -p.u of the camera, as the tracers compute it for the disk.
template<class Metric>
static KT_RAY_INLINE double white_hole_redshift(const GeodesicState& state, double theta_h,
                                  const Metric& g, double observer_frequency) {
    const double E = -state.pt, L = state.pphi, a = g.a;
    const double c = ::cos(state.theta), sn = ::sin(state.theta);
    const double Q = state.ptheta * state.ptheta
                   + c * c * (L * L / kt::palette_max(sn * sn, 1e-300) - a * a * E * E);
    const double ku = white_hole_emitter_energy(E, L, Q, theta_h, g.M, a);
    return ku > 0 ? observer_frequency / ku : 0.0;
}
