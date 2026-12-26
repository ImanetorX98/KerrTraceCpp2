#pragma once
#include "renderer/rk4_adaptive.hpp"
#include "renderer/rk4.hpp"
// ============================================================
//  DNEG Wormhole metric — James & Thorne (2015), arXiv:1502.03809
//  "Visualizing Interstellar's Wormhole"
//
//  Metric (Φ = 0, gravitational potential neglected per the paper):
//    ds² = −dt² + dℓ² + r(ℓ)²(dθ² + sin²θ dφ²)
//
//  ℓ ∈ ℝ — signed proper radial distance:
//    ℓ > 0  → Universe A (observer side)
//    ℓ = 0  → throat
//    ℓ < 0  → Universe B (remote side)
//
//  Areal radius r(ℓ)  [eq. 8 in the paper]:
//    |ℓ| ≤ a :   r = ρ                     (cylindrical tunnel)
//    |ℓ| > a :   r = ρ + M·[x·arctan(x) − ½·ln(1+x²)]
//                x = 2(|ℓ|−a)/(πM)
//
//  Parameters:
//    ρ      — throat areal radius
//    a      — half-length of cylindrical throat  (a=0 → pointlike)
//    M_lens — lensing parameter; lensing width W ≈ 1.42953·M_lens
//
//  Interstellar defaults (paper Section IV):
//    ρ = M_lens = 1 M,  a = 0.01 M
//    Wormhole looks like a "crystal ball" — no long tunnel visible.
//
//  Conserved quantities (Killing symmetries):
//    E = −p_t  (energy)
//    L =  p_φ  (axial angular momentum)
//
//  Null Hamiltonian:
//    H = ½ g^μν p_μ p_ν = ½[−E² + p_ℓ² + p_θ²/r² + L²/(r²sin²θ)] = 0
//
//  Hamilton's equations  (state = (ℓ, θ, φ, p_ℓ, p_θ)):
//    dℓ/dλ     = p_ℓ
//    dθ/dλ     = p_θ / r²
//    dφ/dλ     = L / (r²·sin²θ)
//    dp_ℓ/dλ   = (r′/r³)·(p_θ² + L²/sin²θ)          ← lensing force
//    dp_θ/dλ   = L²·cosθ / (r²·sin²θ·sinθ)           ← centrifugal term
// ============================================================
#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>

// ── Physical parameters ───────────────────────────────────────
struct DnegDrag;
struct DnegParams {
    double rho    = 1.0;  ///< throat areal radius  [geometric units, G=c=1]
    double a      = 0.0;  ///< half-length of cylindrical tunnel  [same units]
    double M_lens = 1.0;
    bool teo = false;
    double spin = 0.0; // J/rho^2
    bool spherical = false; // N=K=1, same b and omega as Teo (26)
    double mass = 0;        // DNEG only: g_tt = -N^2, N = exp(-mass/r(l)); 0 = the paper's Phi = 0
    const DnegDrag* drag = nullptr;  // DNEG with spin: see dneg_drag(); host only
};

// DNEG with a gravitational potential Phi = -m/r, the same on both sides:
//   ds^2 = -N^2 dt^2 + dl^2 + r(l)^2 dOmega^2,  N = exp(-m/r).
// Closed forms, for any r(l): a circular orbit has speed v = sqrt(m/r) for the
// local static observer, dphi/dt = N v/r; it is stable for r > 2m; light circles at
// r = m, if that is outside the throat, with impact parameter r/N = e m.
KT_RAY_INLINE double dneg_lapse(double r, const DnegParams& p) {
    return p.mass == 0 ? 1.0 : ::exp(-p.mass/r);
}
inline double dneg_isco(const DnegParams& p) { return 2*p.mass; }

/// Areal radius r(ℓ) and its derivative dr/dℓ  (analytic, no finite diffs needed)
struct DnegProfile {
    double r;        ///< areal radius at ℓ
    double r_prime;  ///< dr/dℓ
};

KT_RAY_INLINE DnegProfile dneg_profile(double l, const DnegParams& p) {
    const double abs_l = l >= 0.0 ? l : -l;
    if (abs_l <= p.a) {
        return {p.rho, 0.0};
    }
    const double pi_M   = M_PI * p.M_lens;
    const double x      = 2.0 * (abs_l - p.a) / pi_M;
    const double atan_x = ::atan(x);
    const double r      = p.rho + p.M_lens * (x * atan_x - 0.5 * ::log(1.0 + x * x));
    const double sgn    = l >= 0.0 ? 1.0 : -1.0;
    // dr/dℓ = (2/π)·arctan(2(|ℓ|−a)/(πM))·sgn(ℓ)   [James & Thorne 2015, note 19]
    // NOTE: the 1/M of dx/d|ℓ| cancels against the M prefactor of r(ℓ); do NOT divide by M here.
    const double r_prime = sgn * atan_x * (2.0 / M_PI);
    return {r, r_prime};
}

// Rotation of DNEG: dphi -> dphi - omega(l) dt. The (t phi) equation without matter
// currents, (r^4 omega'/N)' = 0, gives omega' = -6 J N/r^4 for any r(l), omega = 0 far
// away in universe A and `far_b` far away in B: seen from B the wormhole
// turns the other way about the same axis. J = spin rho^2, as for Teo; far away
// omega -> 2J/r^3.
struct DnegDrag {
    double J = 0, far_b = 0, scale = 1, dx = 1;
    int n = 0;                              // intervals of the table
    const double *w = nullptr, *dw = nullptr;   // omega and d omega/dx for l >= 0, l = scale sinh(x)

    KT_RAY_INLINE double slope(double l, const DnegParams& p) const {
        const double r = dneg_profile(l,p).r;
        return -6*J*dneg_lapse(r,p)/(r*r*r*r);
    }
    KT_RAY_INLINE double at(double l) const {
        const double x = ::asinh(::fabs(l)/scale)/dx;
        double v = 0;
        if (x < double(n)) {   // cubic Hermite: the slope is exact at the nodes
            const int i = int(x);
            const double t = x-double(i), s = 1-t;
            v = s*s*((1+2*t)*w[i]+t*dx*dw[i]) + t*t*((3-2*t)*w[i+1]-s*dx*dw[i+1]);
        }
        return l >= 0 ? v : far_b-v;
    }
    /// omega for an observer far away on the side of l.
    KT_RAY_INLINE double local(double l) const { return l >= 0 ? at(l) : at(l)-far_b; }
};

/// The drag table for these parameters; built once and kept for the program's life.
inline const DnegDrag* dneg_drag(const DnegParams& p, double spin) {
    if (spin == 0) return nullptr;
    static std::mutex lock;
    struct Table { DnegDrag drag; std::vector<double> w, dw; };
    static std::map<std::tuple<double,double,double,double,double>,std::unique_ptr<Table>> tables;
    const std::lock_guard<std::mutex> guard(lock);
    auto& table = tables[{p.rho,p.a,p.M_lens,p.mass,spin}];
    if (!table) {
        table = std::make_unique<Table>();
        DnegDrag& d = table->drag;
        const int n = 8192;
        d.J = spin*p.rho*p.rho;
        d.scale = p.rho;
        d.dx = ::asinh(1e7)/n;
        d.n = n;
        auto& w = table->w;
        auto& dw = table->dw;
        w.assign(size_t(n)+1,0);
        dw.assign(size_t(n)+1,0);
        const auto f = [&](double x) { return d.slope(d.scale*::sinh(x),p)*d.scale*::cosh(x); };
        // From the far end in, where omega is 2J/r^3 and negligible; Boole's rule.
        for (int i=n;i>=0;--i) {
            const double x = i*d.dx, h = d.dx/4;
            dw[size_t(i)] = f(x);
            if (i < n) w[size_t(i)] = w[size_t(i)+1]
                - d.dx/90*(7*f(x)+32*f(x+h)+12*f(x+2*h)+32*f(x+3*h)+7*f(x+4*h));
        }
        d.far_b = 2*w[0];
        d.w = w.data();
        d.dw = dw.data();
    }
    return &table->drag;
}

/// Fastest dragging on the equator, omega r/N in units of c. The metric leaves out
/// corrections of the order of its square, so it means little unless this is small.
inline double dneg_drag_speed(const DnegParams& p) {
    double top = 0;
    for (int i=0;p.drag && i<=2000;++i) {
        const double l = p.rho*::sinh(i*0.002), r = dneg_profile(l,p).r;   // to 27 rho
        top = std::max(top,std::fabs(p.drag->at(l))*r/dneg_lapse(r,p));
    }
    return top;
}

// Circular equatorial geodesics of DNEG with a mass and, if any, spin. The speed for
// the local zero-angular-momentum observer solves v^2 + 6J/(r^2 r') v - m/r = 0,
// r' = dr/dl with its sign: `sense` is the sign of v. v = sqrt(m/r) without spin.
KT_RAY_INLINE double dneg_orbit_speed(double r, double r_prime, double sense, const DnegParams& p) {
    const double base = p.mass/r;
    if (!p.drag) return ::copysign(::sqrt(base),sense);
    const double b = 3*p.drag->J/(r*r*r_prime), root = ::sqrt(b*b+base);
    // The root without cancellation.
    if (sense >= 0) return b >= 0 ? base/(b+root) : root-b;
    return b >= 0 ? -b-root : -base/(root-b);
}

// Teo (1998), eqs. 26,28. Set x = signed sqrt(r/rho - 1);
// d(l/rho)/dx = 2 sqrt(1+x*x), regular across the throat.
KT_RAY_INLINE DnegProfile teo_profile(double l, double rho) {
    const double y = ::fabs(l)/rho;
    double x = y < 2 ? y*0.5 : ::sqrt(y);
    for (int i=0; i<8; ++i) {
        const double q = ::sqrt(1+x*x);
        const double dx = (x*q + ::asinh(x) - y)/(2*q);
        x -= dx;
        if (::fabs(dx) < 2e-15*(1+x)) break;
    }
    return {rho*(1+x*x), (l < 0 ? -x : x)/::sqrt(1+x*x)};
}

struct TeoPotentials { double N, omega, N_theta; };
KT_RAY_INLINE TeoPotentials teo_fields(double r, double theta, const DnegParams& p) {
    const double c = ::cos(theta), u = p.rho/r;
    const double f = p.spherical ? 0.0 : 16*p.spin*p.spin*u;
    return {1+f*c*c, 2*p.spin*u*u/r, -2*f*c*::sin(theta)};
}

// ── Orientations ─────────────────────────────────────────────
/// Rotation matrix, row by row. `identity` lets callers leave the unrotated
/// case untouched to the bit.
struct WormholeRotation {
    double m[9]{1,0,0, 0,1,0, 0,0,1};
    bool identity = true;

    KT_RAY_INLINE void apply(const double* v, double* out) const {
        for (int i=0;i<3;++i) out[i] = m[3*i]*v[0]+m[3*i+1]*v[1]+m[3*i+2]*v[2];
    }
    KT_RAY_INLINE void apply_transposed(const double* v, double* out) const {
        for (int i=0;i<3;++i) out[i] = m[i]*v[0]+m[3+i]*v[1]+m[6+i]*v[2];
    }
    /// The direction (theta, phi), rotated; phi in [0, 2 pi).
    KT_RAY_INLINE void apply_angles(double& theta, double& phi) const {
        if (identity) return;
        const double st = ::sin(theta), v[]{st*::cos(phi), st*::sin(phi), ::cos(theta)};
        double w[3];
        apply(v,w);
        theta = ::atan2(::sqrt(w[0]*w[0]+w[1]*w[1]),w[2]);
        phi = ::atan2(w[1],w[0]);
        if (phi < 0) phi += 2*M_PI;
    }
};

/// Rz(yaw) Ry(pitch) Rx(roll), degrees.
inline WormholeRotation wormhole_rotation(double yaw, double pitch, double roll) {
    WormholeRotation q;
    if (yaw == 0 && pitch == 0 && roll == 0) return q;
    const double d = M_PI/180, cy = ::cos(yaw*d), sy = ::sin(yaw*d), cp = ::cos(pitch*d),
                 sp = ::sin(pitch*d), cr = ::cos(roll*d), sr = ::sin(roll*d);
    const double m[]{cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr,
                     sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr,
                     -sp,   cp*sr,          cp*cr};
    for (int i=0;i<9;++i) q.m[i] = m[i];
    q.identity = false;
    return q;
}

/// Carries the axis to polar angle `tilt` towards phi = azimuth, turning about
/// the line of nodes: Rz(azimuth) Ry(tilt) Rz(-azimuth), degrees.
inline WormholeRotation wormhole_tilt(double tilt, double azimuth) {
    WormholeRotation q;
    if (tilt == 0) return q;
    const double d = M_PI/180, c = ::cos(tilt*d), s = ::sin(tilt*d),
                 ca = ::cos(azimuth*d), sa = ::sin(azimuth*d);
    const double m[]{ca*ca*c+sa*sa, ca*sa*(c-1),   ca*s,
                     ca*sa*(c-1),   sa*sa*c+ca*ca, sa*s,
                     -ca*s,         -sa*s,         c};
    for (int i=0;i<9;++i) q.m[i] = m[i];
    q.identity = false;
    return q;
}

// ── Geodesic state ────────────────────────────────────────────
struct WormholeState {
    double l;        ///< proper radial distance (signed, ℓ ∈ ℝ)
    double theta;    ///< polar angle θ ∈ (0, π)
    double phi;      ///< azimuthal angle φ
    double p_l;      ///< momentum conjugate to ℓ
    double p_theta;  ///< momentum conjugate to θ
    double E;        ///< conserved energy  (−p_t; signed for Teo)
    double L;        ///< conserved angular momentum  (p_φ)
    double phi_b = 0; ///< DNEG with spin: azimuth in the frame at rest far away in B, phi - far_b t
};

// ── Hamiltonian RHS  ──────────────────────────────────────────
KT_RAY_INLINE void geodesic_rhs_wormhole(const WormholeState& s, const DnegParams& p,
                                   double& dl,      double& dtheta,  double& dphi,
                                   double& dp_l,    double& dp_theta)
{
    const DnegProfile prof = p.teo ? teo_profile(s.l,p.rho) : dneg_profile(s.l, p);
    const double r  = prof.r;
    const double rp = prof.r_prime;
    const double r2 = r * r;
    const double r3 = r2 * r;

    const double sin_t = ::sin(s.theta);
    const double cos_t = ::cos(s.theta);
    const double sin2  = sin_t * sin_t;
    const double sin2g = sin2 > 1e-20 ? sin2 : 1e-20;  // guard at poles
    const double L2    = s.L * s.L;

    if (p.teo) {
        // 2H = p_l^2 + (A/r^2 - (E-omega L)^2)/N^2, K=N.
        const auto f = teo_fields(r,s.theta,p);
        const double u = s.E - f.omega*s.L, inv = 1/(f.N*f.N);
        const double ang = (s.p_theta*s.p_theta + L2/sin2g)/r2;
        const double common = (ang-u*u)/f.N;
        dl = s.p_l;
        dtheta = inv*s.p_theta/r2;
        dphi = inv*(s.L/(r2*sin2g) + f.omega*u);
        dp_l = inv*rp/r*(ang + 3*u*f.omega*s.L - common*(f.N-1));
        dp_theta = inv*(L2*cos_t*sin_t/(r2*sin2g*sin2g) + common*f.N_theta);
        return;
    }
    if (p.drag) {
        // 2H = p_l^2 + K/r^2 - (E - omega L)^2/N^2, E signed as for Teo.
        const double N = dneg_lapse(r,p), u = (s.E-p.drag->at(s.l)*s.L)/N, K = s.p_theta*s.p_theta+L2/sin2g;
        dl = s.p_l;
        dtheta = s.p_theta/r2;
        dphi = s.L/(r2*sin2g) + p.drag->at(s.l)*u/N;
        dp_l = (rp/r3)*K - u*p.drag->slope(s.l,p)*s.L/N - u*u*p.mass*rp/r2;
        dp_theta = L2*cos_t/(r2*sin2g*(::fabs(sin_t) > 1e-10 ? sin_t : 1e-10));
        return;
    }
    dl       = s.p_l;
    dtheta   = s.p_theta / r2;
    dphi     = s.L / (r2 * sin2g);
    dp_l     = (rp / r3) * (s.p_theta * s.p_theta + L2 / sin2g);
    if (p.mass != 0) {   // -d/dl[-E^2/(2 N^2)]
        const double u = s.E/dneg_lapse(r,p);
        dp_l -= u*u*p.mass*rp/r2;
    }
    dp_theta = L2 * cos_t / (r2 * sin2g * (::fabs(sin_t) > 1e-10 ? sin_t : 1e-10));
}

// ── Null constraint: H residual (diagnostic / monitoring) ────
inline double wormhole_hamiltonian(const WormholeState& s, const DnegParams& p) {
    if (p.teo) {
        const double r = teo_profile(s.l,p.rho).r;
        const auto f = teo_fields(r,s.theta,p);
        const double u = s.E-f.omega*s.L, st = ::sin(s.theta);
        return 0.5*(s.p_l*s.p_l + ((s.p_theta*s.p_theta+s.L*s.L/::fmax(1e-20,st*st))/(r*r)-u*u)/(f.N*f.N));
    }
    const double r2   = dneg_profile(s.l, p).r;
    const double r2sq = r2 * r2;
    const double _s2t = std::sin(s.theta) * std::sin(s.theta);
    const double sin2 = _s2t > 1e-20 ? _s2t : 1e-20;
    const double u = (s.E-(p.drag ? p.drag->at(s.l)*s.L : 0))/dneg_lapse(r2,p);
    return 0.5 * (-u * u + s.p_l * s.p_l
                  + s.p_theta * s.p_theta / r2sq
                  + s.L * s.L / (r2sq * sin2));
}

// ── Classic RK4 single step ───────────────────────────────────
KT_RAY_INLINE void rk4_step_wormhole(const DnegParams& p, WormholeState& s, double h) {
    if (p.drag) {
        // B's azimuth is integrated beside A's: dphi_b = dphi - far_b dt, so that
        // omega vanishes along the far leg and nothing large is subtracted.
        double y[] = {s.l, s.theta, s.phi, s.p_l, s.p_theta, s.phi_b};
        kt::rk4_advance<true>(y, h, [&](const double* x, double* k) {
            const WormholeState stage{x[0], x[1], x[2], x[3], x[4], s.E, s.L};
            geodesic_rhs_wormhole(stage, p, k[0], k[1], k[2], k[3], k[4]);
            const double N = dneg_lapse(dneg_profile(x[0],p).r,p);
            k[5] = k[2] - p.drag->far_b*(s.E-p.drag->at(x[0])*s.L)/(N*N);
        });
        s = {y[0], y[1], y[2], y[3], y[4], s.E, s.L, y[5]};
        return;
    }
    double y[] = {s.l, s.theta, s.phi, s.p_l, s.p_theta};
    kt::rk4_advance<true>(y, h, [&](const double* x, double* k) {
        const WormholeState stage{x[0], x[1], x[2], x[3], x[4], s.E, s.L};
        geodesic_rhs_wormhole(stage, p, k[0], k[1], k[2], k[3], k[4]);
    });
    s.l = y[0];
    s.theta = y[1];
    s.phi = y[2];
    s.p_l = y[3];
    s.p_theta = y[4];
}

// ── Adaptive RK4 via step-doubling (Richardson extrapolation) ─
// Same algorithm as geodesic.hpp::rk4_adaptive — Richardson factor = 2⁴−1 = 15.
// Returns true on accepted step; h updated in place.
KT_RAY_INLINE bool rk4_adaptive_wormhole(const DnegParams& p, WormholeState& s,
                                   double& h, double tol = 1e-7) {
    // Only grow beyond the legacy cap on the outgoing, weak-field leg.
    // The full-step vs half-step error test still controls every step.
    double limit = 50.0;
    if (p.teo && s.l*s.p_l > 0 && ::fabs(s.l) > 40*p.rho)
        limit = ::fmax(limit, 0.125*::fabs(s.l)/::fmax(1.0, ::fabs(s.p_l)));
    return kt::rk4_doubling<kt::StepPolicy::Wormhole>(s, h, tol,
        [&](WormholeState& x, double dt) {
            rk4_step_wormhole(p, x, dt);
            return true;
        },
        [&](const WormholeState& sA, const WormholeState& sB) {
            return ::sqrt(
                (p.teo || p.drag ? (sA.phi-sB.phi)*(sA.phi-sB.phi) : 0.0) +
                (p.drag ? (sA.phi_b-sB.phi_b)*(sA.phi_b-sB.phi_b) : 0.0) +
                (sA.l       - sB.l)       * (sA.l       - sB.l)       +
                (sA.theta   - sB.theta)   * (sA.theta   - sB.theta)   +
                (sA.p_l     - sB.p_l)     * (sA.p_l     - sB.p_l)     +
                (sA.p_theta - sB.p_theta) * (sA.p_theta - sB.p_theta)
            );
        }, limit);
}

// ── Wormhole camera ───────────────────────────────────────────
// Observer at (ℓ_obs, θ_obs, φ_obs) in Universe A (ℓ_obs > 0).
// Camera boresight points toward the wormhole (−ê_ℓ direction).
//
// At large ℓ_obs, metric → flat:  g_ℓℓ=1, g_θθ=r²,  g_φφ=r²sin²θ
// Orthonormal tetrad:  ê_ℓ, ê_θ = r⁻¹∂_θ, ê_φ = (r sinθ)⁻¹∂_φ
//
// For pixel angle offsets (α, β) from boresight:
//   tetrad direction n = (−cosα cosβ, −sinβ, −sinα cosβ)
//   → p_ℓ = n_ℓ,  p_θ = r_obs·n_θ,  L = r_obs·sinθ_obs·n_φ,  E=1
// Null condition: n_ℓ² + n_θ² + n_φ² = 1  ✓  (unit vector).
struct WormholeCamera {
    double l_obs;           ///< observer proper distance from throat (≥0 Universe A, <0 Universe B)
    double theta_obs;       ///< polar inclination in radians
    double phi_obs;         ///< azimuthal angle in radians
    double fov_h;           ///< horizontal FOV in radians
    double boresight_angle; ///< rotation of boresight away from –ê_ℓ toward –ê_φ (radians)
                            ///< 0 = facing wormhole (standard); π/2 = perpendicular (Interstellar)
    int    width, height;
    bool   carried;         ///< one camera carried through the throat, not one of each universe:
                            ///< boresight from –ê_ℓ on both sides, so nothing jumps or mirrors at ℓ=0

    double velocity[3]{};   ///< the camera's velocity along ê_ℓ, ê_θ, ê_φ, in units of c, for
                            ///< the local observer at rest (of zero angular momentum with spin)

    WormholeCamera(double l_obs_, double theta_deg, double phi_deg,
                   double fov_deg, int w, int h,
                   double boresight_deg = 0.0, bool carried_ = false)
        : l_obs(l_obs_)
        , theta_obs(theta_deg * M_PI / 180.0)
        , phi_obs(phi_deg  * M_PI / 180.0)
        , fov_h(fov_deg    * M_PI / 180.0)
        , boresight_angle(boresight_deg * M_PI / 180.0)
        , width(w), height(h), carried(carried_) {}

    KT_RAY_INLINE WormholeState pixel_ray(int px, int py, const DnegParams& p,
                            double offset_x = 0.0, double offset_y = 0.0,
                            double* doppler = nullptr) const
    {
        const int    span  = (width  > 1) ? (width - 1) : 1;
        const double xf    = double(px) + offset_x;
        const double yf    = double(py) + offset_y;
        const double alpha = fov_h * (xf - 0.5*(width-1))  / span;
        const double beta  = fov_h * (0.5*(height-1) - yf) / span;

        // Rotating boresight by `boresight_angle` away from –ê_ℓ toward –ê_φ is
        // equivalent to shifting the pixel azimuth: α_eff = α + boresight_angle.
        // At 0°: boresight = –ê_ℓ (wormhole straight ahead).
        // At 90°: boresight = –ê_φ (wormhole 90° to the left; fly-past / Interstellar view).
        // At -90°: boresight = +ê_φ (wormhole 90° to the right).
        const double alpha_eff = alpha + boresight_angle;
        const double ca = ::cos(alpha_eff), sa = ::sin(alpha_eff);
        const double cb = ::cos(beta),      sb = ::sin(beta);
        // Universe A (l≥0): boresight toward −ê_ℓ; Universe B (l<0): toward +ê_ℓ
        // (a camera of that universe). Carried through from A it keeps −ê_ℓ, which is
        // then the way on into B, and the handedness it had in A.
        const double b_sign = (l_obs >= 0.0 || carried) ? -1.0 : +1.0;
        double n_l   = b_sign * ca * cb;
        double n_th  = -sb;
        double n_phi = -sa * cb;

        // A moving camera: the pixel's direction is the one it sees; the ray needs that
        // of the observer at rest beside it (aberration). The light arrives with
        // doppler times the frequency that observer measures.
        const double b2 = velocity[0]*velocity[0] + velocity[1]*velocity[1] + velocity[2]*velocity[2];
        double shift = 1;
        if (b2 > 0) {
            const double gamma = 1/::sqrt(1-b2);
            const double along = velocity[0]*n_l + velocity[1]*n_th + velocity[2]*n_phi;
            shift = 1/(gamma*(1-along));
            const double k = gamma*gamma/(gamma+1)*along - gamma;
            n_l   = (n_l   + k*velocity[0])*shift;
            n_th  = (n_th  + k*velocity[1])*shift;
            n_phi = (n_phi + k*velocity[2])*shift;
        }
        if (doppler) *doppler = shift;

        // Effective r at observer
        const double r_obs_eff = p.teo ? teo_profile(l_obs,p.rho).r : dneg_profile(l_obs, p).r;
        const double sin_obs   = ::fabs(::sin(theta_obs));
        const double sin_obs_g = sin_obs > 1e-10 ? sin_obs : 1e-10;

        if (p.teo) {
            // Trace into the past in the locally nonrotating observer frame.
            const auto f = teo_fields(r_obs_eff,theta_obs,p);
            const double R = r_obs_eff*f.N, L = R*sin_obs_g*n_phi;
            return {l_obs,theta_obs,phi_obs,n_l,R*n_th,f.omega*L-f.N,L};
        }
        if (p.drag) {
            // As for Teo: into the past, for the observer with zero angular momentum.
            const double L = r_obs_eff*sin_obs_g*n_phi;
            return {l_obs,theta_obs,phi_obs,n_l,r_obs_eff*n_th,
                    p.drag->at(l_obs)*L-dneg_lapse(r_obs_eff,p),L,phi_obs};
        }
        // Covariant momenta: unit energy for the static observer, so E = N(camera),
        // 1 without a potential; null condition satisfied
        return {l_obs,
                theta_obs,
                phi_obs,
                n_l,                         // p_ℓ
                r_obs_eff * n_th,            // p_θ
                dneg_lapse(r_obs_eff, p),    // E
                r_obs_eff * sin_obs_g * n_phi};  // L = p_φ
    }
};
