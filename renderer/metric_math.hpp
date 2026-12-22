#pragma once
#include "ks_radius.hpp"
#include <cmath>
#if defined(KT_USE_KOKKOS)
#include <Kokkos_Core.hpp>
#define KT_METRIC_INLINE KOKKOS_INLINE_FUNCTION
#elif defined(__CUDACC__)
#define KT_METRIC_INLINE __host__ __device__ inline
#else
#define KT_METRIC_INLINE inline
#endif

namespace kt {
struct MetricMath {
    double M, a, Q, Lambda;

    /// ρ² = r² + a² cos²θ
    KT_METRIC_INLINE double Sigma(double r, double theta) const {
        double ct = ::cos(theta);
        return r*r + a*a*ct*ct;
    }

    /// Δ_r = (r²+a²)(1 − Λr²/3) − 2Mr + Q²
    KT_METRIC_INLINE double Delta_r(double r) const {
        return (r*r + a*a) * (1.0 - Lambda*r*r/3.0) - 2.0*M*r + Q*Q;
    }

    /// Δ_θ = 1 + (Λa²/3) cos²θ   (= 1 for Λ=0)
    KT_METRIC_INLINE double Delta_theta(double theta) const {
        double ct = ::cos(theta);
        return 1.0 + Lambda*a*a*ct*ct/3.0;
    }

    /// Ξ = 1 + Λa²/3             (= 1 for Λ=0)
    KT_METRIC_INLINE double Xi() const { return 1.0 + Lambda*a*a/3.0; }

    // ── BL covariant  g_μν ────────────────────────────────────
    //
    //  ds² = [−Δ_r + Δ_θ a²s²]/(ρ²Ξ²) dt²
    //       + 2 a s² [Δ_r − Δ_θ(r²+a²)]/(ρ²Ξ²) dt dφ
    //       + ρ²/Δ_r dr² + ρ²/Δ_θ dθ²
    //       + s² [Δ_θ(r²+a²)² − Δ_r a²s²]/(ρ²Ξ²) dφ²
    //  (s² ≡ sin²θ)
    KT_METRIC_INLINE void covariant_BL(double r, double theta, double g[4][4]) const {
        const double sig  = Sigma(r, theta);
        const double dr   = Delta_r(r);
        const double dth  = Delta_theta(theta);
        const double xi2  = Xi()*Xi();
        const double st   = ::sin(theta);
        const double st2  = st*st;
        const double r2a2 = r*r + a*a;
        const double pre  = sig*xi2;   // common denominator

        for (int i=0;i<4;i++) for (int j=0;j<4;j++) g[i][j]=0.0;

        g[0][0] = (-dr + dth*a*a*st2) / pre;
        g[0][3] = g[3][0] = a*st2*(dr - dth*r2a2) / pre;
        g[1][1] = sig/dr;
        g[2][2] = sig/dth;
        g[3][3] = st2*(dth*r2a2*r2a2 - dr*a*a*st2) / pre;
    }

    // ── BL contravariant  g^μν ────────────────────────────────
    //
    //  Derived analytically; det of (t,φ) block = −Δ_r Δ_θ s²/Ξ⁴
    //
    //  g^tt   = −Ξ² [Δ_θ(r²+a²)² − Δ_r a²s²] / (ρ² Δ_r Δ_θ)
    //  g^tφ   =  Ξ² a [Δ_r − Δ_θ(r²+a²)]     / (ρ² Δ_r Δ_θ)
    //  g^rr   = Δ_r / ρ²
    //  g^θθ   = Δ_θ / ρ²
    //  g^φφ   =  Ξ² [Δ_r − Δ_θ a²s²]          / (ρ² Δ_r Δ_θ s²)
    KT_METRIC_INLINE void contravariant_BL(double r, double theta, double gUU[4][4]) const {
        const double sig  = Sigma(r, theta);
        const double dr   = Delta_r(r);
        const double dth  = Delta_theta(theta);
        const double xi2  = Xi()*Xi();
        const double st   = ::sin(theta);
        const double st2  = st*st;
        const double r2a2 = r*r + a*a;
        const double pre  = sig*dr*dth; // common denominator (before Ξ²)

        for (int i=0;i<4;i++) for (int j=0;j<4;j++) gUU[i][j]=0.0;

        gUU[0][0] = -xi2*(dth*r2a2*r2a2 - dr*a*a*st2) / pre;
        gUU[0][3] = gUU[3][0] = a*xi2*(dr - dth*r2a2) / pre;
        gUU[1][1] = dr/sig;
        gUU[2][2] = dth/sig;
        if (st2 > 1e-14)
            gUU[3][3] = xi2*(dr - dth*a*a*st2) / (pre*st2);
    }

    KT_METRIC_INLINE double hamiltonian(double r, double theta,
                       double pr, double ptheta,
                       double pt, double pphi) const {
        double gUU[4][4];
        contravariant_BL(r, theta, gUU);
        return 0.5*(  gUU[0][0]*pt*pt
                    + 2.0*gUU[0][3]*pt*pphi
                    + gUU[1][1]*pr*pr
                    + gUU[2][2]*ptheta*ptheta
                    + gUU[3][3]*pphi*pphi);
    }

    KT_METRIC_INLINE double phi_velocity(double r, double theta, double pt, double pp) const {
        double g[4][4];
        contravariant_BL(r, theta, g);
        return g[3][0]*pt + g[3][3]*pp;
    }

    KT_METRIC_INLINE void rhs_BL(double r, double theta, double pr, double pth,
                                 double pt, double pp, double& dr, double& dth,
                                 double& dpr, double& dpth) const {
        double g[4][4];
        contravariant_BL(r, theta, g);
        dr = g[1][1]*pr;
        dth = g[2][2]*pth;
        const double er = 1e-5 * ::fmax(::fabs(r), 0.01);
        const double et = 1e-6;
        dpr = -(hamiltonian(r+er, theta, pr, pth, pt, pp)
              - hamiltonian(r-er, theta, pr, pth, pt, pp))/(2.0*er);
        dpth = -(hamiltonian(r, theta+et, pr, pth, pt, pp)
               - hamiltonian(r, theta-et, pr, pth, pt, pp))/(2.0*et);
    }

    KT_METRIC_INLINE double keplerian_omega(double r, double sense) const {
        if (::fabs(Lambda) < 1e-15 && ::fabs(Q) < 1e-15) {
            // Exact Kerr formula: Omega = s sqrt(M) / (r^3/2 + s a sqrt(M)),
            // s the orbit's sense in phi.
            const double s  = sense;
            const double sq = ::sqrt(::fmax(M, 0.0));
            const double den = r*::sqrt(r) + s*a*sq;
            if (::fabs(den) < 1e-14) return 0.0;
            return -s * sq / den;
        }
        // General KNdS: metric-derivative quadratic via central differences
        const double eps = 1e-5 * ::fmax(r, M);
        double gp[4][4], gm[4][4];
        covariant_BL(r + eps, 1.57079632679489661923, gp);
        covariant_BL(r - eps, 1.57079632679489661923, gm);
        const double dg_tt   = (gp[0][0] - gm[0][0]) / (2.0*eps);
        const double dg_tph  = (gp[0][3] - gm[0][3]) / (2.0*eps);
        const double dg_phph = (gp[3][3] - gm[3][3]) / (2.0*eps);
        const double disc = dg_tph*dg_tph - dg_tt*dg_phph;
        if (disc < 0.0 || ::fabs(dg_phph) < 1e-20) return 0.0;
        const double sq = ::sqrt(disc);
        // Ω_+ orbits towards +φ, Ω_− towards −φ: the root of the disk's sense.
        const double Omega_K = (sense > 0.0)
            ? (-dg_tph + sq) / dg_phph
            : (-dg_tph - sq) / dg_phph;
        return -Omega_K;  // convention: disk_redshift uses Omega = -keplerian_omega
    }

    KT_METRIC_INLINE double frequency_shift(double r, double pt, double pphi,
                                            double observer_frequency, double omega) const {
        double metric[4][4];
        covariant_BL(r, 1.57079632679489661923, metric);
        const double d2 = -(metric[0][0] + 2.0*metric[0][3]*omega
                            + metric[3][3]*omega*omega);
        const double ut = 1.0/::sqrt(::fmax(d2, 1e-8));
        const double emitted_frequency = -(pt + omega*pphi)*ut;
        const double shift = observer_frequency/::fmax(emitted_frequency, 1e-8);
#ifdef KT_USE_KOKKOS
        if (!Kokkos::isfinite(shift)) return 0.0;
#else
        if (!std::isfinite(shift)) return 0.0;
#endif
        return ::fmax(0.0, ::fmin(shift, 6.0));
    }

    // Cartesian Kerr-Schild chart (Lambda = 0).
    KT_METRIC_INLINE double H_KS(double r, double rho2) const {
        return (2.0*M*r - Q*Q) / rho2;
    }

    KT_METRIC_INLINE static void null_covector(double X, double Y, double Z,
                              double r, double a_spin,
                              int sign,   // +1 ingoing, −1 outgoing
                              double l[4]) {
        const double r2a2 = r*r + a_spin*a_spin;
        const double sa   = double(sign) * a_spin;  // ±a
        l[0] =  double(sign);
        l[1] = (r*X + sa*Y) / r2a2;
        l[2] = (r*Y - sa*X) / r2a2;
        l[3] =  Z / r;
    }

    KT_METRIC_INLINE void contravariant_KS(double /*T*/, double X, double Y, double Z,
                          bool ingoing, double gUU[4][4]) const {
        const double r    = ks_radius(X, Y, Z, a);
        const double rho2 = r*r + a*a*Z*Z/(r*r);
        const double H    = H_KS(r, rho2);
        double l[4];
        null_covector(X, Y, Z, r, a, ingoing ? +1 : -1, l);

        // l^a = η^ab l_b  →  l^T = -l[0], l^i = +l[i]
        const double lU[4] = {-l[0], l[1], l[2], l[3]};

        for (int i=0;i<4;i++) for (int j=0;j<4;j++) gUU[i][j]=0.0;
        gUU[0][0]=-1.0; gUU[1][1]=1.0; gUU[2][2]=1.0; gUU[3][3]=1.0;
        for (int mu=0;mu<4;mu++)
            for (int nu=0;nu<4;nu++)
                gUU[mu][nu] -= H * lU[mu] * lU[nu];
    }

    KT_METRIC_INLINE double hamiltonian_KS(double T, double X, double Y, double Z,
                          const double p[4], bool ingoing) const {
        double gUU[4][4];
        contravariant_KS(T, X, Y, Z, ingoing, gUU);
        double H = 0.0;
        for (int mu=0;mu<4;mu++)
            for (int nu=0;nu<4;nu++)
                H += gUU[mu][nu]*p[mu]*p[nu];
        return 0.5*H;
    }
};

// Retain each backend's contraction order when evaluating H at fixed momentum.
template<class Hamiltonian>
#if defined(__CUDACC__) && !defined(KT_USE_KOKKOS)
__device__ inline
#else
KT_METRIC_INLINE
#endif
void rhs_KS(const double g[4][4], double X, double Y, double Z,
            double pT, double pX, double pY, double pZ, const Hamiltonian& H,
            double& dX, double& dY, double& dZ, double& dpX, double& dpY, double& dpZ) {
    dX = g[1][0]*pT + g[1][1]*pX + g[1][2]*pY + g[1][3]*pZ;
    dY = g[2][0]*pT + g[2][1]*pX + g[2][2]*pY + g[2][3]*pZ;
    dZ = g[3][0]*pT + g[3][1]*pX + g[3][2]*pY + g[3][3]*pZ;
    const double ex = 1e-5*(::fabs(X)+0.1);
    const double ey = 1e-5*(::fabs(Y)+0.1);
    const double ez = 1e-5*(::fabs(Z)+0.1);
    dpX = -(H(X+ex,Y,Z) - H(X-ex,Y,Z))/(2.0*ex);
    dpY = -(H(X,Y+ey,Z) - H(X,Y-ey,Z))/(2.0*ey);
    dpZ = -(H(X,Y,Z+ez) - H(X,Y,Z-ez))/(2.0*ez);
}
} // namespace kt
#undef KT_METRIC_INLINE
