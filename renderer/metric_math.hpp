#pragma once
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
};
} // namespace kt
#undef KT_METRIC_INLINE
