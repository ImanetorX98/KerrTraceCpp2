#pragma once
#include "ray_inline.hpp"
#include "ks_radius.hpp"
#include <cmath>

namespace kt {
KT_RAY_INLINE void BL_to_KS_spatial(double r, double theta, double phi,
                              double a_spin,
                              double& X, double& Y, double& Z) {
    // Standard Kerr-Schild embedding:
    //   X = √(r²+a²) sinθ cos(φ − arctan(a/r))
    //   Y = √(r²+a²) sinθ sin(φ − arctan(a/r))
    //   Z = r cosθ
    // Equivalently (avoiding arctan):
    //   X = sinθ (r cosφ − a sinφ)   [standard Kerr-Schild embedding]
    //   Y = sinθ (r sinφ + a cosφ)
    //   Z = r cosθ
    // Note: X²+Y² = (r²+a²)sin²θ  ✓
    const double st = ::sin(theta), ct = ::cos(theta);
    const double sf = ::sin(phi),   cf = ::cos(phi);
    X = st*(r*cf - a_spin*sf);
    Y = st*(r*sf + a_spin*cf);
    Z = r*ct;
}

/// KS (X, Y, Z)  →  BL (r, θ, φ)
KT_RAY_INLINE void KS_to_BL_spatial(double X, double Y, double Z,
                              double a_spin,
                              double& r, double& theta, double& phi) {
    r     = ks_radius(X, Y, Z, a_spin);
    double Zr = Z/r;
    theta = ::acos(Zr < -1.0 ? -1.0 : Zr > 1.0 ? 1.0 : Zr);
    // Derived from:  X = sinθ(r cosφ − a sinφ),  Y = sinθ(r sinφ + a cosφ)
    // X*r + Y*a = sinθ(r²+a²) cosφ
    // Y*r − X*a = sinθ(r²+a²) sinφ
    double st_val = ::sqrt(::fmax(1.0 - Z*Z/(r*r), 0.0));
    double r2a2   = r*r + a_spin*a_spin;
    if (st_val > 1e-10) {
        double cf_val = (X*r + Y*a_spin) / (st_val * r2a2);
        double sf_val = (Y*r - X*a_spin) / (st_val * r2a2);
        phi = ::atan2(sf_val, cf_val);
    } else {
        phi = 0.0;
    }
}

KT_RAY_INLINE bool solve_3x3(const double A_in[3][3], const double b_in[3], double x[3],
                              double pivot_floor = 1e-14) {
    double A[3][4] = {
        {A_in[0][0], A_in[0][1], A_in[0][2], b_in[0]},
        {A_in[1][0], A_in[1][1], A_in[1][2], b_in[1]},
        {A_in[2][0], A_in[2][1], A_in[2][2], b_in[2]},
    };

    for (int col = 0; col < 3; ++col) {
        int piv = col;
        double best = ::fabs(A[piv][col]);
        for (int r = col + 1; r < 3; ++r) {
            const double v = ::fabs(A[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < pivot_floor) return false;
        if (piv != col) {
            for (int k = col; k < 4; ++k) {
                const double tmp = A[col][k];
                A[col][k] = A[piv][k];
                A[piv][k] = tmp;
            }
        }

        const double inv = 1.0 / A[col][col];
        for (int k = col; k < 4; ++k) A[col][k] *= inv;
        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            const double f = A[r][col];
            for (int k = col; k < 4; ++k) A[r][k] -= f * A[col][k];
        }
    }

    x[0] = A[0][3];
    x[1] = A[1][3];
    x[2] = A[2][3];
    return true;
}

} // namespace kt
