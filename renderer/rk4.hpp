#pragma once
#ifdef KT_USE_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace kt {
// Autonomous systems: only evolved coordinates belong in y. Conserved
// momenta and metric parameters stay in the chart-specific RHS functor.
template<int N, class RHS>
#if defined(KT_USE_KOKKOS)
KOKKOS_INLINE_FUNCTION
#elif defined(__CUDACC__)
__device__ inline
#else
inline
#endif
void rk4_advance(double (&y)[N], double h, const RHS& rhs) {
    double stage[N], k1[N], k2[N], k3[N], k4[N];
    rhs(y, k1);
    for (int i = 0; i < N; ++i) stage[i] = y[i] + 0.5*h*k1[i];
    rhs(stage, k2);
    for (int i = 0; i < N; ++i) stage[i] = y[i] + 0.5*h*k2[i];
    rhs(stage, k3);
    for (int i = 0; i < N; ++i) stage[i] = y[i] + h*k3[i];
    rhs(stage, k4);
    for (int i = 0; i < N; ++i)
        y[i] += h/6.0 * (k1[i] + 2.0*k2[i] + 2.0*k3[i] + k4[i]);
}
} // namespace kt
