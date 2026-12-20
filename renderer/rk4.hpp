#pragma once
#include <type_traits>
#ifdef KT_USE_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace kt {
// Autonomous systems: only evolved coordinates belong in y. Conserved
// momenta and metric parameters stay in the chart-specific RHS functor.
// A boolean RHS may reject any stage before y is modified.
// Wormhole retains h*(1/6) rather than h/6 for bitwise reproducibility.
template<bool MultiplyReciprocal = false, int N, class RHS>
#if defined(KT_USE_KOKKOS)
KOKKOS_INLINE_FUNCTION
#elif defined(__CUDACC__)
__device__ inline
#else
inline
#endif
bool rk4_advance(double (&y)[N], double h, const RHS& rhs) {
    double stage[N], k1[N], k2[N], k3[N], k4[N];
    const auto evaluate = [&](const double* x, double* k) {
        if constexpr (std::is_void_v<decltype(rhs(x, k))>) {
            rhs(x, k);
            return true;
        } else {
            return rhs(x, k);
        }
    };
    if (!evaluate(y, k1)) return false;
    for (int i = 0; i < N; ++i) stage[i] = y[i] + 0.5*h*k1[i];
    if (!evaluate(stage, k2)) return false;
    for (int i = 0; i < N; ++i) stage[i] = y[i] + 0.5*h*k2[i];
    if (!evaluate(stage, k3)) return false;
    for (int i = 0; i < N; ++i) stage[i] = y[i] + h*k3[i];
    if (!evaluate(stage, k4)) return false;
    const double scale = MultiplyReciprocal ? h*(1.0/6.0) : h/6.0;
    for (int i = 0; i < N; ++i)
        y[i] += scale * (k1[i] + 2.0*k2[i] + 2.0*k3[i] + k4[i]);
    return true;
}
} // namespace kt
