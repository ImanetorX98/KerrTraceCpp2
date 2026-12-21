#pragma once
#include "ray_inline.hpp"
#include <cmath>
#ifdef KT_USE_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace kt {
enum class StepPolicy { Affine, Wormhole, Mino, CudaAffine };

// err already includes the Richardson factor. Preserve the native CUDA
// backoff at the step floor and the separate Mino-time growth bounds.
template<StepPolicy P>
#if defined(KT_USE_KOKKOS)
KOKKOS_INLINE_FUNCTION
#elif defined(__CUDACC__)
__host__ __device__ inline
#else
inline
#endif
bool rk4_adjust(double& h, double err, double tol, double wormhole_limit = 50.0) {
#ifdef KT_USE_KOKKOS
    using Kokkos::isfinite;
    using Kokkos::pow;
#else
    using std::isfinite;
    using std::pow;
#endif
    constexpr double floor = 1e-10;
    if constexpr (P == StepPolicy::Mino) {
        if (!isfinite(err)) {
            h *= 0.5;
            return false;
        }
        if (err < tol) {
            const double scale = err > 1e-14 ? 0.9*pow(tol/err, 0.2) : 4.0;
            h *= fmin(4.0, scale);
            return true;
        }
        h *= fmax(0.1, 0.9*pow(tol/err, 0.25));
        return false;
    }
    const bool device = P == StepPolicy::CudaAffine;
    if (!isfinite(err)) {
        h = device || (isfinite(h) && h > floor) ? h*0.5 : 1e-6;
        h = fmax(floor, h);
        return false;
    }
    if (err < tol || h < floor) {
        const double limit = P == StepPolicy::Wormhole ? wormhole_limit : 100.0;
        double next = h * (err > 1e-14 ? 0.9*pow(tol/err, 0.2) : 4.0);
        if (!device && !isfinite(next)) next = h;
        h = fmax(floor, fmin(limit, next));
        return true;
    }
    const double half = h*0.5;
    double next = h*0.9*pow(tol/err, 0.25);
    if (!device && !isfinite(next)) next = half;
    h = fmax(floor, fmin(half, next));
    return false;
}

// Only commit the two-half-step state after all stages and the error test pass.
template<StepPolicy P, class State, class Step, class Norm>
KT_RAY_INLINE bool rk4_doubling(State& state, double& h, double tol, Step step, Norm norm, double wormhole_limit = 50.0) {
    State full = state, fine = state;
    if (!step(full, h) || !step(fine, h*0.5) || !step(fine, h*0.5)) {
        h *= 0.5;
        return false;
    }
    if (!rk4_adjust<P>(h, norm(full, fine)/15.0, tol, wormhole_limit)) return false;
    state = fine;
    return true;
}
} // namespace kt
