#pragma once
#ifdef KT_USE_KOKKOS
#include <Kokkos_Core.hpp>
#else
#include <cmath>
#endif

namespace kt {
template<class Real>
#ifdef KT_USE_KOKKOS
KOKKOS_INLINE_FUNCTION
#elif defined(__CUDACC__)
__host__ __device__ inline
#else
inline
#endif
Real ks_radius(Real x, Real y, Real z, Real a) {
#ifdef KT_USE_KOKKOS
    using Kokkos::sqrt;
#else
    using std::sqrt;
#endif
    const Real a2 = a*a;
    const Real b = x*x + y*y + z*z - a2;
    return sqrt(Real(0.5)*(b + sqrt(b*b + Real(4)*a2*z*z)));
}
}
