#pragma once
#if defined(KT_USE_KOKKOS)
#include <Kokkos_Core.hpp>
#define KT_RAY_INLINE KOKKOS_INLINE_FUNCTION
#elif defined(__CUDACC__)
#define KT_RAY_INLINE __host__ __device__ inline
#else
#define KT_RAY_INLINE inline
#endif
