#pragma once
#include <cstddef>
#include <string>
#include <vector>
#ifdef KT_USE_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace kt {
// Borrow storage only for synchronous row loops. The vector must not move
// or resize until parallel_rows returns (including its host fence).
template<class T>
auto host_view(T* data, std::size_t count) {
#ifdef KT_USE_KOKKOS
    using View = Kokkos::View<T*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    return View(data, count);
#else
    (void)count;
    return data;
#endif
}

// Private scratch arrays do not cross the renderer's vector-based API.
// Both paths value-initialize elements (in particular, accumulation starts at zero).
template<class T>
auto host_scratch(const char* label, std::size_t count) {
#ifdef KT_USE_KOKKOS
    return Kokkos::View<T*, Kokkos::HostSpace>(std::string(label), count);
#else
    (void)label;
    return std::vector<T>(count);
#endif
}
} // namespace kt
