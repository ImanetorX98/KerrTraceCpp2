// ============================================================
//  main.cpp — KNdS relativistic ray-tracer
//
//  Pipeline (two-phase separation):
//    Phase 1 – Geodesic tracing  → GeoPixel buffer (+ optional .kgeo file)
//    Phase 2 – Colorization      → RGB image (loads GeoPixel buffer)
//
//  Modes:
//    Single frame    ./kerr_tracer [--720p] [--theta 80] ...
//    Geo only        ./kerr_tracer --geo-only [--geo-file out/foo.kgeo]
//    Color only      ./kerr_tracer --color-only out/foo.kgeo [--exposure 1.5]
//    NumPy export    any of the above + --npy out/foo  -> out/foo.npy + out/foo.json
//    Animation       ./kerr_tracer --anim --frames 120 --orbits 1 --720p
// ============================================================
// Vendored: its warnings are not ours to fix (partial initialisers, sprintf).
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#pragma GCC diagnostic pop

#include "renderer/cli.hpp"

#ifdef KT_REQUIRE_NVCC
#if !defined(__NVCC__) || !defined(KOKKOS_ENABLE_CUDA)
#error "Use nvcc_wrapper with a CUDA-enabled Kokkos installation"
#endif
static_assert(std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::Cuda>,
              "Kokkos KS kernels must target CUDA");
#endif

#ifndef KERRTRACE_NO_MAIN
int main(int argc, char** argv) {
    try {
#ifdef KT_USE_KOKKOS
        Kokkos::ScopeGuard guard;
        std::cerr << "Kokkos host: " << Kokkos::DefaultHostExecutionSpace::name() << "\n";
#endif
        return run_cli(argc, argv);
    }
    catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }
}
#endif
