#!/usr/bin/env bash
# Run from the repository root with a local Kokkos 4.7.01 checkout.
set -euo pipefail
mode=${1:-}
src=$(cd "${KOKKOS_SRC:-kokkos-src}" && pwd)
root="$PWD/build-kokkos-$mode"
common=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17)
backend=(-DKokkos_ENABLE_OPENMP=ON)
targets=(kerr_tracer kerrtrace_kokkos_radius kerrtrace_core_tests)
case "$mode" in
  cuda)
    common+=("-DCMAKE_CXX_COMPILER=$src/bin/nvcc_wrapper")
    backend+=(-DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_AMPERE80=ON)
    require=ON ;;
  openmp)
    backend+=(-DKokkos_ENABLE_CUDA=OFF)
    targets+=(kerrtrace_wormhole_disks kerrtrace_teo_tests kerrtrace_audit_regression kerrtrace_golden_regression)
    require=OFF ;;
  *) echo "usage: $0 cuda|openmp" >&2; exit 2 ;;
esac
cmake -S "$src" -B "$root/lib" "${common[@]}" "${backend[@]}" \
  -DKokkos_ENABLE_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$root/install"
cmake --build "$root/lib" --target install -j2
cmake -S . -B "$root/app" "${common[@]}" -DCMAKE_PREFIX_PATH="$root/install" \
  -DKERRTRACE_NATIVE_ARCH=OFF -DKERRTRACE_KOKKOS=ON -DBUILD_TESTING=ON \
  -DUSE_METAL=OFF -DUSE_CUDA=OFF -DKERRTRACE_REQUIRE_KOKKOS_CUDA="$require"
cmake --build "$root/app" --target "${targets[@]}" -j2
if [[ $mode == openmp ]]; then
  ctest --test-dir "$root/app" --output-on-failure --no-tests=error \
    -R '^kerrtrace\.(core|teo|wormhole_disks|kokkos_radius|kokkos_charts|audit|golden|cli)$'
fi
