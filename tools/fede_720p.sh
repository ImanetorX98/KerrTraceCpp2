#!/usr/bin/env bash
# Run from a checkout already configured by tools/check_kokkos.sh cuda.
set -euo pipefail
cd "$(dirname "$0")/.."
build=build-kokkos-cuda/app
if [[ ! -f "$build/CMakeCache.txt" ]]; then
    bash tools/check_kokkos.sh cuda
fi
export OMP_NUM_THREADS=4 OMP_PROC_BIND=false
python3 -c 'from PIL import Image'
nvidia-smi --query-gpu=name,driver_version --format=csv
cmake --build "$build" -j2 --target kerr_tracer kerrtrace_kokkos_radius kerrtrace_core_tests
ctest --test-dir "$build" --output-on-failure --no-tests=error -R '^kerrtrace\.(core|kokkos_radius)$'
out=$(mktemp -d "$PWD/Fede-720p-XXXXXX")
git rev-parse HEAD > "$out/commit.txt"
nvidia-smi --query-gpu=name,driver_version --format=csv > "$out/gpu.csv"
root=$PWD
cd "$out"
python3 "$root/tools/benchmark_kokkos.py" "$root/$build/kerr_tracer" --extended --size 1280 720 --runs 3 | tee summary.log
tar -czf "$out.tar.gz" -C "$out" .
echo "Invia questo archivio: $out.tar.gz"
