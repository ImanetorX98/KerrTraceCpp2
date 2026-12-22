#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  memory) sanitizer=address,undefined ;;
  threads) sanitizer=thread ;;
  *) echo "Usage: bash tools/sanitize.sh memory|threads" >&2; exit 2 ;;
esac
build=$(mktemp -d "${TMPDIR:-/tmp}/kerrtrace-$1.XXXXXXXX")
echo "Diagnostic build: $build"
flags=(-g -O1 -fno-omit-frame-pointer "-fsanitize=$sanitizer" -fno-sanitize-recover=all)
"${CXX:-c++}" -std=c++17 -pthread -I. "${flags[@]}" tests/concurrent_colorize.cpp -o "$build/concurrent"
"$build/concurrent"
if [[ $1 == memory ]]; then
  cmake -S . -B "$build" -DCMAKE_CXX_FLAGS="${flags[*]}" -DBUILD_TESTING=ON -DUSE_METAL=OFF -DUSE_CUDA=OFF
  cmake --build "$build" --parallel 2 --target kerrtrace_core_tests kerrtrace_filter_regression kerrtrace_radiance_regression
  ctest --test-dir "$build" --output-on-failure --no-tests=error -R '^kerrtrace\.(core|filter|radiance)$'
fi
