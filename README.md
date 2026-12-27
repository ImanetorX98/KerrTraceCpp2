# KerrTraceCpp2

Relativistic ray tracer for Kerr / Kerr-Newman / Kerr-de Sitter black holes.

The project integrates null geodesics and renders thin accretion disks with
relativistic effects (Doppler boosting, gravitational redshift, lensing).
It includes CPU and GPU backends, plus a basic web UI.

## Features

- Boyer-Lindquist (BL) and Kerr-Schild (KS) chart support
- Adaptive geodesic integration (`RK4` step-doubling, optional `DOPRI5`)
- Thin accretion-disk shading with redshift and temperature mapping
- Ray-bundle mode for magnification-aware rendering
- GPU backends:
  - Metal (`gpu/metal`) on macOS
  - CUDA (`gpu/cuda`) on NVIDIA platforms
- CLI renderer + Node/Angular UI
- Regression tests for physics, bundles, CLI/I/O, CPU/CUDA math and Metal

## Repository Layout

- `main.cpp`: entry point; the renderer lives in `renderer/` (CLI, render pipeline, tracers, backend planning)
- `knds_metric.hpp`: metric and chart transforms
- `geodesic.hpp`: Hamiltonian RHS and integrators
- `camera.hpp`: camera model and initial ray setup
- `ray_bundle.hpp`: Jacobi/ray-bundle machinery
- `render_data.hpp`: shared geometry records and validated KGEO I/O
- `gpu/metal/*`: Metal backend
- `gpu/cuda/*`: CUDA backend
- `frontend/`, `server/`: web UI and API layer
- `tests/`: regression and geometry tests

Developer documentation (Italian): [architecture and workflow](docs/ARCHITETTURA.md),
[physics and conventions](docs/FISICA.md), [roadmap and status](docs/ROADMAP.md),
[open issues](docs/OPEN-ISSUES.md).

## Install (Homebrew)

```bash
brew install imanetorx98/kerrtracecpp2/kerrtracecpp2
# or: brew tap imanetorx98/kerrtracecpp2 && brew install kerrtracecpp2
kerr_tracer --a 0.9 --theta 80 --white-hole --disk-out 0   # writes the PNG in the current directory
brew upgrade kerrtracecpp2                                  # later, for a new version
```

On macOS it builds the Metal version (falling back to the CPU where a feature
needs it); on Linux the CPU one. Images go to the current directory, or to
`--out-dir` / `$KERRTRACE_OUT_DIR`. The formula lives in
[ImanetorX98/homebrew-kerrtracecpp2](https://github.com/ImanetorX98/homebrew-kerrtracecpp2).
From a checkout, `cmake --install build --prefix <dir>` installs the same files.

## Install (Ubuntu / Debian)

Each release has `.deb` packages for amd64 and arm64 (Ubuntu 22.04 and newer):

```bash
sudo apt install ./kerrtracecpp2_0.6.0_amd64.deb   # downloaded from the release page
```

CPU build (OpenMP); images go to the current directory, or `--out-dir`.

## Prebuilt binaries

Each release also has ready-to-run archives, no compiler needed:
`kerrtracecpp2-<version>-macos-arm64.tar.gz` (Metal, macOS 13+),
`-linux-x86_64` and `-linux-arm64` (glibc 2.35+: Ubuntu 22.04+, Debian 12+).

```bash
tar -xzf kerrtracecpp2-*-macos-arm64.tar.gz
xattr -dr com.apple.quarantine kerrtracecpp2-*/     # macOS, after a browser download
./kerrtracecpp2-*/bin/kerr_tracer --a 0.9 --theta 80 --disk-interstellar --custom-res 640 360
```

Images go to the current directory. On Linux the OpenMP runtime is needed
(`sudo apt install libgomp1`, usually present). Keep `bin/` and `share/`
together: the Metal shader is read from `share/kerrtrace/`.

## Build it yourself

Building from source takes a C++17 compiler, CMake 3.18 or newer and Git. No
other libraries: images are read and written with the bundled `stb` headers.

### 1. Prerequisites

| Platform | Install |
|---|---|
| macOS (Apple Silicon) | `xcode-select --install`, then `brew install cmake` (native Homebrew in `/opt/homebrew`, see [below](#apple-silicon-use-a-native-arm64-toolchain)) |
| Ubuntu 22.04+ / Debian | `sudo apt install build-essential cmake git` |
| Linux + NVIDIA | the above, plus the CUDA Toolkit (`nvcc` on `PATH`) for `-DUSE_CUDA=ON` |
| Windows | not tested; WSL2 with the Ubuntu steps is the suggested route |

### 2. Clone and build

```bash
git clone https://github.com/ImanetorX98/KerrTraceCpp2.git
cd KerrTraceCpp2
cmake -S . -B build -DUSE_METAL=ON     # macOS; on Linux omit -DUSE_METAL=ON
cmake --build build --parallel
```

This builds `build/kerr_tracer`, `build/kgeo_to_npy` and the tests in well under
a minute on a recent machine. Optimisation (`-O3`) is always on; no build type
is needed. On Linux the CPU renderer uses OpenMP when the compiler has it (GCC
does).

### 3. First render

```bash
./build/kerr_tracer --a 0.9 --theta 80 --disk-interstellar \
    --bg assets/backgrounds/sfondo1.jpg --custom-res 640 360
```

The last line, `Saved: ...`, gives the PNG's path: by default `out/` inside the
repository (created when needed). `--out-dir DIR` or `KERRTRACE_OUT_DIR=DIR`
choose another directory. `Backend used:` says whether the frame ran on Metal,
CUDA or the CPU. Without `--custom-res` the frame is 1920×1080. More flags are in
the [CLI quick start](#cli-quick-start).

The sky is black unless `--bg` gives an image. `assets/backgrounds/` has a few
to start with; any PNG or JPG works, best an equirectangular (2:1) 360° panorama.
`--bg-mirror` repeats a photo that is not a full panorama mirrored over the other
half of the sky, and a Radiance `.hdr` sky is read as light (`--sky-exposure`).

### 4. Check the build

```bash
ctest --test-dir build --output-on-failure
```

The suite checks the physics, the CLI and file formats, and on macOS the Metal
kernels against the CPU. Metal tests report **Skipped** where no usable GPU is
available (virtual machines, CI). More in [Tests](#tests).

The program can also check itself, without the test suite. In about ten seconds

```bash
./build/kerr_tracer --verify
```

compares the rays it traces with known results: the shadow of a black hole
(at rest, charged, with a cosmological constant, spinning), the last stable
orbit, the bending of light, where rays land on the disk and with what frequency
shift, the constants of motion, a wormhole's mouth and, with Metal, the GPU
against the CPU. Each line gives the value found, the value expected, the limit
and the source. `--verify-json FILE` saves the report (`-` prints only that);
the exit code is 0 if every check passes. The web UI runs the same command in
its **Verifica** tab. These are checks of the geometry, not of speed or of how
realistic the disk's light is.

### Build options

Pass them to the first `cmake` command as `-DNAME=VALUE`. Change options in a
fresh build directory (or delete `build/`) to avoid stale settings.

| Option | Default | Effect |
|---|---|---|
| `USE_METAL` | `OFF` | macOS: `kerr_tracer` uses Metal. When `OFF`, macOS still builds `kerr_tracer_metal` alongside the CPU `kerr_tracer` |
| `USE_CUDA` | `OFF` | NVIDIA: `kerr_tracer` uses CUDA (see [CUDA](#cuda)) |
| `KERRTRACE_KOKKOS` | `OFF` | experimental Kokkos scheduling, in its own build directory (see [Kokkos](#optional-kokkos-cpu-build)) |
| `KERRTRACE_NATIVE_ARCH` | `ON` | `-march=native`; turn `OFF` for a binary that runs on other machines |
| `KERRTRACE_OUT_DIR` | `<repo>/out` | default image directory; empty means the current directory |
| `BUILD_TESTING` | `ON` | build the test suite; `OFF` builds only the tools |
| `KERRTRACE_ALLOW_X86` | `OFF` | allow a deliberate x86_64 build on Apple Silicon |

`cmake --install build --prefix <dir>` installs `bin/kerr_tracer`,
`bin/kgeo_to_npy` and, with Metal, `share/kerrtrace/tracer.metal`. Each build
directory also gets `kerrtrace-binaries.json`, listing the binaries that
configuration builds and their backends. The render server picks its binaries
from these manifests, so an executable left over from an earlier configuration
is never used.

### Apple Silicon: use a native arm64 toolchain

Rosetta 2 is supported through macOS 27 and removed in macOS 28, so the build
must be arm64. The sources are architecture-neutral C++ and need no changes —
what matters is the toolchain.

The pitfall is that `cmake` may itself be an x86_64 binary running under
translation (the Intel Homebrew install in `/usr/local` is the usual culprit).
It then reports an x86_64 host and defaults the build to `-arch x86_64`. The
build pins `arm64` regardless and stops with "Refusing to build for 'x86_64' on
Apple Silicon" rather than emit an Intel binary, but check your tools anyway:

```bash
for t in cmake ctest git; do printf '%-6s %s\n' "$t" "$(lipo -archs "$(command -v $t)")"; done
```

Anything reporting `x86_64` alone will stop launching on macOS 28. Put the
native Homebrew prefix ahead of `/usr/local` in your `PATH`:

```bash
eval "$(/opt/homebrew/bin/brew shellenv)"   # add to ~/.zshrc
```

### CUDA

```bash
cmake -S . -B build -DUSE_CUDA=ON
cmake --build build --parallel
./build/kerr_tracer
```

Windows/Linux notes for CUDA builds:

- By default the project builds a fat binary for common architectures:
  `60;61;70;75;80;86;89`.
- You can override architectures explicitly:

```bash
cmake -S . -B build -DUSE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
```

- For maximum numerical fidelity (recommended for FP64-heavy runs), keep
  fast-math disabled (default). For speed-focused experiments you can enable it:

```bash
cmake -S . -B build -DUSE_CUDA=ON -DCUDA_ENABLE_FAST_MATH=ON
```

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Refusing to build for 'x86_64' on Apple Silicon` | `cmake` is an Intel binary: see [Apple Silicon](#apple-silicon-use-a-native-arm64-toolchain) |
| `USE_METAL requires macOS` | Metal exists only on macOS; drop `-DUSE_METAL=ON` |
| `Use a separate build directory for KERRTRACE_KOKKOS` | Kokkos cannot share a build with `USE_METAL` or `USE_CUDA` |
| `Info: Metal failed (Cannot load tracer.metal ...); using CPU.` | the binary was moved away from the sources: run it from `build/`, or install it with `cmake --install` |
| `Info: Metal failed (...); using CPU.` with another reason | no usable GPU (virtual machine, remote session); the CPU result is correct, only slower |
| `Info: ... using CPU fallback` | that feature (charged or Λ≠0 metrics, some solvers, ray bundles) has no GPU path yet; the CPU renders it |
| `Warning: cannot load background '...'` | wrong path, or a format `stb_image` cannot read; PNG, JPG and `.hdr` work |
| `Cannot write PNG file: ...` or `Error: filesystem error: ...` | the output directory is not writable: pass `--out-dir` |

## Local web UI

Build the renderer with CMake first. From the repository root, use Node 22.12+ and npm:

```bash
npm run setup  # first install or after lockfile changes
npm start
```

Open http://localhost:3001. One Node process serves Angular, /api and /ws.
Set PORT to change the port. For development, the separate Angular dev server
and its proxy remain available with npm start --prefix frontend.

## CLI Quick Start

### Single frame (KS chart)

```bash
./build/kerr_tracer --ks \
  --custom-res 1280 720 \
  --a 0.5 --charge 0 --lambda 0 \
  --r-obs 40 --disk-out 12 \
  --theta 80 --phi 0 --fov 45
```

On macOS Metal binary:

```bash
./build/kerr_tracer_metal --ks \
  --custom-res 1280 720 \
  --a 0.5 --charge 0 --lambda 0 \
  --r-obs 40 --disk-out 12 \
  --theta 80 --phi 0 --fov 45
```

Useful flags:

- `--ks` / `--bl` (or `--chart ks|bl`)
- `--bundles`
- `--dopri5` selects adaptive Dormand-Prince 5(4) for standard CPU BL and KS tracing. Standard single-ray CPU Kerr KS defaults to DOPRI5 at 1e-9. Use `--rk4` for the previous RK4 step-doubling default (1e-7). An explicit `--tol` overrides either tolerance. Other charts and GPU defaults are unchanged. The DNEG wormhole always uses DOP853 at 1e-9; only `--tol` applies to it.
- `--gpu-fp64` / `--cuda-fp64` (strict FP64 mode on GPU: on CUDA this enforces
  device FP64 capability checks; on Metal currently falls back to CPU)
- `--no-gpu-fp64` / `--no-cuda-fp64`
- `--solver-mode standard|semi-analytic|elliptic-closed`
- `--metal-kernel auto|unified|single|bundle` (Metal only)
- `--semi-analytic` / `--elliptic` (legacy alias for `--solver-mode semi-analytic`)
- `--elliptic-closed` (alias for `--solver-mode elliptic-closed`)
- `--bg <path>`
- `--bg-mirror` (background mirrored in longitude: the image covers half the
  sky and is repeated mirrored over the other half, so its left and right edges
  always meet. Use it with photos that are not seamless 2:1 360-degree
  panoramas, such as the images in `assets/backgrounds`)
- `--legacy-noise` (CPU only: the pre-v0.3 sin hash for the Interstellar/NASA
  disk texture, to reproduce older frames; the default integer hash gives the
  same bits on CPU and Metal)
- `--disk-temp-exponent q` (blackbody colour temperature `T ∝ (6M/r)^q`,
  default `0.75`, the thin-disk law; `0.5` reproduces frames made before 2026-11)
- `--disk-interstellar-ramp-exponent q` (Interstellar colour ramp placed by a
  temperature `T ∝ r^-q`, default `0.75`, keeping the white near the inner edge;
  `0` restores the old linear ramp)
- `--disk-edge f` (black hole: the disk's opacity fades to zero over the fraction
  `f` of its width at each rim, 0 to 0.5, default `0` = sharp rims. `0.25` removes
  the dark hard inner rim and shows the sky, or the disk again, behind it. Coloured
  on the CPU; not with `--bundles`. The wormhole's disks have `--wh-disk-edge`)
- `--disk-temperature K` (black hole: colour from the temperature of the disk's
  brightest ring, `T = K (F/F_peak)^(1/4) g`, 800 to 40000, as for the wormhole's
  disks: the temperature itself with Blackbody, a tint with the other palettes;
  default `0` = the palette's colours. The tint darkens: raise `--disk-brightness`)
- `--ring-order-view` (CPU and Metal: colour each disk pixel by its photon-ring order,
  0 direct image orange, 1 cyan, 2 magenta, 3+ white; prints the pixel counts)
- `--ring-tint` (CPU and Metal, diagnostic: shade normally, then recolour the photon-ring
  images, n=1 icy blue and n>=2 violet, at the same luminance)
- `--ring-refine K` (CPU, Kokkos and Metal: pixels on a boundary between ring orders,
  ~0.5% of a 720p frame, are traced again with KxK rays and their colours
  averaged; the sub-pixel n>=2 rings come out continuous instead of dotted.
  4 is a good default: ~+25% on the CPU, 0.3 s -> 1.1 s on Metal at 720p;
  1 = off)
- `--4k`, `--2k`, `--720p`, `--custom-res W H` (images up to 16K, 15360x8640; videos up to 4K)
- `--camera-path FILE` (animation along keyframes: a header line naming the
  columns `t` and any of `r theta phi look fov`, then one keyframe per line;
  see `assets/paths/wormhole_crossing.path`, which goes through the wormhole)
- `--camera-velocity R THETA PHI` (CPU and Metal: a camera moving at this
  velocity, in units of c; aberration and Doppler) and `--camera-top-speed B` (the
  same along a `--camera-path`, whose fastest point moves at B)
- `--time-scale T` (animations: one second of film lasts T units of M, one clock for
  the disks, for the sky beyond a spinning wormhole, which turns, and for the camera,
  whose speed then follows from its path; refused if it would outrun light)
- `--wh-disk-flow renew|rigid|wind` (wormhole: the gas shears the disks'
  texture, which is renewed as turbulence would, turned as one piece, or left to wind
  up into threads; `renew` with `--time-scale`, `wind` without) and `--wh-disk-time T`
  (stills too: how long the gas has been turning, in units of M; with `wind`, about 100
  gives the striped disk of NASA's visualisations)
- `--disk-flow renew|rigid|wind` and `--disk-time T` (the same for the black hole's disk,
  with `--disk-interstellar`, `--disk-nasa` or `--disk-radio`; shaded on the CPU)
- `--disk-radio` (black hole: the millimetre-wave light of hot, transparent gas, as in
  the Event Horizon Telescope's pictures; `--radio-index p` and `--radio-spectrum A`
  set its fall with radius and frequency), `--beam B` (the picture through a telescope
  whose beam is B units of M wide at half height) and `--camera-roll DEG` (the picture
  turned anticlockwise). The model compared with M87*:
  `--a 0.7 --theta 163 --r-obs 1000 --fov 1.9 --disk-out 30 --disk-sense 1 --disk-radio --disk-time 100 --beam 5.3 --camera-roll 108 --disk-brightness 3 --custom-res 800 800`
- `--motion-blur N` (animations: each frame is the mean of N instants, so it costs N
  frames; 8-16 for slow moves, more for fast ones; `auto` chooses N frame by frame from
  how far the camera's motion carries the picture, 8 to 256) and `--shutter F` (how much of a
  frame the shutter stays open, 0 to 1; 0.5 by default, as in film)
- `--wh-camera carried` (still frames past the throat, `--r-obs` < 0, as seen by
  a camera that came through it; `--camera-path` always uses it)

Experimental note:

- `semi-analytic` and `elliptic-closed` modes currently target Kerr BL
  (`Q=0`, `Lambda=0`) and are optional, never default.
- `semi-analytic` integrates the separated potentials in Mino time,
  second order (`r'' = R'/2`, `theta'' = Theta'/2`): same image as BL,
  about 4x faster on CPU and Metal.
- `elliptic-closed` uses a closed-form elliptic CPU path (Carlson/Jacobi)
  with per-ray fallback to separable stepping when constraints are not met.
- Metal executes `elliptic-closed` with a dedicated elliptic GPU path and
  per-ray fallback to semi-analytic when needed for robustness.
- CUDA currently routes `elliptic-closed` to CPU fallback.
- CUDA single-ray kernel uses native `double` precision arithmetic.
- Metal dispatch is adaptive-tiled for high resolutions (2K/4K). You can
  override tile rows with `KERR_METAL_TILE_ROWS=<n>` when tuning stability
  vs throughput.
- `--bundles` on Metal uses the CPU Jacobi pipeline, including disk/sky
  footprints and edge coverage. The older GPU bundle proxy lacks those filters.
- Metal also falls back to CPU for NASA/stratified palettes, KGEO export,
  transparency and emission controls absent from the shader. `Backend used:`
  reports the backend that completed the frame, including runtime fallbacks.
- CUDA traces geometry in double precision and shares CPU colorization and
  backgrounds. Its native path supports opaque blackbody, standard RK4, BL/KS
  and pure Kerr. Other configurations use an explicit CPU fallback.
- CPU scientific builds preserve NaN/Inf checks; Metal defaults to safe math.
  Redshift uses the finite static observer defined by the camera.
- Failed encoding preserves frames and returns an error. Successful encoding
  removes only the consumed frames, preserving other files in `--frames-dir`.
- Kernel entrypoints are selectable:
  - `auto` (default): picks `single` or `bundle` by mode
  - `unified`: legacy all-in-one kernel (`trace_pixel`)
  - `single`: force single-ray kernel
  - `bundle`: force ray-bundle kernel

Rendered frames are written under `out/`.

## Recommended Usage Cases

| Scenario | Recommended backend/mode | Why |
|---|---|---|
| Fast local preview on macOS | Metal + `standard` + BL/KS | Lowest latency when kernel is stable |
| Highest numerical robustness on macOS | CPU (`kerr_tracer`) | Full double precision path, stable fallback behavior |
| Windows/Linux NVIDIA quality runs | CUDA + `--gpu-fp64` | Native CUDA double path + strict FP64 capability check |
| Windows/Linux NVIDIA speed runs | CUDA (without `--gpu-fp64`) + optional `-DCUDA_ENABLE_FAST_MATH=ON` | Maximum throughput when minor precision loss is acceptable |
| Non-standard solver (`elliptic-closed`) | CPU | Current CUDA path falls back for this mode |

## Tests

```bash
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

On macOS the suite includes shader compilation and actual Metal/CPU render
comparisons. These tests report **Skipped** if no Metal device is accessible.
The user-circled Metal BL outer-edge step is corrected with analytic Hamiltonian
forces and a polar step limit. Its local discrepancy falls from 5 to 1 pixel at
640×360 and from 9 to 0 at 1280×720. The expanded contour matrix passes 102/108
checks; 2-pixel residuals on the thin inner ring remain in KS and high-resolution
BL, so the full contour test still fails. The other 11 tests pass, including a
native GPU force comparison against independent double-precision derivatives.
See [the correction and before/after validation](docs/METAL-BUMP-FIX-2026-09-09.md).
A skipped GPU test is not validation of the contour.

CUDA math and the actual tracing function also run as host C++ tests, but this
does not replace compiling with NVCC and testing on NVIDIA hardware.

The v0.2.34 corrections and reproducible before/after frames are documented in
[the audit validation report](docs/FIXES-2026-09-09.md). Existing v4 KGEO files
remain readable; retrace old geometry to obtain the corrected observer redshift.

KGEO v5 files describe themselves: byte order, record size, field schema and a
provenance block (metric or wormhole, camera, solver, tolerances, code
revision, and the colour settings that decide which rays pass through the
disk). `--color-only` warns when the current palette or those settings differ
from the ones the geometry was traced with. v4 files load with provenance
marked incomplete.

## CI

GitHub Actions workflow: `.github/workflows/ci.yml`

- builds on `ubuntu-latest` and `macos-latest`
- runs the test suite on push and pull request
- repeats the Ubuntu steps of [Build it yourself](#build-it-yourself) on a bare
  `ubuntu:22.04` container, so the documented prerequisites stay sufficient
- `sanitizers.yml`, run by hand from the Actions tab: the suite under
  ASan+UBSan (Linux, macOS) and ThreadSanitizer (macOS)
- `release-binaries.yml` and `package-deb.yml`: tarballs and `.deb` packages,
  attached to each published release

## License

This project is licensed under the MIT License.
See [LICENSE](LICENSE).

### Kokkos CUDA compile check (Ubuntu)

The Kokkos NVCC workflow builds the renderer, core tests and portable kernel
tests with nvcc_wrapper, CUDA 12.6.3, Kokkos 4.7.01 and an explicit Ampere
SM 80 target. It checks the binary with cuobjdump; it does not run CUDA.
The independent OpenMP job runs core, kernel, audit, golden and CLI tests.
The audit includes a host simulation of native CUDA, not a GPU execution.
The CUDA build rejects NVCC #20011-D and #20013-D host/device warnings.
The kernel test exercises the adaptive RK4 callbacks for both wormhole and
separable Kerr. It does not imply full GPU tracing for either chart.

From the repository root on Ubuntu 22.04 with Git, CMake, Make, g++,
Python 3 and the CUDA development toolkit on PATH:

```bash
git clone --branch 4.7.01 --depth 1 https://github.com/kokkos/kokkos.git ../kt-kokkos-src
export KOKKOS_SRC="$(cd ../kt-kokkos-src && pwd)"
bash tools/check_kokkos.sh cuda
cuobjdump --list-elf build-kokkos-cuda/app/kerr_tracer | grep sm_80
OMP_NUM_THREADS=4 OMP_PROC_BIND=false bash tools/check_kokkos.sh openmp
```

This is separate from USE_CUDA (native renderer). On compatible NVIDIA
hardware, run these additional checks; require CUDA in both the experimental
ray and phase 2 log lines, not merely a successful exit:

```bash
ctest --test-dir build-kokkos-cuda/app --output-on-failure -R '^kerrtrace\.(core|kokkos_radius)$'
build-kokkos-cuda/app/kerr_tracer --kokkos-rays --ks --dopri5 --disk-interstellar --disk-opacity 0.55 --disk-layers 2 --custom-res 256 144
```

For a same-binary comparison on NVIDIA hardware (Python 3 and Pillow):

    OMP_NUM_THREADS=4 OMP_PROC_BIND=false python3 tools/benchmark_kokkos.py build-kokkos-cuda/app/kerr_tracer

The baseline uses CPU tracing with Kokkos host scheduling. The other run
requires CUDA in both phases. Each RK4/DOPRI5 and opaque/two-layer scene
uses one warm-up pair and three measured pairs, alternating order. Results
include PNGs, logs and results.csv in a new kt-benchmark-* directory. Times
are renderer seconds excluding PNG export. RGB differences are reported,
not automatically accepted. For a host-only smoke test use the OpenMP
binary with --backend OpenMP --size 64 36 --runs 1.

### Optional Kokkos CPU build

With a C++17 Kokkos 4.7.01 installation built with OpenMP, use a separate
build tree outside the server's build discovery directories:

```bash
cmake -S . -B ../kt-host -DKERRTRACE_KOKKOS=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/path/to/kokkos/install
cmake --build ../kt-host --target kerr_tracer kerrtrace_kokkos_radius -j4
ctest --test-dir ../kt-host -R '^kerrtrace\.(kokkos_radius|cli)$' --output-on-failure
OMP_NUM_THREADS=4 ../kt-host/kerr_tracer --cpu --ks --custom-res 256 144
```

On macOS add `-DOpenMP_ROOT=/opt/homebrew/opt/libomp` if needed.
Kokkos schedules CPU rows in tracing and shading. Unmanaged HostSpace views
borrow geometry, RGB and radiance vectors until the row fence. Managed views
own supersampling and edge scratch buffers. CPU geometry export transfers
the traced vector after shading instead of copying it. The radius test runs a
portable kernel in the default execution space. Full tracing still uses host
memory and progress callbacks. Build native Metal and CUDA separately.

### Incomplete rays

CPU single-ray tracing and native CUDA distinguish step exhaustion (GeoPixel
code 4, magenta) from numerical failure (5, red). For a visible disk hit the
primary code stays 1; the continuation code is stored in _pad[1]. The CPU
colorizer marks these samples before filtering. The renderer logs nonzero
counts per trace pass, including refinement batches, not unique frame pixels.
These codes do not change the record size. Metal and Jacobi bundles have
separate tracing paths and do not yet provide these diagnostics.

### Portable ray inputs

`renderer/ray_frame.hpp` isolates the single-ray KS inputs from host objects.
`kt::KsFrame` is copied by value; angles are radians and offsets are in pixels.
Its initial ray is in BL coordinates. Cartesian KS dynamics assume Lambda = 0.
The CPU tracer uses the portable BL-to-KS initialization and covector transforms
in `renderer/ks_transform.hpp`. The disk crossing and first-event selection
in `renderer/ks_events.hpp` are separate from host palette visibility and
shading. The Kokkos math test exercises these helpers in the
configured execution space; it is not a full device renderer.

### Experimental Kokkos BL, KS and GKS rays

With the optional build above, run:

```sh
../kt-host/kerr_tracer --kokkos-rays --ks --dopri5 --disk-blackbody --custom-res 256 145
```

This opt-in path traces one complete KNdS geodesic per work item in
Kokkos, from camera initialization to disk, capture,
escape or a diagnostic outcome. Geometry returns to the host in tiles of
up to 64 rows. Use --rk4 instead for adaptive
step doubling. Tested on OpenMP, not validated on a GPU.

At any disk opacity all four palettes use Kokkos::DefaultExecutionSpace.
Visibility tests run inside the ray kernel. The allocation-free functions
in renderer/palette_math.hpp also compute linear HDR emission; the Kokkos
math test runs them in a parallel_for. No GPU parity claim is made for the
sine-based cell hash.

With --kokkos-rays, phase 2 also uses Kokkos::DefaultExecutionSpace for
single-ray BL and KS images. The kernel samples the sky directly for escaping rays and
visible backgrounds behind transparent disks. RGB and HDR use the same
bilinear taps as the CPU, including pole reflection and --bg-mirror.
HDR exposure is applied in linear light. The kernel borrows accessible host
storage or copies the active texture once per shading pass (3 bytes per
RGB texel or 12 per HDR texel), not once per 64-row tile.
It evaluates both disk hits, composites opacity,
and converts to display RGB. With --radiance it blends linear light and
can return the samples for host-side supersampling. Ring tint uses the
RGB path. Debug and ring-order views keep the reference colourizer.
The log line "Kokkos phase 2" identifies the actual execution space.

Empty tiles and faded edges let rays continue. With partial opacity the
kernel continues in BL coordinates as in the CPU reference. With two layers
it restarts before the first crossing, skips that crossing and looks for
a second disk hit before tracing to the sky or horizon. Neither leg requires
a host callback.
For example, replace --disk-blackbody above with
--disk-interstellar --disk-opacity 0.4 --disk-layers 2 or
--disk-stratified --disk-sigma 0.15 --disk-opacity 0.4.

Use --bl for numerical Boyer-Lindquist or --ks for Cartesian KS (Lambda=0).
As on CPU, --gks selects KS for charge alone and BL when |Lambda| > 1e-15.
For example: --kokkos-rays --gks --charge 0.2 --lambda 1e-6 --dopri5.
This is not a Cartesian KS implementation of nonzero Lambda.
For uncharged Kerr with Lambda=0, --bl --semi-analytic integrates in Mino
time and retries in numerical BL RK4 for translucent disks or failed steps.
--elliptic-closed works with BL or KS: each candidate is checked numerically
for horizon precedence. Only opaque Blackbody uses the direct disk radius;
other palettes and translucent disks retain the numerical result. The
fallback summary counts reasons, not the cost of numerical verification.
These solver extensions have been tested on OpenMP, not NVIDIA hardware.

Use Hermite intersections. For Kerr (Q = Lambda = 0), --white-hole enables
emission from the past horizon in both RGB and radiance modes. Use
--white-hole-temp and --white-hole-glow to control the source. Unsupported CLI combinations
are rejected. Omit --kokkos-rays for the usual tracer.

### Experimental Kokkos DNEG wormhole

The single-ray wormhole path shares the CPU integrators (DOP853 for DNEG, RK4 for Teo) and
selects the sky from the sign of the exit coordinate. Omit --bg-b to
reuse Universe A without a second texture upload. Example:

```sh
../kt-host/kerr_tracer --kokkos-rays --wormhole --r-obs 6 --theta 90 --fov 60 \
  --bg assets/backgrounds/sfondo5.jpg --bg-b assets/backgrounds/sfondo3.jpg \
  --radiance --custom-res 1280 720
```

### Experimental Kokkos Jacobi beams

Use `--kokkos-rays --bl --bundles --rk4` with the standard solver.
Both the full frame and the default colour-edge grid trace Jacobi beams
in the Kokkos execution space. Kokkos also filters the disk and sky over the beam footprint and
composites partially covered pixels. The host selects boundary pixels.
Kokkos averages the subpixel samples on the device. Beam edges and ring
refinement reuse the sky texture and filter weights from the main shading
pass; neither grid downloads intermediate sub-ray geometry. KS, DOPRI5, white holes, wormholes
and the optional geometry-edge mode are not supported with Kokkos beams.

### Kokkos photon-ring refinement

For example, use `--kokkos-rays --ks --dopri5 --ring-refine 2` or
`--kokkos-rays --bl --bundles --rk4 --ring-refine 3`. The host selects the
same eight-neighbour boundaries as the CPU. Kokkos traces, shades and
averages each selected pixel's grid after any beam-edge resampling. RGB
uses gamma-decoded colours; radiance averages light before tone mapping.
The geometry export retains the central ray. The DNEG wormhole does not
have disk ring orders and does not support this option.

### Benchmark esteso RTX 3060 (Ubuntu, 720p)

Dal checkout di KerrTraceCpp2, con CUDA Toolkit (nvcc), driver NVIDIA,
CMake, compilatore C++17 e Python 3 con Pillow. Se non hai la build
build-kokkos-cuda/app, imposta KOKKOS_SRC al percorso assoluto dei sorgenti
Kokkos 4.7.01 (default: kokkos-src nella root del repository).

```bash
git switch codex/kokkos-nvcc
git pull --ff-only origin codex/kokkos-nvcc
bash tools/fede_720p.sh
```

Lo script ricompila, esegue i test core e kokkos_radius e confronta CPU e
Kokkos CUDA su 13 scene a 1280x720, con riscaldamento e tre misure per backend.
Invia il file Fede-720p-*.tar.gz indicato alla fine: contiene commit, GPU,
driver, immagini, log e CSV. Controlla max_rgb_delta e pixels_gt10: il
completamento del benchmark non implica che le immagini siano identiche.

Per il solo benchmark dei wormhole rotanti, usa invece
`bash tools/fede_720p.sh --teo`. Confronta CPU e Kokkos CUDA a 720p:
profili sferico e originale, spin -0.1, 0, 0.1 e 0.5, 64 render inclusi
i riscaldamenti. Invia lo stesso tipo di archivio Fede-720p-*.tar.gz.
