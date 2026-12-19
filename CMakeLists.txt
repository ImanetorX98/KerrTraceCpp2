cmake_minimum_required(VERSION 3.18)

# ── Apple Silicon: build arm64, never Rosetta ─────────────────
# Rosetta 2 is supported through macOS 27 and removed in macOS 28, so an x86_64
# build of this project would simply stop launching. The project's own sources
# are architecture-neutral C++ -- what decides the output architecture is the
# toolchain, and that is what needs guarding.
#
# The trap: cmake itself may be an x86_64 binary running under translation (the
# Intel Homebrew one in /usr/local is a common case). CMake then believes it is
# on an x86_64 host and defaults the build to "-arch x86_64", silently producing
# a Rosetta-dependent binary. hw.optional.arm64 reports the truth even under
# translation, so ask the hardware rather than the process.
# Must run before project() so the compiler checks target the right architecture.
set(KT_HW_ARM64 OFF)
if(EXISTS "/usr/sbin/sysctl")
    execute_process(COMMAND /usr/sbin/sysctl -in hw.optional.arm64
                    OUTPUT_VARIABLE _kt_sysctl_arm64
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET)
    if(_kt_sysctl_arm64 STREQUAL "1")
        set(KT_HW_ARM64 ON)
    endif()
endif()

if(KT_HW_ARM64 AND NOT CMAKE_OSX_ARCHITECTURES)
    set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING
        "macOS build architectures" FORCE)
endif()

project(KerrTracer VERSION 0.4.0 LANGUAGES CXX)

# Refuse to emit a binary that would need Rosetta. Cross-compiling for Intel
# stays possible, but only as a deliberate, explicit choice.
option(KERRTRACE_ALLOW_X86 "Permit an x86_64 build on Apple Silicon (needs Rosetta to run)" OFF)
if(KT_HW_ARM64 AND NOT KERRTRACE_ALLOW_X86)
    if(NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
        message(FATAL_ERROR
            "Refusing to build for '${CMAKE_OSX_ARCHITECTURES}' on Apple Silicon: the\n"
            "  result would require Rosetta, which macOS 28 removes.\n"
            "  This usually means cmake itself is an x86_64 binary running under\n"
            "  translation. Check with:  lipo -archs \"$(command -v cmake)\"\n"
            "  and prefer a native one, e.g. /opt/homebrew/bin/cmake.\n"
            "  To override deliberately, configure with -DKERRTRACE_ALLOW_X86=ON.")
    endif()
    if(CMAKE_HOST_SYSTEM_PROCESSOR STREQUAL "x86_64")
        message(WARNING
            "cmake appears to be running under Rosetta (host reported as x86_64 on "
            "Apple Silicon hardware). The build has been pinned to arm64 and is "
            "correct, but cmake itself will stop working on macOS 28. "
            "Install a native cmake, e.g. 'brew install cmake' under /opt/homebrew.")
    endif()
endif()

if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    message(STATUS "macOS build architecture: ${CMAKE_OSX_ARCHITECTURES}")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(CTest)

# ── CPU tuning flags ──────────────────────────────────────────
# -march=native is only valid when the compiler's target arch matches the host.
# Probe it instead of assuming, and fall back rather than failing the build.
include(CheckCXXCompilerFlag)
option(KERRTRACE_NATIVE_ARCH "Tune code generation for the building machine's CPU" ON)
set(KERRTRACE_ARCH_FLAGS "")
if(KERRTRACE_NATIVE_ARCH)
    check_cxx_compiler_flag("-march=native" KT_HAVE_MARCH_NATIVE)
    if(KT_HAVE_MARCH_NATIVE)
        set(KERRTRACE_ARCH_FLAGS -march=native)
    else()
        check_cxx_compiler_flag("-mcpu=native" KT_HAVE_MCPU_NATIVE)
        if(KT_HAVE_MCPU_NATIVE)
            set(KERRTRACE_ARCH_FLAGS -mcpu=native)
        else()
            message(STATUS "No usable native CPU tuning flag; building portable code")
        endif()
    endif()
endif()

# ── Backend selection ─────────────────────────────────────────
option(USE_METAL "Use Metal GPU backend (macOS only)"  OFF)
option(USE_CUDA  "Use CUDA GPU backend (Linux/Windows)" OFF)
option(CUDA_ENABLE_FAST_MATH "Enable --use_fast_math for CUDA kernels (faster, less precise)" OFF)

# ── Common CPU sources ────────────────────────────────────────
set(CPU_SOURCES main.cpp)

# ── OpenMP (CPU backend only) ─────────────────────────────────
find_package(OpenMP)

# ── Metal backend (macOS) ─────────────────────────────────────
if(USE_METAL)
    if(NOT APPLE)
        message(FATAL_ERROR "USE_METAL requires macOS")
    endif()
    list(APPEND CPU_SOURCES gpu/metal/metal_renderer.mm)
    # Copy the .metal shader next to the binary so the renderer can find it
    configure_file(gpu/metal/tracer.metal
                   ${CMAKE_BINARY_DIR}/tracer.metal COPYONLY)
    message(STATUS "Metal GPU backend enabled")
endif()

# ── CUDA backend ──────────────────────────────────────────────
if(USE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        # Broad default to support most Windows/Linux NVIDIA cards out of the box.
        set(CMAKE_CUDA_ARCHITECTURES "60;61;70;75;80;86;89" CACHE STRING
            "CUDA architectures to build for" FORCE)
    endif()
    list(APPEND CPU_SOURCES gpu/cuda/tracer.cu)
    # Separate compilation so CUDA sources can include our headers
    set_source_files_properties(gpu/cuda/tracer.cu
        PROPERTIES LANGUAGE CUDA)
    message(STATUS "CUDA backend enabled (architectures: ${CMAKE_CUDA_ARCHITECTURES})")
endif()

# ── Post-build architecture gate ──────────────────────────────
# Verify the artefact that actually came out, not just the flags we asked for.
function(kt_verify_arch tgt)
    if(APPLE AND KT_HW_ARM64 AND NOT KERRTRACE_ALLOW_X86)
        add_custom_command(TARGET ${tgt} POST_BUILD
            COMMAND ${CMAKE_COMMAND}
                    -DKT_BIN=$<TARGET_FILE:${tgt}>
                    -P ${CMAKE_SOURCE_DIR}/cmake/verify_arch.cmake
            COMMENT "Checking ${tgt} is arm64"
            VERBATIM)
    endif()
endfunction()

# ── Executable ────────────────────────────────────────────────
add_executable(kerr_tracer ${CPU_SOURCES})

# .kgeo -> NumPy .npy + JSON metadata; the dtype comes from the Reflection
# description in tools/kgeo_reflection.hpp (vendored Sane C++ Reflection).
add_executable(kgeo_to_npy tools/kgeo_to_npy.cpp)
target_compile_features(kgeo_to_npy PRIVATE cxx_std_17)

target_include_directories(kerr_tracer PRIVATE ${CMAKE_SOURCE_DIR})

# Default output directory, compiled in so the binary finds it regardless of
# CWD. An installed build (Homebrew) passes -DKERRTRACE_OUT_DIR= and writes to
# the current directory; --out-dir and $KERRTRACE_OUT_DIR override it at run time.
set(KERRTRACE_OUT_DIR "${CMAKE_SOURCE_DIR}/out" CACHE STRING "Default output directory (empty: current directory)")
target_compile_definitions(kerr_tracer PRIVATE
    OUT_DIR="${KERRTRACE_OUT_DIR}")

# Code revision for the .kgeo provenance. Read at configure time; configure
# re-runs when HEAD or the current branch moves, so it follows commits, but an
# uncommitted edit after configuring is not seen (hence "at_configure").
execute_process(COMMAND git describe --always --dirty --abbrev=12
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE KERRTRACE_SOURCE_REV OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT KERRTRACE_SOURCE_REV)
    set(KERRTRACE_SOURCE_REV "unknown")
endif()
if(EXISTS ${CMAKE_SOURCE_DIR}/.git/HEAD)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/.git/HEAD)
    file(READ ${CMAKE_SOURCE_DIR}/.git/HEAD _kt_head)
    if(_kt_head MATCHES "^ref: ([^\n]+)")
        string(STRIP "${CMAKE_MATCH_1}" _kt_ref)
        if(EXISTS ${CMAKE_SOURCE_DIR}/.git/${_kt_ref})
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/.git/${_kt_ref})
        endif()
    endif()
endif()
set(KERRTRACE_BUILD_INFO KERRTRACE_VERSION="${PROJECT_VERSION}" KERRTRACE_SOURCE_REV="${KERRTRACE_SOURCE_REV}")
target_compile_definitions(kerr_tracer PRIVATE ${KERRTRACE_BUILD_INFO})

target_compile_options(kerr_tracer PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>: -O3 ${KERRTRACE_ARCH_FLAGS}
                                -Wall -Wextra>)

# Metal framework
if(USE_METAL)
    target_compile_definitions(kerr_tracer PRIVATE USE_METAL)
    target_link_libraries(kerr_tracer PRIVATE
        "-framework Metal"
        "-framework Foundation"
        "-framework CoreGraphics")
endif()

# CUDA flags
if(USE_CUDA)
    target_compile_definitions(kerr_tracer PRIVATE USE_CUDA)
    target_compile_options(kerr_tracer PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>: -O3>)
    if(CUDA_ENABLE_FAST_MATH)
        target_compile_options(kerr_tracer PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>: --use_fast_math>)
    endif()
    set_target_properties(kerr_tracer PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON)
endif()

kt_verify_arch(kerr_tracer)

# OpenMP (CPU path)
if(OpenMP_CXX_FOUND AND NOT USE_METAL AND NOT USE_CUDA)
    target_link_libraries(kerr_tracer PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(kerr_tracer PRIVATE _OPENMP)
    message(STATUS "OpenMP enabled (${OpenMP_CXX_VERSION})")
endif()

# ── Always build Metal binary on macOS (alongside CPU) ────────
if(APPLE AND NOT USE_METAL)
    add_executable(kerr_tracer_metal main.cpp gpu/metal/metal_renderer.mm)
    configure_file(gpu/metal/tracer.metal
                   ${CMAKE_BINARY_DIR}/tracer.metal COPYONLY)
    target_include_directories(kerr_tracer_metal PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_definitions(kerr_tracer_metal PRIVATE
        USE_METAL
        OUT_DIR="${KERRTRACE_OUT_DIR}"
        ${KERRTRACE_BUILD_INFO})
    target_compile_options(kerr_tracer_metal PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3 ${KERRTRACE_ARCH_FLAGS} -Wall -Wextra>)
    target_link_libraries(kerr_tracer_metal PRIVATE
        "-framework Metal"
        "-framework Foundation"
        "-framework CoreGraphics")
    if(OpenMP_CXX_FOUND)
        target_link_libraries(kerr_tracer_metal PRIVATE OpenMP::OpenMP_CXX)
        target_compile_definitions(kerr_tracer_metal PRIVATE _OPENMP)
        message(STATUS "OpenMP enabled for kerr_tracer_metal fallback paths")
    endif()
    kt_verify_arch(kerr_tracer_metal)
    message(STATUS "Metal GPU binary: kerr_tracer_metal")
endif()

# ── Which binary runs which backend ────────────────────────────
# The Metal-enabled binary is kerr_tracer when USE_METAL=ON and the extra
# kerr_tracer_metal otherwise, so a file name alone says nothing: a build dir
# reconfigured from one layout to the other keeps the old executable on disk,
# and a stale build/kerr_tracer_metal was once measured by mistake. Tests and
# the render server go through these variables and the manifest below instead.
set(KERRTRACE_CPU_BACKENDS "cpu")
if(USE_METAL)
    list(APPEND KERRTRACE_CPU_BACKENDS "metal")
    set(KERRTRACE_METAL_TARGET kerr_tracer)
elseif(APPLE)
    set(KERRTRACE_METAL_TARGET kerr_tracer_metal)
endif()
if(USE_CUDA)
    list(APPEND KERRTRACE_CPU_BACKENDS "cuda")
endif()
list(JOIN KERRTRACE_CPU_BACKENDS "\", \"" _kt_backends_json)
set(_kt_manifest_entries
    "    {\"path\": \"$<TARGET_FILE:kerr_tracer>\", \"backends\": [\"${_kt_backends_json}\"]}")
if(KERRTRACE_METAL_TARGET AND NOT KERRTRACE_METAL_TARGET STREQUAL "kerr_tracer")
    string(APPEND _kt_manifest_entries
        ",\n    {\"path\": \"$<TARGET_FILE:${KERRTRACE_METAL_TARGET}>\", \"backends\": [\"cpu\", \"metal\"]}")
endif()
# Lists only the executables this configuration builds; read by server/index.js.
file(GENERATE OUTPUT ${CMAKE_BINARY_DIR}/kerrtrace-binaries.json CONTENT
"{\n  \"version\": \"${PROJECT_VERSION}\",\n  \"binaries\": [\n${_kt_manifest_entries}\n  ]\n}\n")

# ── Tests ───────────────────────────────────────────────────────
# ── Installation (cmake --install, Homebrew) ─────────────────
# bin/kerr_tracer (Metal-enabled when USE_METAL), bin/kgeo_to_npy, and the
# Metal shader in share/kerrtrace/, where an installed binary looks for it.
include(GNUInstallDirs)
install(TARGETS kerr_tracer kgeo_to_npy RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
if(TARGET kerr_tracer_metal)
    install(TARGETS kerr_tracer_metal RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
if(APPLE)
    install(FILES gpu/metal/tracer.metal DESTINATION ${CMAKE_INSTALL_DATADIR}/kerrtrace)
endif()
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DOCDIR})

# ── Debian package (cpack -G DEB; .github/workflows/package-deb.yml) ──
# Installs into /usr. Configure the package build with -DKERRTRACE_OUT_DIR=
# (images in the current directory) and -DKERRTRACE_NATIVE_ARCH=OFF (runs on
# any CPU of the architecture). Library dependencies (libgomp, libstdc++) are
# read from the binary by dpkg-shlibdeps.
set(CPACK_PACKAGE_NAME "kerrtracecpp2")
set(CPACK_PACKAGE_VENDOR "Iman Rosignoli")
set(CPACK_PACKAGE_CONTACT "Iman Rosignoli <85925137+ImanetorX98@users.noreply.github.com>")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY
    "Relativistic ray tracer for Kerr black holes, white holes and wormholes")
set(CPACK_PACKAGE_HOMEPAGE_URL "https://github.com/ImanetorX98/KerrTraceCpp2")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_SOURCE_DIR}/LICENSE")
set(CPACK_DEBIAN_FILE_NAME DEB-DEFAULT)
set(CPACK_DEBIAN_PACKAGE_SECTION "science")
set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS ON)
set(CPACK_GENERATOR "TGZ")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(CPACK_GENERATOR "DEB")
endif()
include(CPack)

if(BUILD_TESTING)
    add_executable(kerrtrace_contour_metrics_tests tests/contour_metrics_tests.cpp)
    target_compile_options(kerrtrace_contour_metrics_tests PRIVATE -O2 -Wall -Wextra)
    add_test(NAME kerrtrace.contour_metrics COMMAND kerrtrace_contour_metrics_tests)

    add_executable(kerrtrace_core_tests tests/core_tests.cpp)
    target_include_directories(kerrtrace_core_tests PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_core_tests PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra>)
    add_test(NAME kerrtrace.core COMMAND kerrtrace_core_tests)

    add_executable(kerrtrace_bump_detector tests/bump_detector.cpp)
    target_include_directories(kerrtrace_bump_detector PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_bump_detector PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra>)
    add_test(NAME kerrtrace.bump_detector COMMAND kerrtrace_bump_detector --self-test)

    add_executable(kerrtrace_spin_orientation_regression
        tests/spin_orientation_regression.cpp)
    target_include_directories(kerrtrace_spin_orientation_regression
        PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_spin_orientation_regression PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra>)
    add_test(NAME kerrtrace.spin_orientation
        COMMAND kerrtrace_spin_orientation_regression $<TARGET_FILE:kerr_tracer>)

    add_executable(kerrtrace_ray_bundle_regression
        tests/ray_bundle_regression.cpp)
    target_include_directories(kerrtrace_ray_bundle_regression
        PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_ray_bundle_regression PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra>)
    add_test(NAME kerrtrace.ray_bundle
        COMMAND kerrtrace_ray_bundle_regression $<TARGET_FILE:kerr_tracer>)
    # Three renders of a 320x180 frame: ~6 s when correct. The ceiling is here so
    # a non-terminating bundle fails the suite instead of hanging it.
    set_tests_properties(kerrtrace.ray_bundle PROPERTIES TIMEOUT 1200)

    add_executable(kerrtrace_chart_consistency_regression
        tests/chart_consistency_regression.cpp)
    target_include_directories(kerrtrace_chart_consistency_regression
        PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_chart_consistency_regression PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra>)
    add_test(NAME kerrtrace.chart_consistency
        COMMAND kerrtrace_chart_consistency_regression $<TARGET_FILE:kerr_tracer>)
    set_tests_properties(kerrtrace.chart_consistency PROPERTIES TIMEOUT 900)
    add_executable(kerrtrace_audit_regression tests/audit_regression.cpp)
    target_include_directories(kerrtrace_audit_regression PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_audit_regression PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-function>)
    add_test(NAME kerrtrace.audit COMMAND kerrtrace_audit_regression)
    set_tests_properties(kerrtrace.audit PROPERTIES TIMEOUT 120)
    add_executable(kerrtrace_elliptic_regression tests/elliptic_regression.cpp)
    target_include_directories(kerrtrace_elliptic_regression PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_elliptic_regression PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra -Wno-unused-function>)
    add_test(NAME kerrtrace.elliptic COMMAND kerrtrace_elliptic_regression)
    set_tests_properties(kerrtrace.elliptic PROPERTIES TIMEOUT 300)
    add_executable(kerrtrace_separable_regression tests/separable_regression.cpp)
    target_include_directories(kerrtrace_separable_regression PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_separable_regression PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra -Wno-unused-function>)
    add_test(NAME kerrtrace.separable COMMAND kerrtrace_separable_regression)
    set_tests_properties(kerrtrace.separable PROPERTIES TIMEOUT 300)
    add_executable(kerrtrace_golden_regression tests/golden_regression.cpp)
    target_include_directories(kerrtrace_golden_regression PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_golden_regression PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra -Wno-unused-function>)
    add_test(NAME kerrtrace.golden COMMAND kerrtrace_golden_regression
        ${CMAKE_SOURCE_DIR}/tests/golden/phase1_rays.txt)
    set_tests_properties(kerrtrace.golden PROPERTIES TIMEOUT 300)
    add_executable(kerrtrace_ring_order_regression tests/ring_order_regression.cpp)
    target_include_directories(kerrtrace_ring_order_regression PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_ring_order_regression PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra -Wno-unused-function>)
    add_test(NAME kerrtrace.ring_order COMMAND kerrtrace_ring_order_regression)
    set_tests_properties(kerrtrace.ring_order PROPERTIES TIMEOUT 600)
    add_executable(kerrtrace_sky_direction_regression tests/sky_direction_regression.cpp)
    target_include_directories(kerrtrace_sky_direction_regression PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_sky_direction_regression PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra -Wno-unused-function>)
    target_compile_definitions(kerrtrace_sky_direction_regression PRIVATE
        KERRTRACE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    add_test(NAME kerrtrace.sky_direction COMMAND kerrtrace_sky_direction_regression)
    set_tests_properties(kerrtrace.sky_direction PROPERTIES TIMEOUT 600)
    add_executable(kerrtrace_magnif_regression tests/magnif_regression.cpp)
    target_include_directories(kerrtrace_magnif_regression PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_magnif_regression PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra -Wno-unused-function>)
    add_test(NAME kerrtrace.magnif COMMAND kerrtrace_magnif_regression)
    set_tests_properties(kerrtrace.magnif PROPERTIES TIMEOUT 600)
    add_executable(kerrtrace_disk_sense_regression tests/disk_sense_regression.cpp)
    target_include_directories(kerrtrace_disk_sense_regression PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_disk_sense_regression PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra -Wno-unused-function>)
    add_test(NAME kerrtrace.disk_sense COMMAND kerrtrace_disk_sense_regression)
    set_tests_properties(kerrtrace.disk_sense PROPERTIES TIMEOUT 600)
    add_executable(kerrtrace_multi_hit_regression tests/multi_hit_regression.cpp)
    target_include_directories(kerrtrace_multi_hit_regression PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_multi_hit_regression PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra -Wno-unused-function>)
    add_test(NAME kerrtrace.multi_hit COMMAND kerrtrace_multi_hit_regression)
    set_tests_properties(kerrtrace.multi_hit PROPERTIES TIMEOUT 600)
    add_executable(kerrtrace_filter_regression tests/filter_regression.cpp)
    target_include_directories(kerrtrace_filter_regression PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_filter_regression PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra -Wno-unused-function>)
    target_compile_definitions(kerrtrace_filter_regression PRIVATE
        KERRTRACE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    add_test(NAME kerrtrace.filter COMMAND kerrtrace_filter_regression)
    set_tests_properties(kerrtrace.filter PROPERTIES TIMEOUT 900)
    add_executable(kerrtrace_radiance_regression tests/radiance_regression.cpp)
    target_include_directories(kerrtrace_radiance_regression PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_radiance_regression PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra -Wno-unused-function>)
    target_compile_definitions(kerrtrace_radiance_regression PRIVATE
        KERRTRACE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    add_test(NAME kerrtrace.radiance COMMAND kerrtrace_radiance_regression)
    set_tests_properties(kerrtrace.radiance PROPERTIES TIMEOUT 900)
    add_executable(kerrtrace_hdr_sky_regression tests/hdr_sky_regression.cpp)
    target_include_directories(kerrtrace_hdr_sky_regression PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_hdr_sky_regression PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra -Wno-unused-function>)
    add_test(NAME kerrtrace.hdr_sky COMMAND kerrtrace_hdr_sky_regression)
    add_executable(kerrtrace_kerr_shadow_regression tests/kerr_shadow_regression.cpp)
    target_include_directories(kerrtrace_kerr_shadow_regression PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_kerr_shadow_regression PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra -Wno-unused-function>)
    add_test(NAME kerrtrace.kerr_shadow COMMAND kerrtrace_kerr_shadow_regression)
    set_tests_properties(kerrtrace.kerr_shadow PROPERTIES TIMEOUT 900)
    add_executable(kerrtrace_white_hole_regression tests/white_hole_regression.cpp)
    target_include_directories(kerrtrace_white_hole_regression PRIVATE ${CMAKE_SOURCE_DIR})
    target_compile_options(kerrtrace_white_hole_regression PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra -Wno-unused-function>)
    add_test(NAME kerrtrace.white_hole COMMAND kerrtrace_white_hole_regression)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME kerrtrace.cli COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/cli_regression.py $<TARGET_FILE:kerr_tracer>)
        set_tests_properties(kerrtrace.cli PROPERTIES TIMEOUT 180)
        add_test(NAME kerrtrace.install COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/install_regression.py ${CMAKE_BINARY_DIR})
        set_tests_properties(kerrtrace.install PROPERTIES TIMEOUT 600)
        add_test(NAME kerrtrace.kgeo_npy COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/kgeo_npy_regression.py
            $<TARGET_FILE:kerr_tracer> $<TARGET_FILE:kgeo_to_npy>)
        set_tests_properties(kerrtrace.kgeo_npy PROPERTIES TIMEOUT 300)
        add_test(NAME kerrtrace.fingerprint_compare COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/render_fingerprint_compare_test.py)
        set_tests_properties(kerrtrace.fingerprint_compare PROPERTIES TIMEOUT 30)
    endif()
    find_program(NODE_EXECUTABLE node)
    if(NODE_EXECUTABLE)
        add_test(NAME kerrtrace.server_binaries COMMAND ${NODE_EXECUTABLE}
            ${CMAKE_SOURCE_DIR}/tests/server_binaries_test.js)
        set_tests_properties(kerrtrace.server_binaries PROPERTIES TIMEOUT 60)
    endif()
    if(APPLE)
        add_executable(kerrtrace_metal_contour_test tests/metal_contour_regression.mm
            gpu/metal/metal_renderer.mm)
        target_compile_definitions(kerrtrace_metal_contour_test PRIVATE USE_METAL)
        target_compile_options(kerrtrace_metal_contour_test PRIVATE -O2 -Wno-unused-function)
        target_link_libraries(kerrtrace_metal_contour_test PRIVATE
            "-framework Metal" "-framework Foundation" "-framework CoreGraphics")
        add_test(NAME kerrtrace.metal_contour COMMAND kerrtrace_metal_contour_test
            --output-dir ${CMAKE_BINARY_DIR}/contour-output)
        set_tests_properties(kerrtrace.metal_contour PROPERTIES
            SKIP_RETURN_CODE 77 TIMEOUT 900 LABELS "metal;contour")

        add_executable(kerrtrace_metal_render_test tests/metal_render_regression.mm
            gpu/metal/metal_renderer.mm)
        target_compile_definitions(kerrtrace_metal_render_test PRIVATE USE_METAL)
        target_compile_options(kerrtrace_metal_render_test PRIVATE -O2 -Wno-unused-function)
        target_link_libraries(kerrtrace_metal_render_test PRIVATE
            "-framework Metal" "-framework Foundation" "-framework CoreGraphics")
        add_test(NAME kerrtrace.metal_render COMMAND kerrtrace_metal_render_test)
        add_executable(kerrtrace_metal_edge_test tests/metal_edge_regression.mm
            gpu/metal/metal_renderer.mm)
        target_compile_definitions(kerrtrace_metal_edge_test PRIVATE USE_METAL)
        target_compile_options(kerrtrace_metal_edge_test PRIVATE -O2 -Wno-unused-function)
        target_link_libraries(kerrtrace_metal_edge_test PRIVATE
            "-framework Metal" "-framework Foundation" "-framework CoreGraphics")
        add_test(NAME kerrtrace.metal_edge COMMAND kerrtrace_metal_edge_test)
        set_tests_properties(kerrtrace.metal_edge PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
        add_executable(kerrtrace_metal_geometry_test tests/metal_geometry_regression.mm
            gpu/metal/metal_renderer.mm)
        target_compile_definitions(kerrtrace_metal_geometry_test PRIVATE USE_METAL)
        target_compile_options(kerrtrace_metal_geometry_test PRIVATE -O2 -Wno-unused-function)
        target_link_libraries(kerrtrace_metal_geometry_test PRIVATE
            "-framework Metal" "-framework Foundation" "-framework CoreGraphics")
        add_test(NAME kerrtrace.metal_geometry COMMAND kerrtrace_metal_geometry_test)
        set_tests_properties(kerrtrace.metal_geometry PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
        add_executable(kerrtrace_metal_math_test tests/metal_math_regression.mm
            gpu/metal/metal_renderer.mm)
        target_compile_definitions(kerrtrace_metal_math_test PRIVATE USE_METAL)
        target_compile_options(kerrtrace_metal_math_test PRIVATE -O2 -Wno-unused-function)
        target_link_libraries(kerrtrace_metal_math_test PRIVATE
            "-framework Metal" "-framework Foundation" "-framework CoreGraphics")
        add_test(NAME kerrtrace.metal_math COMMAND kerrtrace_metal_math_test)
        set_tests_properties(kerrtrace.metal_math PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
        add_executable(kerrtrace_metal_separable_test tests/metal_separable_regression.mm
            gpu/metal/metal_renderer.mm)
        target_compile_definitions(kerrtrace_metal_separable_test PRIVATE USE_METAL)
        target_compile_options(kerrtrace_metal_separable_test PRIVATE -O2 -Wno-unused-function)
        target_link_libraries(kerrtrace_metal_separable_test PRIVATE
            "-framework Metal" "-framework Foundation" "-framework CoreGraphics")
        add_test(NAME kerrtrace.metal_separable COMMAND kerrtrace_metal_separable_test)
        set_tests_properties(kerrtrace.metal_separable PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
        set_tests_properties(kerrtrace.metal_render PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
        add_executable(kerrtrace_metal_rhs_test tests/metal_rhs_regression.mm)
        target_compile_options(kerrtrace_metal_rhs_test PRIVATE -O2)
        target_link_libraries(kerrtrace_metal_rhs_test PRIVATE "-framework Metal" "-framework Foundation")
        add_test(NAME kerrtrace.metal_rhs COMMAND kerrtrace_metal_rhs_test
            ${CMAKE_SOURCE_DIR}/gpu/metal/tracer.metal)
        set_tests_properties(kerrtrace.metal_rhs PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
        add_executable(kerrtrace_metal_magnif_test tests/metal_magnif_regression.mm)
        target_include_directories(kerrtrace_metal_magnif_test PRIVATE ${CMAKE_SOURCE_DIR})
        target_compile_options(kerrtrace_metal_magnif_test PRIVATE -O2 -Wno-unused-function)
        target_link_libraries(kerrtrace_metal_magnif_test PRIVATE "-framework Metal" "-framework Foundation")
        add_test(NAME kerrtrace.metal_magnif COMMAND kerrtrace_metal_magnif_test
            ${CMAKE_SOURCE_DIR}/gpu/metal/tracer.metal)
        set_tests_properties(kerrtrace.metal_magnif PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
        add_executable(kerrtrace_metal_noise_test tests/metal_noise_regression.mm)
        target_compile_options(kerrtrace_metal_noise_test PRIVATE -O2)
        target_link_libraries(kerrtrace_metal_noise_test PRIVATE "-framework Metal" "-framework Foundation")
        add_test(NAME kerrtrace.metal_noise COMMAND kerrtrace_metal_noise_test
            ${CMAKE_SOURCE_DIR}/gpu/metal/tracer.metal)
        set_tests_properties(kerrtrace.metal_noise PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
        add_executable(kerrtrace_metal_elliptic_test tests/metal_elliptic_regression.mm)
        target_include_directories(kerrtrace_metal_elliptic_test PRIVATE ${CMAKE_SOURCE_DIR})
        target_compile_options(kerrtrace_metal_elliptic_test PRIVATE -O2 -fobjc-arc)
        target_link_libraries(kerrtrace_metal_elliptic_test PRIVATE "-framework Metal" "-framework Foundation")
        add_test(NAME kerrtrace.metal_elliptic COMMAND kerrtrace_metal_elliptic_test
            ${CMAKE_SOURCE_DIR}/gpu/metal/tracer.metal)
        set_tests_properties(kerrtrace.metal_elliptic PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
        add_executable(kerrtrace_metal_shader_test tests/metal_shader_test.mm)
        target_link_libraries(kerrtrace_metal_shader_test PRIVATE
            "-framework Metal" "-framework Foundation")
        add_test(NAME kerrtrace.metal_shader COMMAND kerrtrace_metal_shader_test
            ${CMAKE_SOURCE_DIR}/gpu/metal/tracer.metal)
        set_tests_properties(kerrtrace.metal_shader PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
        if(KERRTRACE_METAL_TARGET AND Python3_Interpreter_FOUND)
            add_test(NAME kerrtrace.metal_passthrough COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/metal_passthrough_regression.py
                $<TARGET_FILE:${KERRTRACE_METAL_TARGET}>)
            set_tests_properties(kerrtrace.metal_passthrough PROPERTIES
                SKIP_RETURN_CODE 77 TIMEOUT 300 LABELS "metal")
        endif()
    endif()
endif()
