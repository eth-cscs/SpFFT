# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.24)

project(SpFFT
  VERSION 2.0.0
  DESCRIPTION "Sparse Fast Fourier Transform library"
  LANGUAGES CXX
)

if(PROJECT_IS_TOP_LEVEL)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
      "Debug" "Release" "MinSizeRel" "RelWithDebInfo"
    )
  endif()

  option(BUILD_SHARED_LIBS "Build shared libraries" ON)

  # Collect executables (and DLLs on Windows) in one directory, mirroring the install layout.
  # Only when top-level, so a parent project's output layout is left alone.
  if(NOT DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")
  endif()
elseif(NOT DEFINED BUILD_SHARED_LIBS)
  # Build a shared library by default as a subproject as well. A normal variable, so the default does
  # not leak into the parent project.
  set(BUILD_SHARED_LIBS ON)
endif()

# Directory-scoped defaults for all SpFFT targets. Normal variables, so they do not leak into a
# parent project; users can still override them on the command line.
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT DEFINED CMAKE_INSTALL_RPATH_USE_LINK_PATH)
  # Let an installed libspfft find dependencies (MPI, GPU libraries, ...) outside system directories.
  set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)
endif()
if(NOT DEFINED CMAKE_POSITION_INDEPENDENT_CODE)
  # Let a static libspfft be linked into shared libraries.
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

include(CMakeDependentOption)

option(SPFFT_MPI "Compile with MPI support" ON)
option(SPFFT_FORTRAN "Build the Fortran interface" OFF)
option(SPFFT_GPU_DIRECT "Enable GPU-aware MPI (GPUDirect) by default for distributed GPU plans" OFF)
option(SPFFT_BUILD_TESTS "Build tests" OFF)
option(SPFFT_BUILD_BENCHMARKS "Build benchmarks" OFF)
option(SPFFT_BUILD_EXAMPLES "Build examples (run as tests if SPFFT_BUILD_TESTS is ON)" OFF)
option(SPFFT_BUILD_DOCS "Add the 'docs' target (requires Doxygen and Sphinx)" OFF)
option(SPFFT_INSTALL "Enable CMake install commands" ${PROJECT_IS_TOP_LEVEL})
option(SPFFT_WARNINGS "Enable compiler warnings" ${PROJECT_IS_TOP_LEVEL})
option(SPFFT_MULTI_ARCH
  "Build CPU SIMD kernels for multiple fixed-width architectures with runtime dispatch. When disabled, architecture flags can be set through CMAKE_CXX_FLAGS."
  ON)

set(SPFFT_GPU_BACKEND "OFF" CACHE STRING "GPU backend (OFF, CUDA, ROCM)")
set_property(CACHE SPFFT_GPU_BACKEND PROPERTY STRINGS "OFF" "CUDA" "ROCM")

set(_spfft_thread_backend_doc
  "Threading backend of host transforms (OPENMP, NATIVE, OFF). NATIVE is an experimental built-in thread pool.")
set(SPFFT_THREAD_BACKEND "OPENMP" CACHE STRING "${_spfft_thread_backend_doc}")

# Ahead-of-time GPU kernels are compiled for all FFT lengths in [MIN_LENGTH, MAX_LENGTH] whose prime
# factors are all in PRIMES.
set(SPFFT_GPU_AOT_MIN_LENGTH "16" CACHE STRING
  "Smallest FFT length for ahead-of-time GPU kernel compilation")
set(SPFFT_GPU_AOT_MAX_LENGTH "1024" CACHE STRING
  "Largest FFT length for ahead-of-time GPU kernel compilation")
set(SPFFT_GPU_AOT_PRIMES "2;3;5" CACHE STRING
  "Semicolon-separated prime factors (up to 31) of the FFT lengths for ahead-of-time GPU kernel compilation (empty or OFF to disable)")

option(SPFFT_FETCH_DEPS "Download missing dependencies via FetchContent" ON)
cmake_dependent_option(SPFFT_FETCH_HIGHWAY
  "Download Google Highway v1.4.0 via FetchContent when not found via find_package"
  ON "SPFFT_FETCH_DEPS" OFF)
cmake_dependent_option(SPFFT_FETCH_GOOGLETEST
  "Download GoogleTest v1.15.2 via FetchContent when not found via find_package"
  ON "SPFFT_FETCH_DEPS" OFF)

# Options of SpFFT 1.x that no longer exist. Without a warning, SPFFT_STATIC=ON for example would
# silently build a shared library.
function(spfft_warn_removed_option name hint)
  if(DEFINED ${name})
    message(WARNING "${name} was removed in SpFFT 2 and has no effect. ${hint}")
  endif()
endfunction()
spfft_warn_removed_option(SPFFT_STATIC "Use BUILD_SHARED_LIBS=OFF to build a static library.")
spfft_warn_removed_option(SPFFT_SINGLE_PRECISION "Single precision is always available.")
spfft_warn_removed_option(SPFFT_FFTW_LIB "The host FFT is built in and needs no FFTW library.")
spfft_warn_removed_option(SPFFT_BUNDLED_LIBS "Use SPFFT_FETCH_DEPS instead.")
spfft_warn_removed_option(SPFFT_BUNDLED_GOOGLETEST "Use SPFFT_FETCH_GOOGLETEST instead.")
spfft_warn_removed_option(SPFFT_BUNDLED_JSON "SpFFT no longer uses this library.")
spfft_warn_removed_option(SPFFT_BUNDLED_CLI11 "SpFFT no longer uses this library.")

# SPFFT_OMP selected OpenMP in SpFFT 1.x. As an option, it only changes SPFFT_THREAD_BACKEND. Remove
# it from the cache, so that it does not override a backend selected later.
if(DEFINED SPFFT_OMP)
  string(TOUPPER "${SPFFT_THREAD_BACKEND}" _spfft_thread_backend_upper)
  if(SPFFT_OMP)
    if(_spfft_thread_backend_upper STREQUAL "NATIVE")
      unset(SPFFT_OMP CACHE)
      message(FATAL_ERROR
        "SPFFT_OMP=ON contradicts SPFFT_THREAD_BACKEND=NATIVE. If SPFFT_OMP comes from an existing "
        "build directory, configure again: it is now removed from the cache.")
    endif()
    set(SPFFT_THREAD_BACKEND "OPENMP" CACHE STRING "${_spfft_thread_backend_doc}" FORCE)
  elseif(_spfft_thread_backend_upper STREQUAL "OPENMP")
    set(SPFFT_THREAD_BACKEND "OFF" CACHE STRING "${_spfft_thread_backend_doc}" FORCE)
  endif()
  message(DEPRECATION
    "The option SPFFT_OMP is deprecated. Use SPFFT_THREAD_BACKEND=${SPFFT_THREAD_BACKEND} instead of SPFFT_OMP=${SPFFT_OMP}.")
  unset(SPFFT_OMP CACHE)
endif()
set_property(CACHE SPFFT_THREAD_BACKEND PROPERTY STRINGS "OPENMP" "NATIVE" "OFF")
unset(_spfft_thread_backend_doc)

string(TOUPPER "${SPFFT_THREAD_BACKEND}" _spfft_thread_backend_upper)
set(SPFFT_OMP OFF)
set(SPFFT_NATIVE_THREADS OFF)
if(_spfft_thread_backend_upper STREQUAL "OPENMP")
  set(SPFFT_OMP ON)
elseif(_spfft_thread_backend_upper STREQUAL "NATIVE")
  set(SPFFT_NATIVE_THREADS ON)
elseif(NOT _spfft_thread_backend_upper STREQUAL "OFF" AND NOT _spfft_thread_backend_upper STREQUAL "")
  message(FATAL_ERROR
    "Invalid SPFFT_THREAD_BACKEND='${SPFFT_THREAD_BACKEND}'. Expected OPENMP, NATIVE, or OFF.")
endif()
unset(_spfft_thread_backend_upper)

# Prepend SpFFT's CMake module directory so its helper modules are found when built as a subproject.
list(PREPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake/modules")

string(TOUPPER "${SPFFT_GPU_BACKEND}" _spfft_gpu_backend_upper)
set(SPFFT_CUDA OFF)
set(SPFFT_ROCM OFF)
set(SPFFT_GPU OFF)
if(_spfft_gpu_backend_upper STREQUAL "CUDA")
  set(SPFFT_CUDA ON)
  set(SPFFT_GPU ON)
elseif(_spfft_gpu_backend_upper STREQUAL "ROCM")
  set(SPFFT_ROCM ON)
  set(SPFFT_GPU ON)
elseif(NOT _spfft_gpu_backend_upper STREQUAL "OFF" AND NOT _spfft_gpu_backend_upper STREQUAL "")
  message(FATAL_ERROR "Invalid SPFFT_GPU_BACKEND='${SPFFT_GPU_BACKEND}'. Expected OFF, CUDA, or ROCM.")
endif()
unset(_spfft_gpu_backend_upper)

# GPU-direct exchanges GPU buffers between MPI ranks.
if(NOT SPFFT_GPU OR NOT SPFFT_MPI)
  set(SPFFT_GPU_DIRECT OFF)
endif()

# Collect the lengths selected by the SPFFT_GPU_AOT_* options in ascending order. CPU builds need them
# for the GPU planner tests.
set(_spfft_aot_lengths)
string(TOUPPER "${SPFFT_GPU_AOT_PRIMES}" _spfft_aot_upper)
if(NOT _spfft_aot_upper MATCHES "^(|OFF|NONE)$")
  foreach(_var IN ITEMS SPFFT_GPU_AOT_MIN_LENGTH SPFFT_GPU_AOT_MAX_LENGTH)
    if(NOT "${${_var}}" MATCHES "^[1-9][0-9]*$" OR "${${_var}}" LESS 2 OR "${${_var}}" GREATER 2147483647)
      message(FATAL_ERROR "Invalid ${_var}='${${_var}}': expected an integer of at least 2.")
    endif()
  endforeach()
  if(SPFFT_GPU_AOT_MIN_LENGTH GREATER SPFFT_GPU_AOT_MAX_LENGTH)
    message(FATAL_ERROR
      "SPFFT_GPU_AOT_MIN_LENGTH (${SPFFT_GPU_AOT_MIN_LENGTH}) exceeds "
      "SPFFT_GPU_AOT_MAX_LENGTH (${SPFFT_GPU_AOT_MAX_LENGTH}).")
  endif()

  # Extend all products of the previous primes by every power of the next one.
  set(_products 1)
  set(_primes ${SPFFT_GPU_AOT_PRIMES})
  list(REMOVE_DUPLICATES _primes)
  foreach(_p IN LISTS _primes)
    if(NOT _p MATCHES "^(2|3|5|7|11|13|17|19|23|29|31)$")
      message(FATAL_ERROR
        "Invalid entry '${_p}' in SPFFT_GPU_AOT_PRIMES: expected a semicolon-separated list of primes up to 31.")
    endif()
    foreach(_n IN LISTS _products)
      math(EXPR _n "${_n} * ${_p}")
      while(_n LESS_EQUAL SPFFT_GPU_AOT_MAX_LENGTH)
        list(APPEND _products ${_n})
        math(EXPR _n "${_n} * ${_p}")
      endwhile()
    endforeach()
  endforeach()
  foreach(_n IN LISTS _products)
    if(_n GREATER_EQUAL SPFFT_GPU_AOT_MIN_LENGTH)
      list(APPEND _spfft_aot_lengths ${_n})
    endif()
  endforeach()
  list(SORT _spfft_aot_lengths COMPARE NATURAL)

  if(NOT _spfft_aot_lengths)
    message(WARNING
      "No FFT length from ${SPFFT_GPU_AOT_MIN_LENGTH} to ${SPFFT_GPU_AOT_MAX_LENGTH} has only the prime "
      "factors SPFFT_GPU_AOT_PRIMES='${SPFFT_GPU_AOT_PRIMES}'. All GPU kernels are compiled at runtime.")
  else()
    list(GET _spfft_aot_lengths -1 _n)
    if(_n GREATER 4096)
      message(WARNING
        "The SPFFT_GPU_AOT_* options select lengths up to ${_n} (> 4096), which exceed the 64 KiB FP64 "
        "single-block shared-memory limit on many GPUs and may compile unused AOT kernels.")
    endif()
  endif()
  unset(_var)
  unset(_products)
  unset(_primes)
  unset(_p)
  unset(_n)
endif()
unset(_spfft_aot_upper)

list(LENGTH _spfft_aot_lengths SPFFT_GPU_AOT_LENGTHS_COUNT)
if(SPFFT_GPU_AOT_LENGTHS_COUNT EQUAL 0)
  set(SPFFT_GPU_AOT_LENGTHS_INIT "{}")
else()
  list(JOIN _spfft_aot_lengths ", " _spfft_aot_csv)
  set(SPFFT_GPU_AOT_LENGTHS_INIT "{{${_spfft_aot_csv}}}")
  unset(_spfft_aot_csv)
endif()
if(SPFFT_GPU AND SPFFT_GPU_AOT_LENGTHS_COUNT GREATER 0)
  message(STATUS "Compiling GPU kernels ahead of time for ${SPFFT_GPU_AOT_LENGTHS_COUNT} FFT lengths: ${_spfft_aot_lengths}")
endif()

if(SPFFT_CUDA)
  if(SPFFT_GPU_AOT_LENGTHS_COUNT GREATER 0 OR SPFFT_BUILD_BENCHMARKS)
    # enable_language(CUDA) initializes CMAKE_CUDA_ARCHITECTURES from the CUDAARCHS environment
    # variable, which takes precedence over the default below.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
      # Target visible GPUs by default. Each additional architecture requires another copy
      # of the ahead-of-time FFT kernels for common lengths.
      set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures")
    endif()
    enable_language(CUDA)
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8)
      # Older nvcc versions reject the constexpr launch bounds of the FFT kernels in C++20 mode
      # ("expression must have a constant value").
      message(FATAL_ERROR
        "SPFFT_GPU_BACKEND=CUDA requires nvcc 12.8 or newer (found ${CMAKE_CUDA_COMPILER_VERSION}).")
    endif()
  endif()
  find_package(CUDAToolkit REQUIRED)
  if(CUDAToolkit_VERSION VERSION_LESS 12.8)
    # Runtime library loading (cudaLibraryLoadData) and AOT C++20 kernels require CUDA 12.8+.
    message(FATAL_ERROR "SPFFT_GPU_BACKEND=CUDA requires CUDA 12.8 or newer (found ${CUDAToolkit_VERSION}).")
  endif()
endif()

if(SPFFT_ROCM)
  if(SPFFT_GPU_AOT_LENGTHS_COUNT GREATER 0 OR SPFFT_BUILD_BENCHMARKS)
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
      # Target visible GPUs by default on CMake 3.28+, matching CUDA.
      set(CMAKE_HIP_ARCHITECTURES native CACHE STRING "HIP architectures")
    endif()
    if(DEFINED CMAKE_HIP_ARCHITECTURES)
      string(TOLOWER "${CMAKE_HIP_ARCHITECTURES}" _spfft_hip_archs_lower)
      if(_spfft_hip_archs_lower STREQUAL "native" AND CMAKE_VERSION VERSION_LESS 3.28)
        message(FATAL_ERROR
          "CMAKE_HIP_ARCHITECTURES=native requires CMake 3.28 or newer (found ${CMAKE_VERSION}); "
          "set CMAKE_HIP_ARCHITECTURES explicitly (e.g. -DCMAKE_HIP_ARCHITECTURES=gfx942).")
      endif()
      unset(_spfft_hip_archs_lower)
    endif()
    enable_language(HIP)
  endif()
  find_package(hip CONFIG REQUIRED)
  # Use the package (not a bare library path) so the target can be re-found by the installed
  # SpFFTConfig.cmake for static builds.
  find_package(hiprtc CONFIG REQUIRED)
endif()

include(SpFFTGpuProfiles)
spfft_gpu_load_profiles(
  "${PROJECT_SOURCE_DIR}/src/spfft/gpu/tuning/profiles.cmake"
  "${PROJECT_SOURCE_DIR}/src/spfft/gpu/tuning/profiles"
)

set(SPFFT_GPU_AOT_PROFILES)
set(_spfft_aot_enabled OFF)
if(SPFFT_GPU AND SPFFT_GPU_AOT_LENGTHS_COUNT GREATER 0)
  set(_spfft_aot_enabled ON)
  spfft_gpu_resolve_aot_profiles(
    "${SPFFT_ROCM}"
    SPFFT_GPU_AOT_PROFILES
    SPFFT_GPU_AOT_PROFILE_ARCHS
  )
endif()
spfft_gpu_generate_profile_headers(
  "${PROJECT_BINARY_DIR}/src"
  "${_spfft_aot_enabled}"
  "${SPFFT_ROCM}"
  "${SPFFT_GPU_AOT_PROFILES}"
  SPFFT_GPU_AOT_PROFILE_ARCHS
)
unset(_spfft_aot_enabled)

include(GNUInstallDirs)

# An optional second argument sets the Fortran standard to check against (default: f2018).
function(spfft_apply_warnings target)
  if(NOT SPFFT_WARNINGS)
    return()
  endif()

  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"
     AND NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
  elseif(MSVC)
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
  endif()

  if(CMAKE_C_COMPILER_LOADED)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang"
       AND NOT CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
      target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:C>:-Wall -Wextra -Wpedantic>)
    elseif(MSVC)
      target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:C>:/W4>)
    endif()
  endif()

  if(CMAKE_Fortran_COMPILER_LOADED)
    set(_fortran_std f2018)
    if(ARGC GREATER 1)
      set(_fortran_std "${ARGV1}")
    endif()
    if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
      target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:Fortran>:-std=${_fortran_std} -Wall -Wextra -Wpedantic>)
    endif()
  endif()

  if(CMAKE_CUDA_COMPILER_LOADED)
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
      if(MSVC)
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>)
      else()
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
      endif()
    elseif(CMAKE_CUDA_COMPILER_ID STREQUAL "Clang")
      target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Wall -Wextra>)
    endif()
  endif()

  if(CMAKE_HIP_COMPILER_LOADED)
    if(CMAKE_HIP_COMPILER_ID MATCHES "Clang|GNU")
      target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-Wall -Wextra>)
    endif()
  endif()
endfunction()

if(SPFFT_MPI)
  find_package(MPI COMPONENTS CXX REQUIRED)

  # Extra mpiexec flags of the tests and examples: Open MPI refuses more ranks than cores without
  # --oversubscribe. Open MPI 4 identifies its mpiexec as "OpenRTE", Open MPI 5 as "Open MPI".
  set(SPFFT_MPIEXEC_EXTRA_FLAGS)
  if(MPIEXEC_EXECUTABLE AND (SPFFT_BUILD_TESTS OR SPFFT_BUILD_EXAMPLES))
    execute_process(
      COMMAND "${MPIEXEC_EXECUTABLE}" --version
      OUTPUT_VARIABLE _spfft_mpiexec_version
      ERROR_VARIABLE _spfft_mpiexec_version_err
      RESULT_VARIABLE _spfft_mpiexec_version_rc
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(_spfft_mpiexec_version_rc EQUAL 0
       AND "${_spfft_mpiexec_version}\n${_spfft_mpiexec_version_err}" MATCHES "Open MPI|OpenRTE")
      list(APPEND SPFFT_MPIEXEC_EXTRA_FLAGS --oversubscribe)
    endif()
  endif()
endif()

if(SPFFT_OMP)
  find_package(OpenMP COMPONENTS CXX REQUIRED)
elseif(SPFFT_NATIVE_THREADS)
  find_package(Threads REQUIRED)
endif()

set(SPFFT_EXTERNAL_HIGHWAY OFF)
if(SPFFT_FETCH_HIGHWAY)
  find_package(hwy CONFIG QUIET)
  if(hwy_FOUND)
    set(SPFFT_EXTERNAL_HIGHWAY ON)
  else()
    set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
    set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(HWY_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    set(HWY_FORCE_STATIC_LIBS ON CACHE BOOL "" FORCE)
    set(HWY_CMAKE_RVV OFF CACHE BOOL "" FORCE)
    include(FetchContent)
    FetchContent_Declare(
      hwy
      URL https://github.com/google/highway/archive/refs/tags/1.4.0.tar.gz
      URL_HASH SHA256=e72241ac9524bb653ae52ced768b508045d4438726a303f10181a38f764a453c
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    # Highway asks for CMake 3.10 policies, with which its option() and mark_as_advanced() calls would
    # put BUILD_SHARED_LIBS=OFF into the cache and change the library type on the next configure.
    set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
    set(CMAKE_POLICY_DEFAULT_CMP0102 NEW)
    FetchContent_MakeAvailable(hwy)
    unset(CMAKE_POLICY_DEFAULT_CMP0077)
    unset(CMAKE_POLICY_DEFAULT_CMP0102)
    if(TARGET hwy)
      set_target_properties(hwy PROPERTIES COMPILE_WARNING_AS_ERROR OFF)
    endif()
    if(TARGET hwy_test)
      set_target_properties(hwy_test PROPERTIES
        EXCLUDE_FROM_ALL TRUE
        COMPILE_WARNING_AS_ERROR OFF
      )
    endif()
    if(TARGET hwy_list_targets)
      set_target_properties(hwy_list_targets PROPERTIES
        EXCLUDE_FROM_ALL TRUE
        COMPILE_WARNING_AS_ERROR OFF
      )
    endif()
    if(NOT TARGET hwy::hwy)
      add_library(hwy::hwy ALIAS hwy)
    endif()
  endif()
else()
  find_package(hwy CONFIG REQUIRED)
  set(SPFFT_EXTERNAL_HIGHWAY ON)
endif()

# Recorded in config.h for consumers of a static library that use neither CMake nor pkg-config
# (which pass SPFFT_STATIC_DEFINE themselves). src/CMakeLists.txt checks it against the library.
if(BUILD_SHARED_LIBS)
  set(SPFFT_STATIC_LIBRARY OFF)
else()
  set(SPFFT_STATIC_LIBRARY ON)
endif()

configure_file(
  "${PROJECT_SOURCE_DIR}/include/spfft/config.h.in"
  "${PROJECT_BINARY_DIR}/include/spfft/config.h"
)

configure_file(
  "${PROJECT_SOURCE_DIR}/src/spfft/gpu/fft_aot_lengths.hpp.in"
  "${PROJECT_BINARY_DIR}/src/spfft/gpu/fft_aot_lengths.hpp"
  @ONLY
)

add_subdirectory(src)

if(SPFFT_FORTRAN)
  enable_language(Fortran)
  add_subdirectory(fortran)
endif()

if(SPFFT_BUILD_TESTS)
  enable_language(C)
  enable_testing()
  add_subdirectory(tests)
endif()

if(SPFFT_BUILD_EXAMPLES)
  enable_language(C)
  add_subdirectory(examples)
endif()

if(SPFFT_BUILD_BENCHMARKS)
  add_subdirectory(benchmark)
endif()

if(SPFFT_BUILD_DOCS)
  add_subdirectory(docs)
endif()
