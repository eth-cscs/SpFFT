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
endif()

# Directory-scoped defaults for all SpFFT targets. Normal variables, so they do not leak into a
# parent project; users can still override them on the command line.
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT DEFINED CMAKE_INSTALL_RPATH_USE_LINK_PATH)
  # Let an installed libspfft find dependencies (FFTW, MPI, ...) outside system directories.
  set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)
endif()

include(CMakeDependentOption)

option(SPFFT_OMP "Compile with OpenMP support" ON)
option(SPFFT_MPI "Compile with MPI support" ON)
option(SPFFT_GPU_DIRECT "Enable GPU-aware MPI (GPUDirect) by default for distributed GPU plans" ON)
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

set(SPFFT_FFTW_PROVIDER "FFTW" CACHE STRING
  "Library providing the FFTW3 interface of the host backend (FFTW, MKL)")
set_property(CACHE SPFFT_FFTW_PROVIDER PROPERTY STRINGS "FFTW" "MKL")

option(SPFFT_FETCH_DEPS "Download missing dependencies via FetchContent" ON)
cmake_dependent_option(SPFFT_FETCH_HIGHWAY
  "Download Google Highway v1.4.0 via FetchContent when not found via find_package"
  ON "SPFFT_FETCH_DEPS" OFF)
cmake_dependent_option(SPFFT_FETCH_GOOGLETEST
  "Download GoogleTest v1.15.2 via FetchContent when not found via find_package"
  ON "SPFFT_FETCH_DEPS" OFF)

# Prepend, so SpFFT's find modules (FindFFTW.cmake) win over modules of a parent
# project when SpFFT is built as a subproject.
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

if(SPFFT_CUDA)
  # enable_language(CUDA) initializes CMAKE_CUDA_ARCHITECTURES from the CUDAARCHS environment
  # variable, which takes precedence over the default below.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    # Target visible GPUs by default. Each additional architecture requires another copy
    # of the ahead-of-time FFT kernels for common lengths.
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  if(CUDAToolkit_VERSION VERSION_LESS 12.0)
    # Context-independent loading of the runtime-compiled kernels (cuLibraryLoadData) and C++20
    # in device code first shipped with CUDA 12.0.
    message(FATAL_ERROR "SPFFT_GPU_BACKEND=CUDA requires CUDA 12.0 or newer (found ${CUDAToolkit_VERSION}).")
  endif()
endif()

if(SPFFT_ROCM)
  enable_language(HIP)
  find_package(hip CONFIG REQUIRED)
  # Use the package (not a bare library path) so the target can be re-found by the installed
  # SpFFTConfig.cmake for static builds.
  find_package(hiprtc CONFIG REQUIRED)
endif()

include(GNUInstallDirs)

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
endfunction()

if(SPFFT_MPI)
  find_package(MPI COMPONENTS CXX REQUIRED)

  # Extra mpiexec flags of the tests and examples: Open MPI refuses more ranks than cores without
  # --oversubscribe.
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
       AND "${_spfft_mpiexec_version}\n${_spfft_mpiexec_version_err}" MATCHES "Open MPI")
      list(APPEND SPFFT_MPIEXEC_EXTRA_FLAGS --oversubscribe)
    endif()
  endif()
endif()

if(SPFFT_OMP)
  find_package(OpenMP COMPONENTS CXX REQUIRED)
endif()

string(TOUPPER "${SPFFT_FFTW_PROVIDER}" FFTW_PROVIDER)
if(NOT FFTW_PROVIDER STREQUAL "FFTW" AND NOT FFTW_PROVIDER STREQUAL "MKL")
  message(FATAL_ERROR "Invalid SPFFT_FFTW_PROVIDER='${SPFFT_FFTW_PROVIDER}'. Expected FFTW or MKL.")
endif()
find_package(FFTW REQUIRED COMPONENTS fftw3 fftw3f)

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
    FetchContent_MakeAvailable(hwy)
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

add_subdirectory(src)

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
