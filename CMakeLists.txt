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
option(SPFFT_GPU_DIRECT "Enable GPU-aware MPI (GPUDirect) by default for distributed GPU plans" OFF)
option(SPFFT_BUILD_TESTS "Build tests" OFF)
option(SPFFT_BUILD_BENCHMARKS "Build benchmarks" OFF)
option(SPFFT_BUILD_EXAMPLES "Build examples (run as tests if SPFFT_BUILD_TESTS is ON)" OFF)
option(SPFFT_BUILD_DOCS "Add the 'docs' target (requires Doxygen and Sphinx)" OFF)
option(SPFFT_INSTALL "Enable CMake install commands" ${PROJECT_IS_TOP_LEVEL})
option(SPFFT_WARNINGS "Enable compiler warnings" ${PROJECT_IS_TOP_LEVEL})

set(SPFFT_GPU_BACKEND "OFF" CACHE STRING "GPU backend (OFF, CUDA, ROCM)")
set_property(CACHE SPFFT_GPU_BACKEND PROPERTY STRINGS "OFF" "CUDA" "ROCM")

option(SPFFT_FETCH_DEPS "Download missing dependencies via FetchContent" ON)
cmake_dependent_option(SPFFT_FETCH_VKFFT
  "Download VkFFT v1.3.4 via FetchContent when not found via find_package"
  ON "SPFFT_FETCH_DEPS" OFF)
cmake_dependent_option(SPFFT_FETCH_GOOGLETEST
  "Download GoogleTest v1.15.2 via FetchContent when not found via find_package"
  ON "SPFFT_FETCH_DEPS" OFF)

# Prepend, so SpFFT's find modules (FindFFTW.cmake, FindVkFFT.cmake) win over modules of a parent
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
    # Portable default: only gpu/kernels.cu and the LTO-IR of the cuFFT callbacks are compiled
    # ahead of time (VkFFT kernels are built at runtime through NVRTC, cuFFT
    # links the callbacks at plan creation), so building for every major architecture is cheap.
    # Use "native" for local development builds (see CMakePresets.json).
    set(CMAKE_CUDA_ARCHITECTURES all-major CACHE STRING "CUDA architectures")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  if(CUDAToolkit_VERSION VERSION_LESS 12.6)
    # cufftXtSetJITCallback (LTO callbacks of the cuFFT backend) first shipped with CUDA 12.6.
    message(FATAL_ERROR "SPFFT_GPU_BACKEND=CUDA requires CUDA 12.6 or newer (found ${CUDAToolkit_VERSION}).")
  endif()
endif()

if(SPFFT_ROCM)
  enable_language(HIP)
  find_package(hip CONFIG REQUIRED)
  # Use the package (not a bare library path) so the target can be re-found by the installed
  # SpFFTConfig.cmake for static builds.
  find_package(hiprtc CONFIG REQUIRED)
endif()

if(SPFFT_GPU)
  if(SPFFT_FETCH_VKFFT)
    find_package(VkFFT QUIET)
    if(VkFFT_FOUND)
      message(STATUS "Found VkFFT: ${VkFFT_INCLUDE_DIRS}")
    else()
      include(FetchContent)
      # VkFFT is header-only. SOURCE_SUBDIR points at a directory without a CMakeLists.txt, so
      # FetchContent_MakeAvailable() only downloads the sources and does not add VkFFT's own
      # top-level project (which would build its benchmark suite).
      FetchContent_Declare(
        vkfft
        URL https://github.com/DTolm/VkFFT/archive/refs/tags/v1.3.4.tar.gz
        URL_HASH SHA256=b61055393adb3adc79009fe12401cbfbbdfba584e665e9c35fcbf4b32fb31f30
        SOURCE_SUBDIR vkFFT
      )
      FetchContent_MakeAvailable(vkfft)
      set(VkFFT_INCLUDE_DIRS "${vkfft_SOURCE_DIR}/vkFFT")
      if(NOT TARGET VkFFT::VkFFT)
        add_library(VkFFT::VkFFT INTERFACE IMPORTED)
        set_target_properties(VkFFT::VkFFT PROPERTIES
          INTERFACE_INCLUDE_DIRECTORIES "${VkFFT_INCLUDE_DIRS}"
        )
      endif()
    endif()
  else()
    find_package(VkFFT REQUIRED)
  endif()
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

find_package(FFTW REQUIRED COMPONENTS fftw3 fftw3f)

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
