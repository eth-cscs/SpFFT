# SPDX-License-Identifier: BSD-3-Clause

add_executable(bench_spfft_v2
  bench_v2.cpp
  problem.cpp
)
target_link_libraries(bench_spfft_v2 PRIVATE SpFFT::spfft)
if(SPFFT_OMP)
  target_link_libraries(bench_spfft_v2 PRIVATE OpenMP::OpenMP_CXX)
endif()
if(SPFFT_MPI)
  target_compile_definitions(bench_spfft_v2 PRIVATE SPFFT_BENCH_MPI)
  target_link_libraries(bench_spfft_v2 PRIVATE SpFFT::mpi)
endif()
if(SPFFT_GPU)
  find_package(Threads REQUIRED)
  target_link_libraries(bench_spfft_v2 PRIVATE Threads::Threads)
  target_sources(bench_spfft_v2 PRIVATE multiply.cu)
  target_include_directories(bench_spfft_v2
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src"
      "${PROJECT_BINARY_DIR}/src"
  )
  target_compile_definitions(bench_spfft_v2 PRIVATE SPFFT_BENCH_GPU)
  if(SPFFT_CUDA)
    set_target_properties(bench_spfft_v2 PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    target_compile_definitions(bench_spfft_v2 PRIVATE SPFFT_BENCH_CUDA)
    target_link_libraries(bench_spfft_v2 PRIVATE CUDA::cudart)
  elseif(SPFFT_ROCM)
    set_source_files_properties(multiply.cu PROPERTIES LANGUAGE HIP)
    set_target_properties(bench_spfft_v2 PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON)
    target_compile_definitions(bench_spfft_v2 PRIVATE SPFFT_BENCH_ROCM)
    target_link_libraries(bench_spfft_v2 PRIVATE hip::host)
  endif()
endif()
spfft_apply_warnings(bench_spfft_v2)

set(SPFFT_V1_INSTALL_DIR "" CACHE PATH "Install prefix of legacy SpFFT (v1) for comparison benchmark")

if(SPFFT_V1_INSTALL_DIR)
  find_library(SPFFT_V1_LIBRARY
    NAMES spfft
    PATHS "${SPFFT_V1_INSTALL_DIR}/lib64" "${SPFFT_V1_INSTALL_DIR}/lib"
    NO_DEFAULT_PATH
    REQUIRED
  )
  get_filename_component(SPFFT_V1_LIB_DIR "${SPFFT_V1_LIBRARY}" DIRECTORY)

  # UNKNOWN: accepts both a shared and a static legacy install.
  add_library(SpFFT_v1::spfft UNKNOWN IMPORTED)
  set_target_properties(SpFFT_v1::spfft PROPERTIES
    IMPORTED_LOCATION "${SPFFT_V1_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${SPFFT_V1_INSTALL_DIR}/include"
  )

  add_executable(bench_spfft_v1
    bench_v1.cpp
    problem.cpp
  )
  # Does not link SpFFT::spfft, so request C++20 explicitly.
  target_compile_features(bench_spfft_v1 PRIVATE cxx_std_20)
  set_target_properties(bench_spfft_v1 PROPERTIES BUILD_RPATH "${SPFFT_V1_LIB_DIR}")
  target_link_libraries(bench_spfft_v1 PRIVATE SpFFT_v1::spfft)
  if(SPFFT_MPI)
    target_compile_definitions(bench_spfft_v1 PRIVATE SPFFT_BENCH_MPI)
    target_link_libraries(bench_spfft_v1 PRIVATE MPI::MPI_CXX)
  endif()
  if(SPFFT_GPU)
    target_compile_definitions(bench_spfft_v1 PRIVATE SPFFT_BENCH_GPU)
    if(SPFFT_CUDA)
      target_compile_definitions(bench_spfft_v1 PRIVATE SPFFT_BENCH_CUDA)
      target_link_libraries(bench_spfft_v1 PRIVATE CUDA::cudart)
    elseif(SPFFT_ROCM)
      target_compile_definitions(bench_spfft_v1 PRIVATE SPFFT_BENCH_ROCM)
      target_link_libraries(bench_spfft_v1 PRIVATE hip::host)
    endif()
  endif()
  spfft_apply_warnings(bench_spfft_v1)
endif()
