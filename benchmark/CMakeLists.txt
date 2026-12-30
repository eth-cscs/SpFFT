# SPDX-License-Identifier: BSD-3-Clause

add_executable(bench_spfft
  bench.cpp
  problem.cpp
)
target_link_libraries(bench_spfft PRIVATE SpFFT::spfft)
if(SPFFT_OMP)
  target_link_libraries(bench_spfft PRIVATE OpenMP::OpenMP_CXX)
endif()
if(SPFFT_MPI)
  target_compile_definitions(bench_spfft PRIVATE SPFFT_BENCH_MPI)
  target_link_libraries(bench_spfft PRIVATE SpFFT::mpi)
endif()
if(SPFFT_GPU)
  find_package(Threads REQUIRED)
  target_link_libraries(bench_spfft PRIVATE Threads::Threads)
  target_sources(bench_spfft PRIVATE multiply.cu)
  target_include_directories(bench_spfft
    PRIVATE
      "${PROJECT_SOURCE_DIR}/src"
      "${PROJECT_BINARY_DIR}/src"
  )
  target_compile_definitions(bench_spfft PRIVATE SPFFT_BENCH_GPU)
  if(SPFFT_CUDA)
    set_target_properties(bench_spfft PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    target_compile_definitions(bench_spfft PRIVATE SPFFT_BENCH_CUDA)
    target_link_libraries(bench_spfft PRIVATE CUDA::cudart)
  elseif(SPFFT_ROCM)
    set_source_files_properties(multiply.cu PROPERTIES LANGUAGE HIP)
    set_target_properties(bench_spfft PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON)
    target_compile_definitions(bench_spfft PRIVATE SPFFT_BENCH_ROCM)
    target_link_libraries(bench_spfft PRIVATE hip::host)
  endif()
endif()
spfft_apply_warnings(bench_spfft)
