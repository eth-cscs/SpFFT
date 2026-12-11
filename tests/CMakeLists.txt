# SPDX-License-Identifier: BSD-3-Clause

if(SPFFT_FETCH_GOOGLETEST)
  find_package(GTest QUIET)
  if(NOT GTest_FOUND)
    set(BUILD_GMOCK OFF)
    set(INSTALL_GTEST OFF)
    set(gtest_force_shared_crt ON)

    include(FetchContent)
    FetchContent_Declare(
      googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
      URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
    )
    FetchContent_MakeAvailable(googletest)
  endif()
else()
  find_package(GTest REQUIRED)
endif()

include(GoogleTest)

# Discover tests when CTest runs rather than right after linking: with GPU backends the test
# binaries cannot even be loaded on a build machine without a GPU driver.
set(CMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE PRE_TEST)

# GPU tests must not run concurrently under `ctest -j`. test_local, test_c_api and test_c_compat
# also use the GPU in GPU builds (ProcessingUnit::Auto).
set(_spfft_gpu_test_properties)
if(SPFFT_GPU)
  set(_spfft_gpu_test_properties RESOURCE_LOCK gpu)
endif()

# The GPU tests run with each FFT backend of the build, selected through
# SPFFT_TEST_GPU_FFT_BACKEND (see test_util.hpp): CUDA builds with cuFFT, then again with VkFFT;
# ROCm builds with Auto, which is VkFFT there.
set(_spfft_fft_backend_env)
set(_spfft_extra_fft_backends)
if(SPFFT_CUDA)
  set(_spfft_fft_backend_env ENVIRONMENT "SPFFT_TEST_GPU_FFT_BACKEND=cufft")
  list(APPEND _spfft_extra_fft_backends vkfft)
endif()

add_executable(test_local test_local.cpp)
target_link_libraries(test_local PRIVATE SpFFT::spfft FFTW::fftw3 GTest::gtest_main)
spfft_apply_warnings(test_local)
gtest_discover_tests(test_local PROPERTIES ${_spfft_gpu_test_properties})

add_executable(test_c_api test_c_api.cpp)
target_link_libraries(test_c_api PRIVATE SpFFT::spfft FFTW::fftw3 GTest::gtest_main)
spfft_apply_warnings(test_c_api)
gtest_discover_tests(test_c_api PROPERTIES ${_spfft_gpu_test_properties})

add_executable(test_c_compat test_c_compat.c)
set_target_properties(test_c_compat PROPERTIES
  C_STANDARD 11
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
)
target_link_libraries(test_c_compat PRIVATE SpFFT::spfft)
if(SPFFT_MPI)
  find_package(MPI COMPONENTS C REQUIRED)
  target_link_libraries(test_c_compat PRIVATE MPI::MPI_C)
endif()
spfft_apply_warnings(test_c_compat)
add_test(NAME test_c_compat COMMAND test_c_compat)
if(_spfft_gpu_test_properties)
  set_tests_properties(test_c_compat PROPERTIES ${_spfft_gpu_test_properties})
endif()

if(SPFFT_GPU)
  add_executable(test_gpu test_gpu.cpp)
    target_link_libraries(test_gpu PRIVATE SpFFT::spfft FFTW::fftw3 GTest::gtest_main)
  if(SPFFT_CUDA)
    target_link_libraries(test_gpu PRIVATE CUDA::cudart)
  elseif(SPFFT_ROCM)
    target_link_libraries(test_gpu PRIVATE hip::host)
  endif()
  spfft_apply_warnings(test_gpu)
  gtest_discover_tests(test_gpu
    PROPERTIES ${_spfft_fft_backend_env} ${_spfft_gpu_test_properties}
  )
  foreach(_backend IN LISTS _spfft_extra_fft_backends)
    gtest_discover_tests(test_gpu
      TEST_PREFIX "${_backend}."
      PROPERTIES
        ENVIRONMENT "SPFFT_TEST_GPU_FFT_BACKEND=${_backend}"
        ${_spfft_gpu_test_properties}
    )
  endforeach()
endif()

if(SPFFT_MPI)
  add_executable(test_mpi
    run_mpi_tests.cpp
    gtest_mpi.cpp
    test_mpi.cpp
  )
    target_link_libraries(test_mpi PRIVATE SpFFT::mpi FFTW::fftw3 GTest::gtest)
  if(SPFFT_CUDA)
    target_link_libraries(test_mpi PRIVATE CUDA::cudart)
  elseif(SPFFT_ROCM)
    target_link_libraries(test_mpi PRIVATE hip::host)
  endif()
  spfft_apply_warnings(test_mpi)

  if(MPIEXEC_EXECUTABLE)
    foreach(np IN ITEMS 1 2 3 4)
      add_test(
        NAME test_mpi_np${np}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                ${MPIEXEC_PREFLAGS} ${SPFFT_MPIEXEC_EXTRA_FLAGS}
                $<TARGET_FILE:test_mpi> ${MPIEXEC_POSTFLAGS}
      )
      # Lets `ctest -j` account for the ranks each test occupies.
      set_tests_properties(test_mpi_np${np} PROPERTIES
        PROCESSORS ${np}
        ${_spfft_fft_backend_env}
        ${_spfft_gpu_test_properties}
      )
      # The tests that depend on the FFT backend, with each other backend.
      foreach(_backend IN LISTS _spfft_extra_fft_backends)
        add_test(
          NAME test_mpi_np${np}_${_backend}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                  ${MPIEXEC_PREFLAGS} ${SPFFT_MPIEXEC_EXTRA_FLAGS}
                  $<TARGET_FILE:test_mpi> ${MPIEXEC_POSTFLAGS}
                  --gtest_filter=*Gpu*:*TransformFailureOnOneRank*
        )
        set_tests_properties(test_mpi_np${np}_${_backend} PROPERTIES
          PROCESSORS ${np}
          ENVIRONMENT "SPFFT_TEST_GPU_FFT_BACKEND=${_backend}"
          ${_spfft_gpu_test_properties}
        )
      endforeach()
    endforeach()
  else()
    message(WARNING "MPIEXEC_EXECUTABLE not found; MPI tests will not be registered with CTest.")
  endif()
endif()
