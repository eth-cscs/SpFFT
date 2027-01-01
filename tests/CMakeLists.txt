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

add_executable(test_local test_local.cpp)
target_link_libraries(test_local PRIVATE SpFFT::spfft GTest::gtest_main)
target_include_directories(test_local PRIVATE "${PROJECT_SOURCE_DIR}/src")
spfft_apply_warnings(test_local)
gtest_discover_tests(test_local PROPERTIES ${_spfft_gpu_test_properties})

add_executable(test_c_api test_c_api.cpp)
target_link_libraries(test_c_api PRIVATE SpFFT::spfft GTest::gtest_main)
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
  target_include_directories(test_gpu PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(test_gpu PRIVATE SpFFT::spfft GTest::gtest_main)
  if(SPFFT_CUDA)
    target_link_libraries(test_gpu PRIVATE CUDA::cudart)
  elseif(SPFFT_ROCM)
    target_link_libraries(test_gpu PRIVATE hip::host)
  endif()
  spfft_apply_warnings(test_gpu)
  gtest_discover_tests(test_gpu PROPERTIES ${_spfft_gpu_test_properties})
endif()

if(SPFFT_MPI)
  add_executable(test_mpi
    run_mpi_tests.cpp
    gtest_mpi.cpp
    test_mpi.cpp
  )
  target_include_directories(test_mpi PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(test_mpi PRIVATE SpFFT::mpi GTest::gtest)
  if(SPFFT_CUDA)
    target_link_libraries(test_mpi PRIVATE CUDA::cudart)
  elseif(SPFFT_ROCM)
    target_link_libraries(test_mpi PRIVATE hip::host)
  endif()
  spfft_apply_warnings(test_mpi)

  if(MPIEXEC_EXECUTABLE)
    # A separate executable confines the replacement operator new to the failure test.
    # Shared library allocation interposition is platform dependent.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      add_executable(test_mpi_alloc run_mpi_tests.cpp gtest_mpi.cpp test_mpi_alloc.cpp)
      target_link_libraries(test_mpi_alloc PRIVATE SpFFT::mpi GTest::gtest)
      spfft_apply_warnings(test_mpi_alloc)
      add_test(NAME test_mpi_alloc
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                ${MPIEXEC_PREFLAGS} ${SPFFT_MPIEXEC_EXTRA_FLAGS}
                $<TARGET_FILE:test_mpi_alloc> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(test_mpi_alloc PROPERTIES PROCESSORS 2 TIMEOUT 90)
    endif()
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
        ${_spfft_gpu_test_properties}
      )
    endforeach()
  else()
    message(WARNING "MPIEXEC_EXECUTABLE not found; MPI tests will not be registered with CTest.")
  endif()
endif()

if(SPFFT_FORTRAN)
  add_executable(test_fortran test_fortran.F90)
  target_link_libraries(test_fortran PRIVATE SpFFT::fortran)
  if(SPFFT_MPI)
    target_compile_definitions(test_fortran PRIVATE TEST_MPI)
  endif()
  spfft_apply_warnings(test_fortran)
  add_test(NAME test_fortran COMMAND test_fortran)
  # Cases that must stop the program with an error message.
  add_test(NAME test_fortran_copy COMMAND test_fortran copy)
  set_tests_properties(test_fortran_copy PROPERTIES
    PASS_REGULAR_EXPRESSION "spfft_options cannot be copied"
    FAIL_REGULAR_EXPRESSION "not reached"
  )
  add_test(NAME test_fortran_error COMMAND test_fortran error)
  set_tests_properties(test_fortran_error PROPERTIES
    PASS_REGULAR_EXPRESSION "spfft_plan_c2c_double%create .indices must have the shape .3, n.. failed"
    FAIL_REGULAR_EXPRESSION "not reached"
  )
  if(_spfft_gpu_test_properties)
    set_tests_properties(test_fortran test_fortran_copy test_fortran_error
      PROPERTIES ${_spfft_gpu_test_properties})
  endif()

  if(SPFFT_GPU)
    add_executable(test_fortran_gpu test_fortran_gpu.f90)
    target_link_libraries(test_fortran_gpu PRIVATE SpFFT::fortran)
    spfft_apply_warnings(test_fortran_gpu)
    add_test(NAME test_fortran_gpu COMMAND test_fortran_gpu)
    set_tests_properties(test_fortran_gpu PROPERTIES ${_spfft_gpu_test_properties})
  endif()

  if(SPFFT_MPI)
    find_package(MPI COMPONENTS Fortran REQUIRED)
    add_executable(test_fortran_mpi test_fortran_mpi.f90)
    target_link_libraries(test_fortran_mpi PRIVATE SpFFT::fortran MPI::MPI_Fortran)
    spfft_apply_warnings(test_fortran_mpi)
    if(MPIEXEC_EXECUTABLE)
      foreach(np IN ITEMS 1 3)
        add_test(
          NAME test_fortran_mpi_np${np}
          COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                  ${MPIEXEC_PREFLAGS} ${SPFFT_MPIEXEC_EXTRA_FLAGS}
                  $<TARGET_FILE:test_fortran_mpi> ${MPIEXEC_POSTFLAGS}
        )
        set_tests_properties(test_fortran_mpi_np${np} PROPERTIES
          PROCESSORS ${np}
          ${_spfft_gpu_test_properties}
        )
      endforeach()
    endif()
  endif()
endif()

# Compares the Fortran sources with the C headers, so it needs no Fortran compiler.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND)
  add_test(NAME check_fortran_bindings
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/check_fortran_bindings.py")
endif()

# The GPU planner is ordinary C++ and can be tested on machines without an accelerator.
# In static GPU builds, fft_planner.cpp is already archived inside libspfft.a.
get_target_property(_spfft_lib_type spfft TYPE)
set(_spfft_gpu_planner_sources test_gpu_planner.cpp)
if(NOT (SPFFT_GPU AND _spfft_lib_type STREQUAL "STATIC_LIBRARY"))
  list(APPEND _spfft_gpu_planner_sources ../src/spfft/gpu/fft_planner.cpp)
endif()
add_executable(test_gpu_planner ${_spfft_gpu_planner_sources})
unset(_spfft_lib_type)
unset(_spfft_gpu_planner_sources)
target_include_directories(test_gpu_planner
  PRIVATE
    "${PROJECT_SOURCE_DIR}/src"
    "${PROJECT_BINARY_DIR}/src"
)
target_link_libraries(test_gpu_planner PRIVATE SpFFT::spfft GTest::gtest_main)
spfft_apply_warnings(test_gpu_planner)
gtest_discover_tests(test_gpu_planner)
