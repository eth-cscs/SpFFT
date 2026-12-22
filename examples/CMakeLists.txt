# SPDX-License-Identifier: BSD-3-Clause

# Examples shown in the documentation (docs/examples). They are built and run as tests, so the
# code in the documentation is known to compile and work.

function(spfft_add_example name source)
  add_executable(example_${name} ${source})
  target_link_libraries(example_${name} PRIVATE SpFFT::spfft)
  spfft_apply_warnings(example_${name})
  if(SPFFT_BUILD_TESTS)
    add_test(NAME example_${name} COMMAND example_${name})
    if(SPFFT_GPU)
      set_tests_properties(example_${name} PROPERTIES RESOURCE_LOCK gpu)
    endif()
  endif()
endfunction()

spfft_add_example(c2c_local c2c_local.cpp)
spfft_add_example(r2c_local r2c_local.cpp)
spfft_add_example(allocator allocator.cpp)

spfft_add_example(c_api c_api.c)
set_target_properties(example_c_api PROPERTIES
  C_STANDARD 11
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
)
find_library(SPFFT_EXAMPLES_LIBM m)
if(SPFFT_EXAMPLES_LIBM)
  target_link_libraries(example_c_api PRIVATE ${SPFFT_EXAMPLES_LIBM})
endif()

# Runs on two MPI ranks as a test.
function(spfft_add_mpi_example name source)
  add_executable(example_${name} ${source})
  target_link_libraries(example_${name} PRIVATE ${ARGN})
  spfft_apply_warnings(example_${name})
  if(SPFFT_BUILD_TESTS AND MPIEXEC_EXECUTABLE)
    add_test(
      NAME example_${name}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              ${SPFFT_MPIEXEC_EXTRA_FLAGS} $<TARGET_FILE:example_${name}> ${MPIEXEC_POSTFLAGS}
    )
    set_tests_properties(example_${name} PROPERTIES PROCESSORS 2)
    if(SPFFT_GPU)
      set_tests_properties(example_${name} PROPERTIES RESOURCE_LOCK gpu)
    endif()
  endif()
endfunction()

if(SPFFT_MPI)
  spfft_add_mpi_example(c2c_mpi c2c_mpi.cpp SpFFT::mpi)
endif()

if(SPFFT_FORTRAN)
  spfft_add_example(fortran_c2c_local fortran_c2c_local.f90)
  target_link_libraries(example_fortran_c2c_local PRIVATE SpFFT::fortran)

  if(SPFFT_MPI)
    find_package(MPI COMPONENTS Fortran REQUIRED)
    if(MPI_Fortran_HAVE_F08_MODULE)
      spfft_add_mpi_example(fortran_c2c_mpi fortran_c2c_mpi.f90 SpFFT::fortran MPI::MPI_Fortran)
    else()
      message(STATUS "Example fortran_c2c_mpi is not built: MPI has no mpi_f08 module")
    endif()
  endif()
endif()
