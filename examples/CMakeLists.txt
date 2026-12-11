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

if(SPFFT_MPI)
  add_executable(example_c2c_mpi c2c_mpi.cpp)
  target_link_libraries(example_c2c_mpi PRIVATE SpFFT::mpi)
  spfft_apply_warnings(example_c2c_mpi)
  if(SPFFT_BUILD_TESTS AND MPIEXEC_EXECUTABLE)
    add_test(
      NAME example_c2c_mpi
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              ${SPFFT_MPIEXEC_EXTRA_FLAGS} $<TARGET_FILE:example_c2c_mpi> ${MPIEXEC_POSTFLAGS}
    )
    set_tests_properties(example_c2c_mpi PROPERTIES PROCESSORS 2)
    if(SPFFT_GPU)
      set_tests_properties(example_c2c_mpi PROPERTIES RESOURCE_LOCK gpu)
    endif()
  endif()
endif()
