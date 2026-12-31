# SPDX-License-Identifier: BSD-3-Clause

# The Fortran modules form a separate library, so libspfft does not depend on a Fortran runtime.

set(_spfft_fortran_sources spfft_errors.f90 spfft.f90)
if(SPFFT_MPI)
  include(CMakePushCheckState)
  include(CheckTypeSize)
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_LIBRARIES MPI::MPI_CXX)
  set(CMAKE_EXTRA_INCLUDE_FILES "mpi.h")
  check_type_size("MPI_Fint" SPFFT_SIZEOF_MPI_FINT LANGUAGE CXX)
  cmake_pop_check_state()
  if(SPFFT_SIZEOF_MPI_FINT EQUAL 4)
    set(SPFFT_MPI_FINT_KIND "c_int32_t")
  elseif(SPFFT_SIZEOF_MPI_FINT EQUAL 8)
    set(SPFFT_MPI_FINT_KIND "c_int64_t")
  elseif(SPFFT_SIZEOF_MPI_FINT EQUAL 2)
    set(SPFFT_MPI_FINT_KIND "c_int16_t")
  else()
    message(FATAL_ERROR "Unsupported sizeof(MPI_Fint) = '${SPFFT_SIZEOF_MPI_FINT}'")
  endif()
  configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/spfft_mpi.f90.in"
    "${CMAKE_CURRENT_BINARY_DIR}/spfft_mpi.f90"
    @ONLY
  )
  list(APPEND _spfft_fortran_sources "${CMAKE_CURRENT_BINARY_DIR}/spfft_mpi.f90")
endif()
if(SPFFT_GPU)
  list(APPEND _spfft_fortran_sources spfft_gpu.f90)
endif()

add_library(spfft_fortran ${_spfft_fortran_sources})
add_library(SpFFT::fortran ALIAS spfft_fortran)

set(_spfft_fortran_module_dir "${CMAKE_CURRENT_BINARY_DIR}/modules")
set_target_properties(spfft_fortran PROPERTIES
  EXPORT_NAME fortran
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR}
  Fortran_MODULE_DIRECTORY "${_spfft_fortran_module_dir}"
  WINDOWS_EXPORT_ALL_SYMBOLS ON
)
target_link_libraries(spfft_fortran PUBLIC spfft)
# Find libspfft next to this library when installed. The RUNPATH of an executable does not apply to
# the dependencies of its libraries, and linkers using --as-needed drop a libspfft that the
# executable does not call directly.
if(APPLE)
  set(_spfft_fortran_rpath "@loader_path" ${CMAKE_INSTALL_RPATH})
else()
  set(_spfft_fortran_rpath "$ORIGIN" ${CMAKE_INSTALL_RPATH})
endif()
set_target_properties(spfft_fortran PROPERTIES INSTALL_RPATH "${_spfft_fortran_rpath}")
target_include_directories(spfft_fortran
  INTERFACE
    "$<BUILD_INTERFACE:${_spfft_fortran_module_dir}>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/spfft/fortran>"
)
# The modules must stay valid Fortran 2008. The tests and examples use the default f2018, as gfortran
# warns about local variables of finalizable types with -std=f2008.
spfft_apply_warnings(spfft_fortran f2008)

if(SPFFT_INSTALL)
  install(TARGETS spfft_fortran
    EXPORT SpFFTTargets
    RUNTIME COMPONENT SpFFT_Runtime
    LIBRARY COMPONENT SpFFT_Runtime NAMELINK_COMPONENT SpFFT_Development
    ARCHIVE COMPONENT SpFFT_Development
  )
  # Module files work only with the compiler that wrote them. The sources are installed as well, so
  # that applications using another compiler can build the modules themselves.
  install(DIRECTORY "${_spfft_fortran_module_dir}/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/spfft/fortran"
    COMPONENT SpFFT_Development
  )
  install(FILES ${_spfft_fortran_sources}
    DESTINATION "${CMAKE_INSTALL_DATADIR}/spfft/fortran"
    COMPONENT SpFFT_Development
  )
endif()
