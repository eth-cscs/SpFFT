# SPDX-License-Identifier: BSD-3-Clause

# CI check of an installed SpFFT with SPFFT_FORTRAN=ON: builds the Fortran examples against the CMake
# package in a project that enables no other language. A static SpFFT also needs CXX for linking the
# C++ runtime: configure with -DENABLE_CXX=ON.

cmake_minimum_required(VERSION 3.24)

option(ENABLE_CXX "Enable C++, which is needed to link a static SpFFT" OFF)
if(ENABLE_CXX)
  project(spfft_consumer_fortran LANGUAGES Fortran CXX)
else()
  project(spfft_consumer_fortran LANGUAGES Fortran)
endif()

find_package(SpFFT 2 REQUIRED COMPONENTS FORTRAN)

set(_examples "${CMAKE_CURRENT_SOURCE_DIR}/../../../examples")

add_executable(fortran_c2c_local "${_examples}/fortran_c2c_local.f90")
target_link_libraries(fortran_c2c_local PRIVATE SpFFT::fortran)

if(SpFFT_MPI)
  find_package(MPI COMPONENTS Fortran REQUIRED)
  if(MPI_Fortran_HAVE_F08_MODULE)
    add_executable(fortran_c2c_mpi "${_examples}/fortran_c2c_mpi.f90")
    target_link_libraries(fortran_c2c_mpi PRIVATE SpFFT::fortran MPI::MPI_Fortran)
  endif()
endif()
