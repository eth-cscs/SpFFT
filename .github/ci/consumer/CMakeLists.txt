# SPDX-License-Identifier: BSD-3-Clause

# CI check of an installed SpFFT: builds the examples against the CMake package with
# find_package(), the way an application would. Configure with CMAKE_PREFIX_PATH set to the
# install prefix.

cmake_minimum_required(VERSION 3.24)

project(spfft_consumer LANGUAGES C CXX)

find_package(SpFFT 2 REQUIRED)

set(_examples "${CMAKE_CURRENT_SOURCE_DIR}/../../../examples")

add_executable(c2c_local "${_examples}/c2c_local.cpp")
target_link_libraries(c2c_local PRIVATE SpFFT::spfft)

add_executable(c_api "${_examples}/c_api.c")
set_target_properties(c_api PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
find_library(_libm m)
if(_libm)
  target_link_libraries(c_api PRIVATE ${_libm})
endif()
target_link_libraries(c_api PRIVATE SpFFT::spfft)

if(SpFFT_MPI)
  add_executable(c2c_mpi "${_examples}/c2c_mpi.cpp")
  target_link_libraries(c2c_mpi PRIVATE SpFFT::mpi)
endif()
