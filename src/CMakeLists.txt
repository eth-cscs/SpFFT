# SPDX-License-Identifier: BSD-3-Clause

add_library(spfft)
add_library(SpFFT::spfft ALIAS spfft)

target_sources(spfft
  PRIVATE
    spfft/c_api.cpp
    spfft/communicator.cpp
    spfft/exceptions.cpp
    spfft/host/simd_fft_double.cpp
    spfft/host/simd_fft_float.cpp
    spfft/options.cpp
    spfft/plan_3d_sparse_c2c.cpp
    spfft/plan_3d_sparse_r2c.cpp
    spfft/types.cpp
  PUBLIC
    FILE_SET HEADERS
    BASE_DIRS
      "${PROJECT_SOURCE_DIR}/include"
      "${PROJECT_BINARY_DIR}/include"
    FILES
      "${PROJECT_SOURCE_DIR}/include/spfft/allocator.hpp"
      "${PROJECT_SOURCE_DIR}/include/spfft/communicator.hpp"
      "${PROJECT_SOURCE_DIR}/include/spfft/enums.h"
      "${PROJECT_SOURCE_DIR}/include/spfft/errors.h"
      "${PROJECT_SOURCE_DIR}/include/spfft/exceptions.hpp"
      "${PROJECT_SOURCE_DIR}/include/spfft/options.hpp"
      "${PROJECT_SOURCE_DIR}/include/spfft/plan_3d_sparse_c2c.hpp"
      "${PROJECT_SOURCE_DIR}/include/spfft/plan_3d_sparse_r2c.hpp"
      "${PROJECT_SOURCE_DIR}/include/spfft/spfft.h"
      "${PROJECT_SOURCE_DIR}/include/spfft/spfft.hpp"
      "${PROJECT_SOURCE_DIR}/include/spfft/types.hpp"
      "${PROJECT_BINARY_DIR}/include/spfft/config.h"
      "${PROJECT_BINARY_DIR}/include/spfft/spfft_export.h"
)

set_target_properties(spfft PROPERTIES
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR}
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)

get_target_property(_spfft_type spfft TYPE)
if(_spfft_type STREQUAL "STATIC_LIBRARY")
  set(SPFFT_IS_STATIC TRUE)
  target_compile_definitions(spfft PUBLIC SPFFT_STATIC_DEFINE)
else()
  set(SPFFT_IS_STATIC FALSE)
endif()
# config.h (see the top-level CMakeLists.txt) must describe the same library type.
if((SPFFT_IS_STATIC AND NOT SPFFT_STATIC_LIBRARY) OR (NOT SPFFT_IS_STATIC AND SPFFT_STATIC_LIBRARY))
  message(FATAL_ERROR "SpFFT: library type (${_spfft_type}) does not match config.h")
endif()

include(GenerateExportHeader)
generate_export_header(spfft
  EXPORT_FILE_NAME "${PROJECT_BINARY_DIR}/include/spfft/spfft_export.h"
)

target_include_directories(spfft PRIVATE "${PROJECT_SOURCE_DIR}/src")

if(SPFFT_MPI)
  target_link_libraries(spfft PRIVATE MPI::MPI_CXX)

  # The MPI headers include <mpi.h>, so they live on a separate target that carries MPI as a
  # usage requirement. SpFFT::spfft itself stays usable without MPI headers.
  add_library(spfft_mpi INTERFACE)
  add_library(SpFFT::mpi ALIAS spfft_mpi)
  set_target_properties(spfft_mpi PROPERTIES EXPORT_NAME mpi)
  target_sources(spfft_mpi
    INTERFACE
      FILE_SET HEADERS
      BASE_DIRS "${PROJECT_SOURCE_DIR}/include"
      FILES
        "${PROJECT_SOURCE_DIR}/include/spfft/mpi.hpp"
        "${PROJECT_SOURCE_DIR}/include/spfft/spfft_mpi.h"
  )
  target_link_libraries(spfft_mpi INTERFACE spfft MPI::MPI_CXX)
endif()
if(SPFFT_OMP)
  target_link_libraries(spfft PRIVATE OpenMP::OpenMP_CXX)
endif()
# Embeds the source file <file> (relative to this directory) into spfft_gpu as
# spfft::detail::<name>[] and <name>_size, for the runtime compilation of the FFT kernels.
function(spfft_embed_source name file)
  set(_src "${CMAKE_CURRENT_SOURCE_DIR}/${file}")
  set(_cpp "${CMAKE_CURRENT_BINARY_DIR}/fft_sources/${name}.cpp")
  add_custom_command(
    OUTPUT "${_cpp}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${_src}" "-DOUTPUT=${_cpp}" "-DNAME=${name}"
            -P "${PROJECT_SOURCE_DIR}/cmake/embed_binary.cmake"
    DEPENDS "${_src}" "${PROJECT_SOURCE_DIR}/cmake/embed_binary.cmake"
    COMMENT "Embedding ${file}"
    VERBATIM
  )
  target_sources(spfft_gpu PRIVATE "${_cpp}")
endfunction()

if(SPFFT_GPU)
  target_sources(spfft
    PRIVATE
      spfft/gpu/api.cpp
      spfft/gpu/c_api.cpp
    PUBLIC
      FILE_SET HEADERS
      FILES
        # Self-contained: no CUDA/HIP runtime headers required.
        "${PROJECT_SOURCE_DIR}/include/spfft/gpu.hpp"
        "${PROJECT_SOURCE_DIR}/include/spfft/spfft_gpu.h"
  )

  # Sources that use the GPU runtime, the GPU kernels or runtime compilation. They form separate
  # object libraries, so only they see the CUDA/HIP headers. Host sources reach the GPU backend
  # through gpu/engine.hpp and gpu/memory.hpp, which include no GPU runtime headers.
  add_library(spfft_gpu OBJECT
    spfft/gpu/engine.cpp
    spfft/gpu/fft.cpp
    spfft/gpu/fft_planner.cpp
    spfft/gpu/fft_aot.cpp
    spfft/gpu/fft_rtc.cpp
    spfft/gpu/memory.cpp
  )
  # The kernel sources, compiled at runtime for the lengths without precompiled kernels.
  spfft_embed_source(sincos_turns_source spfft/sincos_turns.hpp)
  spfft_embed_source(fft_common_source spfft/gpu/fft_common.hpp)
  spfft_embed_source(fft_kernels_source spfft/gpu/fft_kernels.cuh)
  spfft_embed_source(fft_multi_source spfft/gpu/fft_multi.cuh)
  set_target_properties(spfft_gpu PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
  )
  if(SPFFT_IS_STATIC)
    target_compile_definitions(spfft_gpu PRIVATE SPFFT_STATIC_DEFINE)
  else()
    set_target_properties(spfft_gpu PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(spfft_gpu PRIVATE spfft_EXPORTS)
  endif()
  target_compile_features(spfft_gpu PRIVATE cxx_std_20)
  target_include_directories(spfft_gpu
    PRIVATE
      "${PROJECT_SOURCE_DIR}/include"
      "${PROJECT_BINARY_DIR}/include"
      "${PROJECT_SOURCE_DIR}/src"
      "${PROJECT_BINARY_DIR}/src"
  )
  if(SPFFT_MPI)
    target_link_libraries(spfft_gpu PRIVATE MPI::MPI_CXX)
  endif()
  if(SPFFT_CUDA)
    set(_spfft_gpu_libs CUDA::cudart CUDA::cuda_driver CUDA::nvrtc)
  elseif(SPFFT_ROCM)
    set(_spfft_gpu_libs hip::host hiprtc::hiprtc)
  endif()
  target_link_libraries(spfft_gpu PRIVATE ${_spfft_gpu_libs})
  spfft_apply_warnings(spfft_gpu)

  # Add the objects directly rather than linking spfft_gpu, which would then have to be part of
  # the export set. The GPU libraries are link-only for spfft, so host sources don't get their
  # include directories.
  target_sources(spfft PRIVATE $<TARGET_OBJECTS:spfft_gpu>)

  # The precompiled FFT kernels, one source per precision and direction to compile in parallel,
  # grouped by active architecture profile so each target architecture compiles only its own
  # profile.
  if(SPFFT_GPU_AOT_LENGTHS_COUNT GREATER 0)
    set(_spfft_aot_sources
      spfft/gpu/fft_aot_fp32_backward.cu
      spfft/gpu/fft_aot_fp32_forward.cu
      spfft/gpu/fft_aot_fp64_backward.cu
      spfft/gpu/fft_aot_fp64_forward.cu
      spfft/gpu/fft_aot_multiply.cu
    )
    if(SPFFT_CUDA)
      # Uncompressed device code: the first plan does not decompress all precompiled kernels.
      if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.4)
        set_source_files_properties(${_spfft_aot_sources} PROPERTIES COMPILE_OPTIONS "--no-compress")
      endif()
    elseif(SPFFT_ROCM)
      set_source_files_properties(${_spfft_aot_sources} PROPERTIES LANGUAGE HIP)
    endif()

    foreach(_prof IN LISTS SPFFT_GPU_AOT_PROFILES)
      set(_aot_ns "aot_${_prof}")
      set(_aot_target "spfft_gpu_aot_${_prof}")
      add_library(${_aot_target} OBJECT ${_spfft_aot_sources})
      set_target_properties(${_aot_target} PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        CUDA_VISIBILITY_PRESET hidden
        HIP_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
      )
      if(SPFFT_IS_STATIC)
        target_compile_definitions(${_aot_target} PRIVATE SPFFT_STATIC_DEFINE)
      else()
        set_target_properties(${_aot_target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
        target_compile_definitions(${_aot_target} PRIVATE spfft_EXPORTS)
      endif()
      target_compile_definitions(${_aot_target}
        PRIVATE
          SPFFT_AOT_NS=${_aot_ns}
      )
      if(_prof STREQUAL "all")
        target_compile_definitions(${_aot_target}
          PRIVATE
            SPFFT_AOT_ALL_PROFILES=1
            SPFFT_AOT_PROFILE_ID_STR=""
            SPFFT_AOT_NATIVE_TARGETS_STR=""
        )
      else()
        target_compile_definitions(${_aot_target}
          PRIVATE
            SPFFT_AOT_PROFILE_HEADER="spfft/gpu/tuning/profiles/${_prof}.hpp"
            SPFFT_AOT_PROFILE_SYMBOL=${_prof}
            SPFFT_AOT_PROFILE_ID_STR="${_prof}"
            SPFFT_AOT_NATIVE_TARGETS_STR="${SPFFT_GPU_AOT_PROFILE_ARCHS_${_prof}_NATIVE}"
        )
      endif()
      target_compile_features(${_aot_target} PRIVATE cxx_std_20)
      target_include_directories(${_aot_target}
        PRIVATE
          "${PROJECT_SOURCE_DIR}/include"
          "${PROJECT_BINARY_DIR}/include"
          "${PROJECT_SOURCE_DIR}/src"
          "${PROJECT_BINARY_DIR}/src"
      )
      if(SPFFT_CUDA)
        set_target_properties(${_aot_target} PROPERTIES
          CUDA_STANDARD 20
          CUDA_STANDARD_REQUIRED ON
          CUDA_EXTENSIONS OFF
        )
        if(NOT _prof STREQUAL "all")
          set_target_properties(${_aot_target} PROPERTIES
            CUDA_ARCHITECTURES "${SPFFT_GPU_AOT_PROFILE_ARCHS_${_prof}}"
          )
        endif()
      elseif(SPFFT_ROCM)
        set_target_properties(${_aot_target} PROPERTIES
          HIP_STANDARD 20
          HIP_STANDARD_REQUIRED ON
          HIP_EXTENSIONS OFF
        )
        if(NOT _prof STREQUAL "all")
          set_target_properties(${_aot_target} PROPERTIES
            HIP_ARCHITECTURES "${SPFFT_GPU_AOT_PROFILE_ARCHS_${_prof}}"
          )
        endif()
      endif()
      target_link_libraries(${_aot_target} PRIVATE ${_spfft_gpu_libs})
      spfft_apply_warnings(${_aot_target})
      target_sources(spfft PRIVATE $<TARGET_OBJECTS:${_aot_target}>)
    endforeach()
    unset(_prof)
    unset(_aot_ns)
    unset(_aot_target)
  endif()

  foreach(_lib IN LISTS _spfft_gpu_libs)
    target_link_libraries(spfft PRIVATE $<LINK_ONLY:${_lib}>)
  endforeach()
endif()

target_compile_features(spfft PUBLIC cxx_std_20)
spfft_apply_warnings(spfft)

if(SPFFT_MULTI_ARCH)
  target_compile_definitions(spfft PRIVATE SPFFT_MULTI_ARCH)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"
   AND NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
  set_source_files_properties(
    spfft/host/simd_fft_double.cpp
    spfft/host/simd_fft_float.cpp
    PROPERTIES COMPILE_OPTIONS "-Wno-psabi"
  )
endif()

if(SPFFT_EXTERNAL_HIGHWAY)
  target_link_libraries(spfft PRIVATE hwy::hwy)
elseif(SPFFT_IS_STATIC)
  # Bundle Highway's minimal runtime dispatch sources into static libspfft.a so that
  # install(EXPORT SpFFTTargets) and static consumers need no separate libhwy.a.
  set(_spfft_hwy_runtime_sources
    "${hwy_SOURCE_DIR}/hwy/abort.cc"
    "${hwy_SOURCE_DIR}/hwy/per_target.cc"
    "${hwy_SOURCE_DIR}/hwy/targets.cc"
  )
  add_library(spfft_hwy OBJECT ${_spfft_hwy_runtime_sources})
  set_target_properties(spfft_hwy PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    COMPILE_WARNING_AS_ERROR OFF
  )
  target_compile_features(spfft_hwy PRIVATE cxx_std_17)
  target_include_directories(spfft_hwy SYSTEM PRIVATE "${hwy_SOURCE_DIR}")
  target_compile_definitions(spfft_hwy PRIVATE
    $<TARGET_PROPERTY:hwy,INTERFACE_COMPILE_DEFINITIONS>
  )
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"
     AND NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    target_compile_options(spfft_hwy PRIVATE -Wno-psabi)
  endif()
  if(TARGET hwy)
    set_target_properties(hwy PROPERTIES EXCLUDE_FROM_ALL TRUE)
  endif()
  target_sources(spfft PRIVATE $<TARGET_OBJECTS:spfft_hwy>)
  target_include_directories(spfft SYSTEM PRIVATE "$<BUILD_INTERFACE:${hwy_SOURCE_DIR}>")
  target_compile_definitions(spfft PRIVATE
    $<TARGET_PROPERTY:hwy,INTERFACE_COMPILE_DEFINITIONS>
  )
  get_target_property(_spfft_hwy_libs hwy LINK_LIBRARIES)
  if(_spfft_hwy_libs)
    target_link_libraries(spfft PRIVATE $<LINK_ONLY:${_spfft_hwy_libs}>)
  endif()
else()
  target_include_directories(spfft SYSTEM PRIVATE "$<BUILD_INTERFACE:${hwy_SOURCE_DIR}>")
  target_link_libraries(spfft PRIVATE $<BUILD_INTERFACE:hwy::hwy>)
endif()

if(SPFFT_INSTALL)
  include(CMakePackageConfigHelpers)

  configure_package_config_file(
    "${PROJECT_SOURCE_DIR}/cmake/SpFFTConfig.cmake.in"
    "${PROJECT_BINARY_DIR}/SpFFTConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/SpFFT"
  )
  write_basic_package_version_file(
    "${PROJECT_BINARY_DIR}/SpFFTConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
  )

  # pkg-config file. The prefix is derived from the .pc file location, so the file stays
  # correct for `cmake --install --prefix <dir>` and relocated installs.
  if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
    set(SPFFT_PC_PREFIX "${CMAKE_INSTALL_PREFIX}")
    set(SPFFT_PC_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
  else()
    file(RELATIVE_PATH _spfft_pc_rel
      "/prefix/${CMAKE_INSTALL_LIBDIR}/pkgconfig" "/prefix"
    )
    string(REGEX REPLACE "/$" "" _spfft_pc_rel "${_spfft_pc_rel}")
    set(SPFFT_PC_PREFIX "\${pcfiledir}/${_spfft_pc_rel}")
    set(SPFFT_PC_LIBDIR "\${exec_prefix}/${CMAKE_INSTALL_LIBDIR}")
  endif()
  if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
    set(SPFFT_PC_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
  else()
    set(SPFFT_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
  endif()
  if(SPFFT_IS_STATIC)
    include(SpFFTPkgConfigHelpers)
    set(_spfft_pc_deps)
    if(SPFFT_EXTERNAL_HIGHWAY)
      list(APPEND _spfft_pc_deps hwy::hwy)
    endif()
    if(SPFFT_MPI)
      list(APPEND _spfft_pc_deps MPI::MPI_CXX)
    endif()
    if(SPFFT_OMP)
      list(APPEND _spfft_pc_deps OpenMP::OpenMP_CXX)
    endif()
    if(SPFFT_CUDA)
      list(APPEND _spfft_pc_deps CUDA::cudart CUDA::cuda_driver CUDA::nvrtc)
    elseif(SPFFT_ROCM)
      list(APPEND _spfft_pc_deps hip::host hiprtc::hiprtc)
    endif()
    spfft_pkg_config_libs(_spfft_pc_libs_private ${_spfft_pc_deps})

    set(SPFFT_PC_PRIVATE
      "Libs.private: ${_spfft_pc_libs_private}\n"
    )
    set(SPFFT_PC_CFLAGS " -DSPFFT_STATIC_DEFINE")
  else()
    set(SPFFT_PC_PRIVATE "")
    set(SPFFT_PC_CFLAGS "")
  endif()
  configure_file(
    "${PROJECT_SOURCE_DIR}/cmake/spfft.pc.in"
    "${PROJECT_BINARY_DIR}/spfft.pc"
    @ONLY
  )

  set(_spfft_install_targets spfft)
  if(SPFFT_MPI)
    list(APPEND _spfft_install_targets spfft_mpi)
  endif()
  install(TARGETS ${_spfft_install_targets}
    EXPORT SpFFTTargets
    RUNTIME COMPONENT SpFFT_Runtime
    LIBRARY COMPONENT SpFFT_Runtime NAMELINK_COMPONENT SpFFT_Development
    ARCHIVE COMPONENT SpFFT_Development
    FILE_SET HEADERS COMPONENT SpFFT_Development
  )

  install(EXPORT SpFFTTargets
    NAMESPACE SpFFT::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/SpFFT"
    COMPONENT SpFFT_Development
  )

  install(FILES
    "${PROJECT_BINARY_DIR}/SpFFTConfig.cmake"
    "${PROJECT_BINARY_DIR}/SpFFTConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/SpFFT"
    COMPONENT SpFFT_Development
  )

  install(FILES "${PROJECT_BINARY_DIR}/spfft.pc"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
    COMPONENT SpFFT_Development
  )
endif()
