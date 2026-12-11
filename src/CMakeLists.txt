# SPDX-License-Identifier: BSD-3-Clause

add_library(spfft)
add_library(SpFFT::spfft ALIAS spfft)

target_sources(spfft
  PRIVATE
    spfft/c_api.cpp
    spfft/communicator.cpp
    spfft/exceptions.cpp
    spfft/host/fftw_mutex.cpp
    spfft/options.cpp
    spfft/plan_c2c.cpp
    spfft/plan_r2c.cpp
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
      "${PROJECT_SOURCE_DIR}/include/spfft/plan_c2c.hpp"
      "${PROJECT_SOURCE_DIR}/include/spfft/plan_r2c.hpp"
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

target_link_libraries(spfft PRIVATE FFTW::fftw3 FFTW::fftw3f)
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
# cuFFT LTO callback <name>, defined in spfft/gpu/<name>.cu: compiled to an LTO-IR fatbin for
# CMAKE_CUDA_ARCHITECTURES and embedded into spfft_gpu as spfft::detail::<name>_fatbin[] and
# <name>_fatbin_size. The remaining arguments are the headers it includes from src/.
function(spfft_add_lto_callback name)
  # The custom commands below call the CUDA compiler with nvcc options.
  if(NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    message(FATAL_ERROR
      "SPFFT_GPU_BACKEND=CUDA compiles the cuFFT LTO callbacks with nvcc, but the CUDA compiler "
      "is ${CMAKE_CUDA_COMPILER_ID} (${CMAKE_CUDA_COMPILER}).")
  endif()
  # The callbacks are LTO-IR for the listed architectures: there must be at least one.
  if(NOT CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "OFF")
    message(FATAL_ERROR
      "SPFFT_GPU_BACKEND=CUDA requires CMAKE_CUDA_ARCHITECTURES (e.g. native, all-major or a list "
      "such as 80;90) for the cuFFT LTO callbacks.")
  endif()
  if(CMAKE_CUDA_ARCHITECTURES MATCHES "^(native|all|all-major)$")
    set(_arch_flags "-arch=${CMAKE_CUDA_ARCHITECTURES}" -dlto)
  else()
    set(_arch_flags)
    foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
      string(REGEX REPLACE "-(real|virtual)$" "" _arch "${_arch}")
      list(APPEND _arch_flags "-gencode=arch=compute_${_arch},code=lto_${_arch}")
    endforeach()
    # e.g. 80-real;80-virtual: one LTO-IR per architecture.
    list(REMOVE_DUPLICATES _arch_flags)
  endif()
  set(_host_flags)
  if(CMAKE_CUDA_HOST_COMPILER)
    set(_host_flags -ccbin "${CMAKE_CUDA_HOST_COMPILER}")
  endif()
  # The toolkit headers (cufftXt.h) can live outside nvcc's default include path, e.g. the math
  # libraries of the NVIDIA HPC SDK.
  list(TRANSFORM CUDAToolkit_INCLUDE_DIRS PREPEND "-I" OUTPUT_VARIABLE _toolkit_includes)
  # The user's CUDA flags (e.g. -allow-unsupported-compiler), as for the other CUDA sources.
  separate_arguments(_user_flags NATIVE_COMMAND "${CMAKE_CUDA_FLAGS}")

  set(_src "${CMAKE_CURRENT_SOURCE_DIR}/spfft/gpu/${name}.cu")
  set(_fatbin "${CMAKE_CURRENT_BINARY_DIR}/lto_callbacks/${name}.fatbin")
  set(_cpp "${CMAKE_CURRENT_BINARY_DIR}/lto_callbacks/${name}_fatbin.cpp")
  list(TRANSFORM ARGN PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/" OUTPUT_VARIABLE _headers)
  add_custom_command(
    OUTPUT "${_fatbin}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/lto_callbacks"
    COMMAND "${CMAKE_CUDA_COMPILER}" ${_host_flags} ${_user_flags} -std=c++20 -O3 -rdc=true -fatbin
            ${_arch_flags} "-I${CMAKE_CURRENT_SOURCE_DIR}" ${_toolkit_includes} "${_src}"
            -o "${_fatbin}"
    DEPENDS "${_src}" ${_headers}
    COMMENT "Compiling cuFFT LTO callback ${name}"
    COMMAND_EXPAND_LISTS
    VERBATIM
  )
  add_custom_command(
    OUTPUT "${_cpp}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${_fatbin}" "-DOUTPUT=${_cpp}" "-DNAME=${name}_fatbin"
            -P "${PROJECT_SOURCE_DIR}/cmake/embed_binary.cmake"
    DEPENDS "${_fatbin}" "${PROJECT_SOURCE_DIR}/cmake/embed_binary.cmake"
    COMMENT "Embedding cuFFT LTO callback ${name}"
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

  # Sources that use the GPU runtime, GPU kernels or the FFT libraries (VkFFT, and cuFFT in CUDA
  # builds). They form a separate object library, so only they see the CUDA/HIP and VkFFT
  # headers. Host sources reach the GPU backend through gpu/engine.hpp and gpu/memory.hpp, which
  # include no GPU runtime headers. The FFT backends are selected at runtime (gpu/backend.cpp).
  add_library(spfft_gpu OBJECT
    spfft/gpu/backend.cpp
    spfft/gpu/engine.cpp
    spfft/gpu/memory.cpp
    spfft/gpu/kernels.cu
    spfft/gpu/vkfft.cpp
  )
  if(SPFFT_CUDA)
    target_sources(spfft_gpu PRIVATE spfft/gpu/cufft.cpp)
  endif()
  set_target_properties(spfft_gpu PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    CUDA_VISIBILITY_PRESET hidden
    HIP_VISIBILITY_PRESET hidden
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
  )
  if(VkFFT_INCLUDE_DIRS)
    target_include_directories(spfft_gpu SYSTEM PRIVATE ${VkFFT_INCLUDE_DIRS})
  elseif(TARGET VkFFT::VkFFT)
    target_link_libraries(spfft_gpu PRIVATE VkFFT::VkFFT)
  endif()
  if(SPFFT_MPI)
    target_link_libraries(spfft_gpu PRIVATE MPI::MPI_CXX)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"
     AND NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set_source_files_properties(spfft/gpu/vkfft.cpp PROPERTIES COMPILE_OPTIONS "-w")
  elseif(MSVC)
    set_source_files_properties(spfft/gpu/vkfft.cpp PROPERTIES COMPILE_OPTIONS "/W0")
  endif()

  if(SPFFT_CUDA)
    set_target_properties(spfft_gpu PROPERTIES
      CUDA_STANDARD 20
      CUDA_STANDARD_REQUIRED ON
      CUDA_EXTENSIONS OFF
    )
    # LTO callbacks only work with the shared cuFFT library, also in static SpFFT builds.
    set(_spfft_gpu_libs CUDA::cudart CUDA::cuda_driver CUDA::nvrtc CUDA::cufft)
    spfft_add_lto_callback(cufft_zxy_load spfft/gpu/cufft_fastdiv.hpp spfft/gpu/cufft_zxy.hpp)
    spfft_add_lto_callback(cufft_zxy_store spfft/gpu/cufft_fastdiv.hpp spfft/gpu/cufft_zxy.hpp)
  elseif(SPFFT_ROCM)
    set_source_files_properties(spfft/gpu/kernels.cu PROPERTIES LANGUAGE HIP)
    set_target_properties(spfft_gpu PROPERTIES
      HIP_STANDARD 20
      HIP_STANDARD_REQUIRED ON
      HIP_EXTENSIONS OFF
    )
    set(_spfft_gpu_libs hip::host hiprtc::hiprtc)
  endif()
  target_link_libraries(spfft_gpu PRIVATE ${_spfft_gpu_libs})
  spfft_apply_warnings(spfft_gpu)

  # Add the objects directly rather than linking spfft_gpu, which would then have to be part of
  # the export set. The GPU libraries are link-only for spfft, so host sources don't get their
  # include directories.
  target_sources(spfft PRIVATE $<TARGET_OBJECTS:spfft_gpu>)
  foreach(_lib IN LISTS _spfft_gpu_libs)
    target_link_libraries(spfft PRIVATE $<LINK_ONLY:${_lib}>)
  endforeach()
endif()

target_compile_features(spfft PUBLIC cxx_std_20)
spfft_apply_warnings(spfft)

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
    # FFTW through its libraries rather than "Requires.private: fftw3 fftw3f", which needs the
    # FFTW pkg-config files (FFTW is often found without them).
    set(_spfft_pc_deps FFTW::fftw3 FFTW::fftw3f)
    if(SPFFT_MPI)
      list(APPEND _spfft_pc_deps MPI::MPI_CXX)
    endif()
    if(SPFFT_OMP)
      list(APPEND _spfft_pc_deps OpenMP::OpenMP_CXX)
    endif()
    if(SPFFT_CUDA)
      list(APPEND _spfft_pc_deps CUDA::cudart CUDA::cuda_driver CUDA::nvrtc CUDA::cufft)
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

  if(SPFFT_IS_STATIC)
    install(FILES "${PROJECT_SOURCE_DIR}/cmake/modules/FindFFTW.cmake"
      DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/SpFFT/modules"
      COMPONENT SpFFT_Development
    )
  endif()
endif()
