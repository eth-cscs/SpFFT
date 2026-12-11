# SPDX-License-Identifier: BSD-3-Clause

# FindVkFFT - Locate the header-only VkFFT library
#
# Hints:
#   VkFFT_ROOT / ENV{VkFFT_ROOT} - Root prefix or source tree for VkFFT (standard CMP0074)
#
# Result variables:
#   VkFFT_FOUND
#   VkFFT_VERSION
#   VkFFT_INCLUDE_DIRS
#
# Imported targets:
#   VkFFT::VkFFT

include(FindPackageHandleStandardArgs)

function(_spfft_find_vkfft_impl)
  # Optional hints from a CMake package config if one is installed.
  find_package(VkFFT CONFIG QUIET)
  mark_as_advanced(VkFFT_DIR)

  set(_include_hints)
  if(TARGET VkFFT::VkFFT)
    get_target_property(_target_includes VkFFT::VkFFT INTERFACE_INCLUDE_DIRECTORIES)
    if(_target_includes)
      list(APPEND _include_hints ${_target_includes})
    endif()
  elseif(TARGET VkFFT)
    get_target_property(_target_includes VkFFT INTERFACE_INCLUDE_DIRECTORIES)
    if(_target_includes)
      list(APPEND _include_hints ${_target_includes})
    endif()
  endif()
  if(VkFFT_INCLUDE_DIRS)
    list(APPEND _include_hints ${VkFFT_INCLUDE_DIRS})
  endif()

  find_path(VkFFT_INCLUDE_DIR
    NAMES "vkFFT.h"
    HINTS ${_include_hints}
    PATH_SUFFIXES "vkFFT" "include" "include/vkFFT"
  )
  mark_as_advanced(VkFFT_INCLUDE_DIR)

  if(VkFFT_VERSION)
    set(VkFFT_VERSION "${VkFFT_VERSION}" PARENT_SCOPE)
  endif()

  if(VkFFT_INCLUDE_DIR)
    set(VkFFT_INCLUDE_DIRS "${VkFFT_INCLUDE_DIR}" PARENT_SCOPE)
    if(NOT TARGET VkFFT::VkFFT)
      add_library(VkFFT::VkFFT INTERFACE IMPORTED)
      set_target_properties(VkFFT::VkFFT PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${VkFFT_INCLUDE_DIR}"
      )
    endif()
  endif()
endfunction()

_spfft_find_vkfft_impl()

find_package_handle_standard_args(VkFFT
  REQUIRED_VARS VkFFT_INCLUDE_DIR
  VERSION_VAR VkFFT_VERSION
)
