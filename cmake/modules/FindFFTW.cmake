# SPDX-License-Identifier: BSD-3-Clause

# FindFFTW - Locate the FFTW3 library (double and/or single precision)
#
# Supported components:
#   fftw3   - Double-precision library (libfftw3), creates FFTW::fftw3
#   fftw3f  - Single-precision library (libfftw3f), creates FFTW::fftw3f
#
# If no components are specified, defaults to searching for fftw3.
#
# Hints:
#   FFTW_ROOT / ENV{FFTW_ROOT}   - Root prefix for FFTW3 (standard CMP0074)
#   FFTWF_ROOT / ENV{FFTWF_ROOT} - Optional override prefix for single-precision fftw3f (library
#                                  and header)
#
# Result variables:
#   FFTW_FOUND
#   FFTW_VERSION
#   FFTW_INCLUDE_DIRS
#   FFTW_LIBRARIES

include(FindPackageHandleStandardArgs)

function(_spfft_find_fftw_impl)
  set(_requested_components ${FFTW_FIND_COMPONENTS})
  if(NOT _requested_components)
    set(_requested_components fftw3)
  endif()

  # Optional hints from upstream FFTW3 CMake config files and pkg-config
  find_package(FFTW3 CONFIG QUIET)
  find_package(PkgConfig QUIET)
  if(PKG_CONFIG_FOUND)
    pkg_check_modules(PKG_FFTW3 QUIET "fftw3")
  endif()

  set(_include_hints)
  if(FFTW3_INCLUDE_DIRS)
    list(APPEND _include_hints ${FFTW3_INCLUDE_DIRS})
  endif()
  if(PKG_FFTW3_INCLUDE_DIRS)
    list(APPEND _include_hints ${PKG_FFTW3_INCLUDE_DIRS})
  endif()

  find_path(FFTW_INCLUDE_DIR
    NAMES "fftw3.h"
    HINTS ${_include_hints}
    PATH_SUFFIXES "include" "include/fftw"
  )
  mark_as_advanced(FFTW_INCLUDE_DIR)

  set(_version "")
  if(FFTW3_VERSION)
    set(_version "${FFTW3_VERSION}")
  elseif(PKG_FFTW3_VERSION)
    set(_version "${PKG_FFTW3_VERSION}")
  endif()

  set(_libs)
  set(_include_dirs)

  foreach(_comp IN LISTS _requested_components)
    if(_comp STREQUAL "fftw3")
      set(_lib_hints)
      if(FFTW3_LIBRARY_DIRS)
        list(APPEND _lib_hints ${FFTW3_LIBRARY_DIRS})
      endif()
      if(PKG_FFTW3_LIBRARY_DIRS)
        list(APPEND _lib_hints ${PKG_FFTW3_LIBRARY_DIRS})
      endif()

      find_library(FFTW_fftw3_LIBRARY
        NAMES "fftw3"
        HINTS ${_lib_hints}
      )
      mark_as_advanced(FFTW_fftw3_LIBRARY)

      if(FFTW_fftw3_LIBRARY AND FFTW_INCLUDE_DIR)
        set(FFTW_fftw3_FOUND TRUE PARENT_SCOPE)
        list(APPEND _libs "${FFTW_fftw3_LIBRARY}")
        list(APPEND _include_dirs "${FFTW_INCLUDE_DIR}")
        if(NOT TARGET FFTW::fftw3)
          add_library(FFTW::fftw3 UNKNOWN IMPORTED)
          set_target_properties(FFTW::fftw3 PROPERTIES
            IMPORTED_LOCATION "${FFTW_fftw3_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${FFTW_INCLUDE_DIR}"
          )
          if(FFTW_fftw3_LIBRARY MATCHES "\\.a$" OR "m" IN_LIST PKG_FFTW3_LIBRARIES)
            find_library(FFTW_MATH_LIBRARY NAMES m)
            mark_as_advanced(FFTW_MATH_LIBRARY)
            if(FFTW_MATH_LIBRARY)
              set_property(TARGET FFTW::fftw3 APPEND PROPERTY
                INTERFACE_LINK_LIBRARIES "${FFTW_MATH_LIBRARY}"
              )
            endif()
          endif()
        endif()
      else()
        set(FFTW_fftw3_FOUND FALSE PARENT_SCOPE)
      endif()

    elseif(_comp STREQUAL "fftw3f")
      set(_saved_prefix_path "${CMAKE_PREFIX_PATH}")
      set(_saved_fftw_root "${FFTW_ROOT}")
      set(_fftwf_roots)
      if(FFTWF_ROOT)
        list(APPEND _fftwf_roots "${FFTWF_ROOT}")
      endif()
      if(DEFINED ENV{FFTWF_ROOT} AND NOT "$ENV{FFTWF_ROOT}" STREQUAL "")
        list(APPEND _fftwf_roots "$ENV{FFTWF_ROOT}")
      endif()
      if(_fftwf_roots)
        # Allow FFTWF_ROOT to take precedence over FFTW_ROOT for single-precision lookup
        set(FFTW_ROOT ${_fftwf_roots} ${FFTW_ROOT})
        list(PREPEND CMAKE_PREFIX_PATH ${_fftwf_roots})
      endif()

      find_package(FFTW3f CONFIG QUIET)
      if(PKG_CONFIG_FOUND)
        pkg_check_modules(PKG_FFTW3F QUIET "fftw3f")
      endif()

      set(_lib_hints)
      if(FFTW3f_LIBRARY_DIRS)
        list(APPEND _lib_hints ${FFTW3f_LIBRARY_DIRS})
      endif()
      if(PKG_FFTW3F_LIBRARY_DIRS)
        list(APPEND _lib_hints ${PKG_FFTW3F_LIBRARY_DIRS})
      endif()

      find_library(FFTW_fftw3f_LIBRARY
        NAMES "fftw3f"
        HINTS ${_lib_hints}
      )
      mark_as_advanced(FFTW_fftw3f_LIBRARY)

      # The header of fftw3f, searched with its roots first: a prefix may hold only fftw3f.
      set(_include_hints_f)
      if(FFTW3f_INCLUDE_DIRS)
        list(APPEND _include_hints_f ${FFTW3f_INCLUDE_DIRS})
      endif()
      if(PKG_FFTW3F_INCLUDE_DIRS)
        list(APPEND _include_hints_f ${PKG_FFTW3F_INCLUDE_DIRS})
      endif()
      find_path(FFTW_fftw3f_INCLUDE_DIR
        NAMES "fftw3.h"
        HINTS ${_include_hints_f} ${_include_hints}
        PATH_SUFFIXES "include" "include/fftw"
      )
      mark_as_advanced(FFTW_fftw3f_INCLUDE_DIR)

      set(CMAKE_PREFIX_PATH "${_saved_prefix_path}")
      set(FFTW_ROOT "${_saved_fftw_root}")

      if(NOT _version)
        if(FFTW3f_VERSION)
          set(_version "${FFTW3f_VERSION}")
        elseif(PKG_FFTW3F_VERSION)
          set(_version "${PKG_FFTW3F_VERSION}")
        endif()
      endif()

      if(FFTW_fftw3f_LIBRARY AND FFTW_fftw3f_INCLUDE_DIR)
        set(FFTW_fftw3f_FOUND TRUE PARENT_SCOPE)
        list(APPEND _libs "${FFTW_fftw3f_LIBRARY}")
        list(APPEND _include_dirs "${FFTW_fftw3f_INCLUDE_DIR}")
        if(NOT TARGET FFTW::fftw3f)
          add_library(FFTW::fftw3f UNKNOWN IMPORTED)
          set_target_properties(FFTW::fftw3f PROPERTIES
            IMPORTED_LOCATION "${FFTW_fftw3f_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${FFTW_fftw3f_INCLUDE_DIR}"
          )
          if(FFTW_fftw3f_LIBRARY MATCHES "\\.a$" OR "m" IN_LIST PKG_FFTW3F_LIBRARIES)
            find_library(FFTW_MATH_LIBRARY NAMES m)
            mark_as_advanced(FFTW_MATH_LIBRARY)
            if(FFTW_MATH_LIBRARY)
              set_property(TARGET FFTW::fftw3f APPEND PROPERTY
                INTERFACE_LINK_LIBRARIES "${FFTW_MATH_LIBRARY}"
              )
            endif()
          endif()
        endif()
      else()
        set(FFTW_fftw3f_FOUND FALSE PARENT_SCOPE)
      endif()

    else()
      set(FFTW_${_comp}_FOUND FALSE PARENT_SCOPE)
    endif()
  endforeach()

  set(FFTW_VERSION "${_version}" PARENT_SCOPE)
  set(FFTW_LIBRARIES ${_libs} PARENT_SCOPE)
  if(_include_dirs)
    list(REMOVE_DUPLICATES _include_dirs)
  endif()
  set(FFTW_INCLUDE_DIRS "${_include_dirs}" PARENT_SCOPE)
endfunction()

_spfft_find_fftw_impl()

if(FFTW_FIND_COMPONENTS)
  # The headers of the components found (fftw3f may come from a prefix of its own).
  find_package_handle_standard_args(FFTW
    REQUIRED_VARS FFTW_INCLUDE_DIRS
    VERSION_VAR FFTW_VERSION
    HANDLE_COMPONENTS
  )
else()
  find_package_handle_standard_args(FFTW
    REQUIRED_VARS FFTW_INCLUDE_DIR FFTW_fftw3_LIBRARY
    VERSION_VAR FFTW_VERSION
  )
endif()
