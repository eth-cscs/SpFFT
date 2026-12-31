# SPDX-License-Identifier: BSD-3-Clause

# spfft_pkg_config_libs(<out_var> <target>...)
#
# Resolves the link requirements of the given (imported) targets into a space-separated string
# suitable for a pkg-config "Libs.private:" line, followed by the C++ runtime library. Used for
# static builds, where a consumer (possibly a C program) must link all private dependencies.
#
# The generator expressions that commonly wrap link requirements ($<LINK_ONLY:...>,
# $<HOST_LINK:...>, $<$<LINK_LANGUAGE:C|CXX>:...>, $<COMMA>, $<SEMICOLON>) are evaluated for a host
# link. Others cannot be evaluated at configure time: they are skipped with a warning.

# Whether the generator expressions in <value> are balanced: every "$<" closed by a later ">", and
# no ">" outside of one.
function(_spfft_pc_balanced out_var value)
  set(_depth 0)
  string(LENGTH "${value}" _length)
  set(_i 0)
  while(_i LESS _length)
    string(SUBSTRING "${value}" ${_i} 2 _pair)
    if(_pair STREQUAL "$<")
      math(EXPR _depth "${_depth} + 1")
      math(EXPR _i "${_i} + 2")
      continue()
    endif()
    string(SUBSTRING "${value}" ${_i} 1 _char)
    if(_char STREQUAL ">")
      math(EXPR _depth "${_depth} - 1")
      if(_depth LESS 0)
        set(${out_var} FALSE PARENT_SCOPE)
        return()
      endif()
    endif()
    math(EXPR _i "${_i} + 1")
  endwhile()
  if(_depth EQUAL 0)
    set(${out_var} TRUE PARENT_SCOPE)
  else()
    set(${out_var} FALSE PARENT_SCOPE)
  endif()
endfunction()

# Evaluates the supported generator expressions of the string in <var>. The result is a list:
# $<SEMICOLON> separates items.
function(_spfft_pc_eval_genex var)
  set(_value "${${var}}")
  string(REPLACE "$<COMMA>" "," _value "${_value}")
  # Unwrap one expression spanning the whole value, not "$<LINK_ONLY:a>$<LINK_ONLY:b>" (whose
  # greedy match "a>$<LINK_ONLY:b" is unbalanced).
  while(_value MATCHES "^\\$<(LINK_ONLY|HOST_LINK|\\$<LINK_LANGUAGE:(C|CXX)>):(.*)>$")
    set(_inner "${CMAKE_MATCH_3}")
    _spfft_pc_balanced(_ok "${_inner}")
    if(NOT _ok)
      break()
    endif()
    set(_value "${_inner}")
  endwhile()
  string(REPLACE "$<SEMICOLON>" ";" _value "${_value}")
  set(${var} "${_value}" PARENT_SCOPE)
endfunction()

# Appends the pkg-config entries <entry>... (spaces escaped).
function(_spfft_pc_append)
  foreach(_entry IN LISTS ARGN)
    string(REPLACE " " "\\ " _entry "${_entry}")
    set_property(GLOBAL APPEND PROPERTY _SPFFT_PC_LIBS "${_entry}")
  endforeach()
endfunction()

# Returns true in <out_var> if <value> still holds a generator expression, after warning about it.
function(_spfft_pc_unsupported out_var value target)
  if(value MATCHES "\\$<")
    message(AUTHOR_WARNING
      "spfft.pc: skipping a link requirement of ${target} that cannot be evaluated at configure "
      "time: ${value}")
    set(${out_var} TRUE PARENT_SCOPE)
  else()
    set(${out_var} FALSE PARENT_SCOPE)
  endif()
endfunction()

# The file of an imported target in <out_var>: IMPORTED_LOCATION, or IMPORTED_IMPLIB for stub
# libraries (e.g. CUDA::cuda_driver). As CMake, it prefers the per-configuration properties of the
# configuration a build of CMAKE_BUILD_TYPE uses (MAP_IMPORTED_CONFIG_<CONFIG>, else that
# configuration), then the plain properties, then the other imported configurations: release-like
# ones first, then the rest in their listed order.
function(_spfft_pc_location out_var target)
  set(_preferred)
  if(CMAKE_BUILD_TYPE)
    string(TOUPPER "${CMAKE_BUILD_TYPE}" _build_type)
    get_target_property(_mapped "${target}" MAP_IMPORTED_CONFIG_${_build_type})
    if(_mapped)
      list(APPEND _preferred ${_mapped})
    else()
      list(APPEND _preferred "${_build_type}")
    endif()
  endif()
  set(_fallback RELEASE RELWITHDEBINFO MINSIZEREL)
  get_target_property(_configs "${target}" IMPORTED_CONFIGURATIONS)
  if(_configs)
    list(APPEND _fallback ${_configs})
  endif()
  # <plain> stands for the plain properties.
  set(_candidates ${_preferred} "<plain>" ${_fallback})
  foreach(_config IN LISTS _candidates)
    string(TOUPPER "${_config}" _config)
    foreach(_property IN ITEMS IMPORTED_LOCATION IMPORTED_IMPLIB)
      if(_config STREQUAL "<PLAIN>")
        get_target_property(_location "${target}" ${_property})
      elseif(_config STREQUAL "")
        continue()
      else()
        get_target_property(_location "${target}" ${_property}_${_config})
      endif()
      if(_location)
        set(${out_var} "${_location}" PARENT_SCOPE)
        return()
      endif()
    endforeach()
  endforeach()
  set(${out_var} "" PARENT_SCOPE)
endfunction()

function(_spfft_pc_visit item parent)
  _spfft_pc_eval_genex(item)
  list(LENGTH item _count)
  if(_count GREATER 1)
    foreach(_sub IN LISTS item)
      _spfft_pc_visit("${_sub}" "${parent}")
    endforeach()
    return()
  endif()
  if(item STREQUAL "")
    return()
  endif()
  _spfft_pc_unsupported(_skip "${item}" "${parent}")
  if(_skip)
    return()
  endif()

  if(NOT TARGET "${item}")
    if(IS_ABSOLUTE "${item}" OR item MATCHES "^-")
      _spfft_pc_append("${item}")
    else()
      _spfft_pc_append("-l${item}")
    endif()
    return()
  endif()

  get_target_property(_aliased "${item}" ALIASED_TARGET)
  if(_aliased)
    set(item "${_aliased}")
  endif()
  # Only a cycle stops the walk: a target required again later must be linked again after the
  # libraries in between (static linking resolves left to right; duplicates are removed at the end).
  get_property(_stack GLOBAL PROPERTY _SPFFT_PC_STACK)
  if(item IN_LIST _stack)
    return()
  endif()
  set_property(GLOBAL APPEND PROPERTY _SPFFT_PC_STACK "${item}")

  get_target_property(_type "${item}" TYPE)
  get_target_property(_imported "${item}" IMPORTED)
  if(_imported AND NOT _type STREQUAL "INTERFACE_LIBRARY")
    _spfft_pc_location(_location "${item}")
    if(_location)
      _spfft_pc_append("${_location}")
    endif()
  endif()

  get_target_property(_dirs "${item}" INTERFACE_LINK_DIRECTORIES)
  if(_dirs)
    foreach(_dir_value IN LISTS _dirs)
      _spfft_pc_eval_genex(_dir_value)
      foreach(_dir IN LISTS _dir_value)
        _spfft_pc_unsupported(_skip "${_dir}" "${item}")
        if(NOT _skip AND NOT _dir STREQUAL "")
          _spfft_pc_append("-L${_dir}")
        endif()
      endforeach()
    endforeach()
  endif()

  get_target_property(_options "${item}" INTERFACE_LINK_OPTIONS)
  if(_options)
    foreach(_option_value IN LISTS _options)
      _spfft_pc_eval_genex(_option_value)
      foreach(_option IN LISTS _option_value)
        _spfft_pc_unsupported(_skip "${_option}" "${item}")
        if(_skip OR _option STREQUAL "")
          continue()
        endif()
        if(_option MATCHES "^SHELL:(.*)$")
          # Already shell-quoted: kept as is.
          set_property(GLOBAL APPEND PROPERTY _SPFFT_PC_LIBS "${CMAKE_MATCH_1}")
        elseif(_option MATCHES "^LINKER:SHELL:(.*)$")
          # Shell-quoted linker arguments: one -Wl, option with comma-separated arguments.
          separate_arguments(_args UNIX_COMMAND "${CMAKE_MATCH_1}")
          list(JOIN _args "," _args)
          _spfft_pc_append("-Wl,${_args}")
        elseif(_option MATCHES "^LINKER:(.*)$")
          _spfft_pc_append("-Wl,${CMAKE_MATCH_1}")
        else()
          _spfft_pc_append("${_option}")
        endif()
      endforeach()
    endforeach()
  endif()

  get_target_property(_libs "${item}" INTERFACE_LINK_LIBRARIES)
  if(_libs)
    foreach(_lib IN LISTS _libs)
      _spfft_pc_visit("${_lib}" "${item}")
    endforeach()
  endif()

  get_property(_stack GLOBAL PROPERTY _SPFFT_PC_STACK)
  list(REMOVE_AT _stack -1)
  set_property(GLOBAL PROPERTY _SPFFT_PC_STACK "${_stack}")
endfunction()

function(spfft_pkg_config_libs out_var)
  set_property(GLOBAL PROPERTY _SPFFT_PC_LIBS "")
  set_property(GLOBAL PROPERTY _SPFFT_PC_STACK "")
  foreach(_target IN LISTS ARGN)
    _spfft_pc_visit("${_target}" "${_target}")
  endforeach()

  # C++ runtime and math library (used by SpFFT itself), needed when the final link is done by a
  # C compiler.
  # Some toolchains list them by path.
  foreach(_lib IN LISTS CMAKE_CXX_IMPLICIT_LINK_LIBRARIES)
    if(_lib MATCHES "^(stdc\\+\\+|c\\+\\+|c\\+\\+abi|m)$")
      _spfft_pc_append("-l${_lib}")
    elseif(IS_ABSOLUTE "${_lib}")
      get_filename_component(_name "${_lib}" NAME)
      if(_name MATCHES "^lib(stdc\\+\\+|c\\+\\+|c\\+\\+abi|m)\\.(a|so|dylib)(\\.[0-9.]+)?$")
        _spfft_pc_append("${_lib}")
      endif()
    endif()
  endforeach()

  # Drop repeated libraries, keeping the last occurrence (static linking resolves left to right,
  # so a library must follow every library that needs it), but no other entries: flags can come in
  # pairs such as "-Xlinker <arg>", whose second part may legitimately repeat.
  get_property(_entries GLOBAL PROPERTY _SPFFT_PC_LIBS)
  list(REVERSE _entries)
  set(_result)
  set(_seen_libs)
  foreach(_entry IN LISTS _entries)
    if(IS_ABSOLUTE "${_entry}" OR _entry MATCHES "^-l")
      if(_entry IN_LIST _seen_libs)
        continue()
      endif()
      list(APPEND _seen_libs "${_entry}")
    endif()
    list(APPEND _result "${_entry}")
  endforeach()
  list(REVERSE _result)
  list(JOIN _result " " _result)
  set(${out_var} "${_result}" PARENT_SCOPE)
endfunction()
