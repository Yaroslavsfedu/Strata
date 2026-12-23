# cmake/strata_geometry.cmake - choose the model shape the kernels are compiled for (include/strata/core/geometry.hpp).
#
#   -DSTRATA_GEOMETRY=<name>        include/strata/core/geometries/<name>.hpp   (default: flash_next)
#   -DSTRATA_GEOMETRY_FILE=<path>   any geometry header, for a shape that is not in the tree yet (day one of a new model)
#
# With neither set (or STRATA_GEOMETRY=flash_next) nothing is added: no include directory, no definition, so the compile
# commands are the ones the build had before shapes were selectable.  Otherwise a one-line header
# <build>/strata_geometry/strata/core/geometry_selected.hpp names the chosen file and its directory goes first on the include
# path (geometry.hpp picks it up with __has_include).  Included by CMakeLists.txt
# before any target is declared.
set(STRATA_GEOMETRY "flash_next" CACHE STRING "model shape the kernels are compiled for: a header in include/strata/core/geometries")
set(STRATA_GEOMETRY_FILE "" CACHE FILEPATH "a geometry header outside the tree (overrides STRATA_GEOMETRY)")

get_filename_component(_strata_geo_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(_strata_geo_dir "${_strata_geo_root}/include/strata/core/geometries")
file(GLOB _strata_geo_all RELATIVE "${_strata_geo_dir}" "${_strata_geo_dir}/*.hpp")
string(REGEX REPLACE "\.hpp" "" _strata_geo_names "${_strata_geo_all}")
list(SORT _strata_geo_names)

set(_strata_geo_header "")
if(STRATA_GEOMETRY_FILE)
  if(NOT EXISTS "${STRATA_GEOMETRY_FILE}")
    message(FATAL_ERROR "STRATA_GEOMETRY_FILE=${STRATA_GEOMETRY_FILE} does not exist")
  endif()
  get_filename_component(_strata_geo_header "${STRATA_GEOMETRY_FILE}" ABSOLUTE)
  get_filename_component(_strata_geo_label "${STRATA_GEOMETRY_FILE}" NAME_WE)
elseif(NOT STRATA_GEOMETRY STREQUAL "flash_next")
  if(NOT EXISTS "${_strata_geo_dir}/${STRATA_GEOMETRY}.hpp")
    string(REPLACE ";" ", " _strata_geo_list "${_strata_geo_names}")
    message(FATAL_ERROR "STRATA_GEOMETRY=${STRATA_GEOMETRY}: no include/strata/core/geometries/${STRATA_GEOMETRY}.hpp (have: ${_strata_geo_list})")
  endif()
  set(_strata_geo_header "${_strata_geo_dir}/${STRATA_GEOMETRY}.hpp")
  set(_strata_geo_label "${STRATA_GEOMETRY}")
endif()

# The looped-core adapter (--loop-adapter, the owner's Qwen4-35B-A3B-Loop.safetensors, community #7673) is compiled into the q4_lite shape only:
# every other build (Flash-Next, Qwen3.6, Ling, Hy4, Inkling, SYCL ...) compiles the text it had before the adapter (STRATA_WITH_LOOP undefined).
set(STRATA_WITH_LOOP_BUILD OFF)
if(NOT STRATA_GEOMETRY_FILE AND STRATA_GEOMETRY STREQUAL "q4_lite")
  set(STRATA_WITH_LOOP_BUILD ON)
  add_compile_definitions(STRATA_WITH_LOOP=1)
  message(STATUS "strata: looped-core adapter compiled in (STRATA_WITH_LOOP)")
endif()

# The Qwen4-35B-A3B decode / prefill speed-ups (include/strata/core/q4_opt.hpp, ported from alesha-pro/Strata qwen4-opt): the q4_lite shape only,
# every other build compiles the text it had before (STRATA_Q4_OPT undefined).  STRATA_Q4_OPT=0 in the environment switches them off at run time.
# Enabled on CUDA builds.
if(NOT STRATA_GEOMETRY_FILE AND STRATA_GEOMETRY STREQUAL "q4_lite" AND STRATA_ENABLE_CUDA)
  add_compile_definitions(STRATA_Q4_OPT=1)
endif()
# SpecMoEOff++ PLE batch reads (PleTable::issue_batch_raw / collect_batch_raw, the 256-row stack path of PleReader::issue): the q4_lite shape only,
# on every backend.  Every other build (Flash-Next, Hy4-Flash GGUF, Ling, Inkling ...) compiles ngram.cpp, ngram.hpp and ple_reader.cpp as they were
# before (STRATA_Q4_PLE_BATCH_BUILD undefined: PleReader keeps its 64-row stack path).
if(NOT STRATA_GEOMETRY_FILE AND STRATA_GEOMETRY STREQUAL "q4_lite")
  add_compile_definitions(STRATA_Q4_PLE_BATCH_BUILD=1)
endif()

# Qwen4 .strata experts on the main engine (Q4S: Q4sExpertSource, the q4s_* GPU kernels, the Q4S CPU rows, layout v6, MTP.strata), the q4_lite
# shape of the CUDA engine only (STRATA_HAVE_Q4S).  Every other build - Flash-Next and the other shapes, CPU-only - compiles the
# text it had before: no q4lite sources, no zstd, no .strata reader, no q4s_expert.cu, and the shared files' Q4S code is compiled out.
# -DSTRATA_Q4S=OFF leaves it out of a q4_lite build.
option(STRATA_Q4S "CUDA q4_lite builds: compile the Qwen4 .strata (Q4S) expert route of the main engine" ON)
set(STRATA_HAVE_Q4S_BUILD OFF)
if(STRATA_Q4S AND NOT STRATA_GEOMETRY_FILE AND STRATA_GEOMETRY STREQUAL "q4_lite" AND STRATA_ENABLE_CUDA)
  set(STRATA_HAVE_Q4S_BUILD ON)
  add_compile_definitions(STRATA_HAVE_Q4S=1)
  message(STATUS "strata: Qwen4 .strata (Q4S) expert route compiled in (STRATA_HAVE_Q4S)")
endif()

if(_strata_geo_header)
  set(_strata_geo_out "${CMAKE_BINARY_DIR}/strata_geometry")
  file(MAKE_DIRECTORY "${_strata_geo_out}/strata/core")
  file(WRITE "${_strata_geo_out}/strata/core/geometry_selected.hpp.tmp"
       "// written by cmake/strata_geometry.cmake: the shape this build is compiled for\n#pragma once\n#include \"${_strata_geo_header}\"\n")
  configure_file("${_strata_geo_out}/strata/core/geometry_selected.hpp.tmp" "${_strata_geo_out}/strata/core/geometry_selected.hpp" COPYONLY)
  include_directories(BEFORE "${_strata_geo_out}")
  # --kv fp8 (include/strata/kernels/kv_fp8.hpp) is compiled into the non-default geometries only: the Flash-Next kernels stay the text they were
  add_compile_definitions(STRATA_KV_FP8=1)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_strata_geo_header}")
  message(STATUS "strata: compiled geometry ${_strata_geo_label} (${_strata_geo_header})")
else()
  message(STATUS "strata: compiled geometry flash_next (default)")
endif()
