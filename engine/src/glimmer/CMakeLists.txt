# engine/src/glimmer/CMakeLists.txt - Standalone & parent-compatible Muse-Glimmer 1.5 GGUF + DFlash-2 engine

cmake_minimum_required(VERSION 3.24)

get_filename_component(_glimmer_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

# Single-source-of-truth engine version from engine/CMakeLists.txt (matching nemochonk/CMakeLists.txt).
if(NOT DEFINED GLIMMER_VERSION OR GLIMMER_VERSION STREQUAL "")
  set(GLIMMER_VERSION "0.1.90")
  if(EXISTS "${_glimmer_engine_root}/CMakeLists.txt")
    file(STRINGS "${_glimmer_engine_root}/CMakeLists.txt" _glimmer_ver_lines
      REGEX "^project\\(strata VERSION [0-9]+\\.[0-9]+\\.[0-9]+")
    if(_glimmer_ver_lines)
      list(GET _glimmer_ver_lines 0 _glimmer_ver_line)
      if(_glimmer_ver_line MATCHES "VERSION ([0-9]+\\.[0-9]+\\.[0-9]+)")
        set(GLIMMER_VERSION "${CMAKE_MATCH_1}")
      endif()
    endif()
  endif()
endif()

set(_glimmer_standalone OFF)
option(STRATA_BUILD_TESTS "Build strata-glimmer unit tests" OFF)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_glimmer_standalone ON)
  project(strata-glimmer LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
  option(STRATA_ENABLE_CUDA "Enable CUDA backend" ON)
  if(STRATA_ENABLE_CUDA)
    # #4023: Snapshot whether the caller supplied CMAKE_CUDA_ARCHITECTURES or CUDAARCHS
    # BEFORE enable_language(CUDA), because CMake populates CMAKE_CUDA_ARCHITECTURES inside it.
    set(_glimmer_cuda_arch_defaulted OFF)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
      set(_glimmer_cuda_arch_defaulted ON)
    endif()

    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    if(_glimmer_cuda_arch_defaulted)
      if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
        set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90;120a;121a" CACHE STRING "CUDA architectures" FORCE)
      else()
        set(CMAKE_CUDA_ARCHITECTURES "70;75;80;86;89;90" CACHE STRING "CUDA architectures" FORCE)
      endif()
      message(STATUS "strata-glimmer: auto-selected CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES} (CUDA ${CMAKE_CUDA_COMPILER_VERSION})")
    endif()

    find_package(CUDAToolkit REQUIRED)
    find_package(Threads REQUIRED)
  endif()
else()
  if(NOT STRATA_ENABLE_CUDA)
    return()
  endif()
endif()

set(_glimmer_cpu_ffn_srcs
  glimmer_cpu_ffn_base.cpp
  glimmer_cpu_ffn_avx2.cpp
  glimmer_cpu_ffn_avx512.cpp
  glimmer_vision_avx2.cpp
  glimmer_vision_avx512.cpp
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|i686)$")
  set_source_files_properties(glimmer_cpu_ffn_base.cpp glimmer_vision.cpp glimmer_main.cpp PROPERTIES COMPILE_OPTIONS "-msse4.2;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c;-ffp-contract=off")
  set_source_files_properties(glimmer_cpu_ffn_avx2.cpp glimmer_vision_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
  set_source_files_properties(glimmer_cpu_ffn_avx512.cpp glimmer_vision_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=off")
endif()

set(_glimmer_includes
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_glimmer_engine_root}/third_party/stb
  ${_glimmer_engine_root}/include
)

set(_glimmer_libs
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  Threads::Threads
  ${CMAKE_DL_LIBS}
)
set(_glimmer_gpu_srcs
  glimmer_engine.cu
  nc_kquant_kernels.cu
  glimmer_vision_cuda.cu
)

add_executable(strata-glimmer
  glimmer_main.cpp
  glimmer_vision.cpp
  ${_glimmer_gpu_srcs}
  ${_glimmer_cpu_ffn_srcs}
)
if(COMMAND strata_utf8_manifest)
  strata_utf8_manifest(strata-glimmer)
endif()
if(_glimmer_standalone)
  set_target_properties(strata-glimmer PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
endif()
target_include_directories(strata-glimmer PRIVATE ${_glimmer_includes})
target_compile_definitions(strata-glimmer PRIVATE GLIMMER_VERSION="${GLIMMER_VERSION}" STRATA_VISION_CUDA=1)
target_compile_options(strata-glimmer PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
)
target_link_libraries(strata-glimmer PRIVATE ${_glimmer_libs})
set_target_properties(strata-glimmer PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

if(STRATA_BUILD_TESTS)
  add_executable(glimmer_unit_tests
    tests/glimmer_unit_tests.cu
    glimmer_vision.cpp
    glimmer_vision_cuda.cu
    nc_kquant_kernels.cu
    ${_glimmer_cpu_ffn_srcs}
  )
  if(COMMAND strata_utf8_manifest)
    strata_utf8_manifest(glimmer_unit_tests)
  endif()
  if(_glimmer_standalone)
    set_target_properties(glimmer_unit_tests PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  endif()
  target_include_directories(glimmer_unit_tests PRIVATE ${_glimmer_includes})
  target_compile_definitions(glimmer_unit_tests PRIVATE
    GLIMMER_VERSION="${GLIMMER_VERSION}"
    STRATA_VISION_CUDA=1
  )
  target_compile_options(glimmer_unit_tests PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>
    $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
  )
  target_link_libraries(glimmer_unit_tests PRIVATE ${_glimmer_libs})
  set_target_properties(glimmer_unit_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  enable_testing()
  add_test(NAME glimmer_unit_tests COMMAND glimmer_unit_tests)
  set_tests_properties(glimmer_unit_tests PROPERTIES SKIP_RETURN_CODE 77)
endif()
