# =============================================================================
# engine/src/nemochonk/CMakeLists.txt
#
# Standalone build & CTest orchestration for NemoChonk-Nano-95B-A7B (`strata-nemochonk`):
#   1. NEMOCHONK_CUDA=ON  (`NEMOCHONK_CUDA_ARCH`, default "75;86;89;120a;121a", plus
#      `STRATA_EXPERIMENTAL_SM60=ON` admitting Pascal/Volta "60;61;70")
#   2. Default (`NEMOCHONK_SIM_GPU=ON` when CUDA is OFF):
#      compiles all `.cpp` and `.cu` sources as C++20 (`-DNEMOCHONK_SIM_GPU=1`)
# =============================================================================
cmake_minimum_required(VERSION 3.24)
project(strata_nemochonk LANGUAGES C CXX)

get_filename_component(engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Read the single shared project version from engine/CMakeLists.txt
set(NEMOCHONK_VERSION "" CACHE STRING "Override engine version (empty: read engine/CMakeLists.txt)")
if(NOT NEMOCHONK_VERSION)
  file(READ "${engine_root}/CMakeLists.txt" _shared_cmake)
  string(REGEX MATCH "project\\(strata VERSION ([0-9]+(\\.[0-9]+)*)" _ "${_shared_cmake}")
  set(NEMOCHONK_VERSION "${CMAKE_MATCH_1}")
endif()
if(NOT NEMOCHONK_VERSION)
  message(FATAL_ERROR "strata-nemochonk: no engine version found in engine/CMakeLists.txt")
endif()
message(STATUS "strata-nemochonk version ${NEMOCHONK_VERSION}")

option(NEMOCHONK_CUDA "Build the NVIDIA CUDA engine" OFF)
set(NEMOCHONK_CUDA_ARCH "75;86;89;120a;121a" CACHE STRING "CUDA architectures (semicolon list)")
option(STRATA_EXPERIMENTAL_SM60 "Admit Pascal/Volta CUDA architectures (sm_60;sm_61;sm_70)" OFF)

option(NEMOCHONK_VENDORED_ZSTD "Link the bundled zstd decoder even when system libzstd exists" OFF)
option(STRATA_KEEP_SYMBOLS "Preserve host debug symbols in release binaries" OFF)

# GPU backend: CUDA, or the deterministic host simulator when CUDA is off
if(NEMOCHONK_CUDA)
  set(NEMOCHONK_SIM_GPU OFF)
else()
  set(NEMOCHONK_SIM_GPU ON)
endif()

find_package(Threads REQUIRED)

# --- ZSTD decoder (system libzstd unless NEMOCHONK_VENDORED_ZSTD=ON) ---
if(NOT NEMOCHONK_VENDORED_ZSTD)
  find_library(ZSTD_LIBRARY NAMES zstd libzstd zstd_static)
  find_path(ZSTD_INCLUDE_DIR zstd.h)
endif()
if(NOT NEMOCHONK_VENDORED_ZSTD AND ZSTD_LIBRARY AND ZSTD_INCLUDE_DIR)
  set(_zstd_link "${ZSTD_LIBRARY}")
  set(_zstd_inc "${ZSTD_INCLUDE_DIR}")
else()
  set(_zd "${engine_root}/third_party/zstd-dec")
  if(NOT TARGET strata_zstd_dec)
    add_library(strata_zstd_dec STATIC
      ${_zd}/common/debug.c
      ${_zd}/common/entropy_common.c
      ${_zd}/common/error_private.c
      ${_zd}/common/fse_decompress.c
      ${_zd}/common/xxhash.c
      ${_zd}/common/zstd_common.c
      ${_zd}/decompress/huf_decompress.c
      ${_zd}/decompress/zstd_ddict.c
      ${_zd}/decompress/zstd_decompress.c
      ${_zd}/decompress/zstd_decompress_block.c)
    target_include_directories(strata_zstd_dec PUBLIC ${_zd} ${_zd}/common ${_zd}/decompress)
    target_compile_definitions(strata_zstd_dec PRIVATE ZSTD_DISABLE_ASM=1)
  endif()
  set(_zstd_link strata_zstd_dec)
  set(_zstd_inc "")
endif()

# --- Core CPU library (`ncpack_core`) ---
set(_nc_core_cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_file.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_cpu_kernels.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_hw_policy.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_pack_verifier.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_tekken.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_suffix_drafter.cpp)

add_library(ncpack_core STATIC
  ${engine_root}/src/artifact/strata_reader.cpp
  ${engine_root}/src/quant/sk_codecs.cpp
  ${engine_root}/src/platform/direct_file.cpp
  ${_nc_core_cpp})
target_include_directories(ncpack_core PUBLIC
  ${engine_root}/include
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_zstd_inc})
target_link_libraries(ncpack_core PUBLIC ${_zstd_link} Threads::Threads)
target_compile_definitions(ncpack_core PUBLIC NEMOCHONK_VERSION="${NEMOCHONK_VERSION}")
if(STRATA_KEEP_SYMBOLS AND NOT MSVC)
  target_compile_options(ncpack_core PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-g>)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
  set_source_files_properties(${engine_root}/src/quant/sk_codecs.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_cpu_kernels.cpp")
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_cpu_kernels.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  endif()
endif()

# --- GPU / Simulator backend library (`ncpack_gpu`) ---
set(_nc_gpu_host_cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_prefix_cache.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_grammar_mask.cpp)
set(_nc_cu_srcs
  ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_tier_store.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_gdp.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_dsa_mqa.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_moe_tc.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_engine.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_bitplane_head.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_spec_graph.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_tier1_accel.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_ep_multigpu.cu)
if(NEMOCHONK_CUDA)
  set(_nc_cuda_arches ${NEMOCHONK_CUDA_ARCH})
  if(STRATA_EXPERIMENTAL_SM60)
    foreach(_sm IN ITEMS 60 61 70)
      if(NOT "${_sm}" IN_LIST _nc_cuda_arches)
        list(PREPEND _nc_cuda_arches "${_sm}")
      endif()
    endforeach()
  endif()
  set(CMAKE_CUDA_ARCHITECTURES ${_nc_cuda_arches})
  set(CMAKE_CUDA_STANDARD 20)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  if(_nc_cu_srcs)
    add_library(ncpack_gpu STATIC ${_nc_gpu_host_cpp} ${_nc_cu_srcs})
    target_include_directories(ncpack_gpu PUBLIC ${engine_root}/include ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(ncpack_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>)
    # NEMOCHONK_CUDA_REAL: host-compiled .cpp TUs (tests, CLI) must see the same real-GPU
    # Stream/Event/VmmArena layout as the nvcc-compiled .cu files (ODR).
    target_compile_definitions(ncpack_gpu PUBLIC NEMOCHONK_HAVE_GPU=1 NEMOCHONK_CUDA_REAL=1)
    if(STRATA_EXPERIMENTAL_SM60)
      target_compile_definitions(ncpack_gpu PUBLIC STRATA_EXPERIMENTAL_SM60=1)
    endif()
    # Resource usage per kernel in the build log (spill / stack audit)
    target_compile_options(ncpack_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--resource-usage>)
    target_link_libraries(ncpack_gpu PUBLIC ncpack_core CUDA::cudart CUDA::cuda_driver)
    set_target_properties(ncpack_gpu PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  else()
    add_library(ncpack_gpu INTERFACE)
    target_link_libraries(ncpack_gpu INTERFACE ncpack_core CUDA::cudart)
  endif()

else()
  # Default deterministic host GPU-simulator mode (`NEMOCHONK_SIM_GPU=ON`)
  if(_nc_cu_srcs)
    set_source_files_properties(${_nc_cu_srcs} PROPERTIES LANGUAGE CXX)
    add_library(ncpack_gpu STATIC ${_nc_gpu_host_cpp} ${_nc_cu_srcs})
    target_include_directories(ncpack_gpu PUBLIC ${engine_root}/include ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(ncpack_gpu PUBLIC NEMOCHONK_SIM_GPU=1)
    if(NOT MSVC)
      target_compile_options(ncpack_gpu PUBLIC -O3)
    endif()
    target_link_libraries(ncpack_gpu PUBLIC ncpack_core)
  else()
    add_library(ncpack_gpu INTERFACE)
    target_compile_definitions(ncpack_gpu INTERFACE NEMOCHONK_SIM_GPU=1)
    target_link_libraries(ncpack_gpu INTERFACE ncpack_core)
  endif()
endif()

# --- Main CLI binary (`strata-nemochonk`) ---
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_main.cpp")
  add_executable(strata-nemochonk-pack nemochonk_main.cpp)
  target_compile_definitions(strata-nemochonk-pack PRIVATE NEMOCHONK_VERSION="${NEMOCHONK_VERSION}")
  target_link_libraries(strata-nemochonk-pack PRIVATE ncpack_gpu ncpack_core)
  if(WIN32)
    target_link_libraries(strata-nemochonk-pack PRIVATE ws2_32)
  endif()
  if(NEMOCHONK_CUDA)
    set_target_properties(strata-nemochonk-pack PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  endif()
  if(NOT MSVC AND NEMOCHONK_SIM_GPU)
    target_compile_options(strata-nemochonk-pack PRIVATE -O3)
  endif()
endif()

# --- CTest Suite ---
enable_testing()
set(_tests_dir "${engine_root}/tests/nemochonk")
set(_fixture_dir "${CMAKE_BINARY_DIR}/nc_fixtures")
find_package(Python3 QUIET COMPONENTS Interpreter)

if(Python3_Interpreter_FOUND AND EXISTS "${_tests_dir}/nemochonk_pyref.py")
  add_test(NAME nc_make_fixtures
    COMMAND ${Python3_EXECUTABLE} -I ${_tests_dir}/nemochonk_pyref.py make-all ${_fixture_dir})
  set_tests_properties(nc_make_fixtures PROPERTIES FIXTURES_SETUP nc_fixtures)
endif()

function(nemochonk_add_test name)
  set(_src "${_tests_dir}/${name}.cpp")
  if(NOT EXISTS "${_src}")
    return()
  endif()
  add_executable(${name} "${_src}")
  target_include_directories(${name} PRIVATE ${engine_root}/include ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_definitions(${name} PRIVATE
    NEMOCHONK_REPO_ROOT="${engine_root}/.."
    NEMOCHONK_TEST_FIXTURE_DIR="${_fixture_dir}")
  if(NOT MSVC)
    target_compile_options(${name} PRIVATE -O3 -Wall -Wextra)
  endif()
  target_link_libraries(${name} PRIVATE ncpack_gpu ncpack_core)
  if(NEMOCHONK_CUDA)
    set_target_properties(${name} PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  endif()
  add_test(NAME ${name} COMMAND ${name} ${ARGN})
  if(Python3_Interpreter_FOUND AND EXISTS "${_tests_dir}/nemochonk_pyref.py")
    set_tests_properties(${name} PROPERTIES FIXTURES_REQUIRED nc_fixtures)
  endif()
endfunction()

# Always-available backend/shader & ABI container tests + modular hooks for Worker 1-4 tests
nemochonk_add_test(test_backend_shaders_and_targets)
nemochonk_add_test(test_abi_and_container_spec)
nemochonk_add_test(test_codecs_and_cpu_simd)
nemochonk_add_test(test_hw_policy_and_adaptive_tiers)
nemochonk_add_test(test_mixers_gdp_and_dsa_mqa)
nemochonk_add_test(test_bitplane_head_and_sampler)
nemochonk_add_test(test_dmtp5_cond_graph_and_ring)
nemochonk_add_test(test_engine_c1_c8_parity)
nemochonk_add_test(test_tier1_accelerators)
nemochonk_add_test(test_tier2_tekken_sam_grammar)
nemochonk_add_test(test_tier3_ep_multigpu)
nemochonk_add_test(test_tier3_pack_audit_and_guards)
