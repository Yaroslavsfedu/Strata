# engine/src/dsv41/CMakeLists.txt - Cleanroom DeepSeek-V4.1-Flash-1214 engine (strata-dsv41)
# Standalone or parent-compatible (via -DSTRATA_BUILD_DSV41=ON in engine/CMakeLists.txt).
# 100% cleanroom: ZERO ggml, ZERO llama.cpp, ZERO MMQ, ZERO MITNC-1.0.

cmake_minimum_required(VERSION 3.24)

get_filename_component(_dsv41_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(_dsv41_tests_dir "${_dsv41_engine_root}/tests/dsv41")

set(_dsv41_standalone OFF)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_dsv41_standalone ON)
  set(_dsv41_version "0.1.90")
  if(EXISTS "${_dsv41_engine_root}/CMakeLists.txt")
    file(STRINGS "${_dsv41_engine_root}/CMakeLists.txt" _dsv41_ver_lines
      REGEX "^project\\(strata VERSION [0-9]+\\.[0-9]+\\.[0-9]+")
    if(_dsv41_ver_lines)
      list(GET _dsv41_ver_lines 0 _dsv41_ver_line)
      if(_dsv41_ver_line MATCHES "VERSION ([0-9]+\\.[0-9]+\\.[0-9]+)")
        set(_dsv41_version "${CMAKE_MATCH_1}")
      endif()
    endif()
  endif()
  project(strata-dsv41 VERSION ${_dsv41_version} LANGUAGES CXX)
  add_compile_definitions(STRATA_VERSION="${PROJECT_VERSION}")
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
  option(STRATA_ENABLE_CUDA "Build CUDA strata-dsv41 binary and GPU tests" ON)
  option(STRATA_BUILD_TESTS "Build strata-dsv41 unit tests" ON)
  if(NOT CMAKE_SYSTEM_PROCESSOR OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64|i[3-6]86|x86|X86)$")
    set(STRATA_CPU_X86 ON)
  else()
    set(STRATA_CPU_X86 OFF)
  endif()
  find_package(Threads REQUIRED)
  if(STRATA_ENABLE_CUDA)
    set(_dsv41_cuda_arch_defaulted OFF)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
      set(_dsv41_cuda_arch_defaulted ON)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(_dsv41_cuda_arch_defaulted)
      if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
        set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90;120a;121a" CACHE STRING "CUDA architectures" FORCE)
      elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
        set(CMAKE_CUDA_ARCHITECTURES "61;70;75;80;86;89;90;120a" CACHE STRING "CUDA architectures" FORCE)
      else()
        set(CMAKE_CUDA_ARCHITECTURES "61;70;75;80;86;89;90" CACHE STRING "CUDA architectures" FORCE)
      endif()
    endif()
    find_package(CUDAToolkit REQUIRED)
  endif()
endif()

# Ensure cleanroom strata_quant library exists (zero ggml dependency).
if(NOT TARGET strata_quant)
  set(_sq "${_dsv41_engine_root}")
  set(_dsv41_sq_srcs
    "${_sq}/src/quant/types.cpp"
    "${_sq}/src/quant/isa.cpp"
    "${_sq}/src/quant/dispatch.cpp"
    "${_sq}/src/quant/selfcheck.cpp"
    "${_sq}/src/quant/act_ref.cpp"
    "${_sq}/src/quant/dot_generic.cpp"
    "${_sq}/src/quant/dequant.cpp"
  )
  add_library(strata_quant STATIC ${_dsv41_sq_srcs})
  target_include_directories(strata_quant PUBLIC "${_sq}/include" PRIVATE "${_sq}/src/quant")
  set_source_files_properties("${_sq}/src/quant/dot_generic.cpp" "${_sq}/src/quant/act_ref.cpp"
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  target_sources(strata_quant PRIVATE
    "${_sq}/src/quant/x86/dot_avx2.cpp" "${_sq}/src/quant/x86/act_avx2.cpp"
    "${_sq}/src/quant/x86/dot_avx.cpp" "${_sq}/src/quant/x86/act_avx.cpp"
    "${_sq}/src/quant/x86/dot_avx512.cpp" "${_sq}/src/quant/x86/act_avx512.cpp"
    "${_sq}/src/quant/sk_dispatch.cpp" "${_sq}/src/quant/sk_codecs_base.cpp"
    "${_sq}/src/quant/x86/sk_codecs_avx2.cpp" "${_sq}/src/quant/x86/sk_codecs_avx512.cpp"
  )
  target_compile_definitions(strata_quant PRIVATE STRATA_QUANT_X86_TIERS=1 STRATA_SK_X86_TIERS=1)
  set_source_files_properties("${_sq}/src/quant/sk_codecs_base.cpp"
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
  set_source_files_properties("${_sq}/src/quant/x86/sk_codecs_avx2.cpp"
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
  set_source_files_properties("${_sq}/src/quant/x86/sk_codecs_avx512.cpp"
    PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=off")
  set_source_files_properties("${_sq}/src/quant/x86/dot_avx2.cpp" "${_sq}/src/quant/x86/act_avx2.cpp"
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=fast")
  set_source_files_properties("${_sq}/src/quant/x86/dot_avx.cpp" "${_sq}/src/quant/x86/act_avx.cpp"
    PROPERTIES COMPILE_OPTIONS "-mavx;-mno-avx2;-mno-fma;-mno-f16c;-ffp-contract=fast")
endif()

# Per-ISA compile options for cleanroom Q1_0 CPU kernels (runtime CPUID dispatch in ds4_q10_cpu.cpp).
set(_dsv41_q10_cpu_srcs
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx2.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx512.cpp"
)
set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu.cpp"
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx2.cpp"
  PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx512.cpp"
  PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx2;-mfma;-mf16c;-ffp-contract=off")

# Host-only core library (Q1_0 + cleanroom quant CPU lane + Direct-GGUF / 3-format Engram loader).
add_library(strata_dsv41_host STATIC
  ${_dsv41_q10_cpu_srcs}
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gg_cpu.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_iq_cpu.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_direct_gguf.cpp"
)
target_include_directories(strata_dsv41_host PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_dsv41_engine_root}/include"
)
target_link_libraries(strata_dsv41_host PUBLIC strata_quant Threads::Threads)

# Host unit tests (build and run with zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_q10_test.cpp")
  if(_dsv41_standalone)
    enable_testing()
  endif()
  add_executable(ds4_q10_test "${_dsv41_tests_dir}/ds4_q10_test.cpp")
  target_link_libraries(ds4_q10_test PRIVATE strata_dsv41_host)
  set_target_properties(ds4_q10_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_q10_test COMMAND ds4_q10_test)
endif()

# GPU targets (CUDA): strata_dsv41_kernels, strata-dsv41, ds4_q10_cuda_test.
if(STRATA_ENABLE_CUDA)
  find_package(Threads REQUIRED)
  if(NOT TARGET CUDA::cudart)
    find_package(CUDAToolkit REQUIRED)
  endif()
  set(_dsv41_gpu_runtime CUDA::cudart)
  set(_dsv41_gpu_blas CUDA::cublas)

  set(_dsv41_kernels_srcs
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/exl3.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/sampler.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/moe_win.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/exl3_cpu.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/exl3_legacy.cu"
  )
  add_library(strata_dsv41_kernels STATIC ${_dsv41_kernels_srcs})
  target_include_directories(strata_dsv41_kernels PUBLIC
    "${_dsv41_engine_root}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_link_libraries(strata_dsv41_kernels PUBLIC ${_dsv41_gpu_runtime})
  target_compile_options(strata_dsv41_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  )

  # Build ID for --version
  if(NOT STRATA_BUILD_ID AND EXISTS "${_dsv41_engine_root}/BUILD_ID")
    file(STRINGS "${_dsv41_engine_root}/BUILD_ID" STRATA_BUILD_ID LIMIT_COUNT 1)
  endif()
  if(NOT STRATA_BUILD_ID)
    execute_process(COMMAND git -C "${_dsv41_engine_root}" rev-parse --short=9 HEAD
      OUTPUT_VARIABLE STRATA_BUILD_ID OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  endif()
  if(NOT STRATA_BUILD_ID)
    set(STRATA_BUILD_ID "dsv41")
  endif()

  add_executable(strata-dsv41
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_main.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_model.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_kernels.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_vision.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gguf.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gguf_cpu.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_iq.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_packinfo.cpp"
  )
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_main.cpp"
    PROPERTIES COMPILE_DEFINITIONS "DS4_BUILD_ID=\"${STRATA_BUILD_ID}\"")
  target_include_directories(strata-dsv41 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
    "${_dsv41_engine_root}/src/prefill"
  )
  target_compile_options(strata-dsv41 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  )
  target_link_libraries(strata-dsv41 PRIVATE
    strata_dsv41_host
    strata_dsv41_kernels
    ${_dsv41_gpu_runtime}
    ${_dsv41_gpu_blas}
    Threads::Threads
  )
  if(CMAKE_DL_LIBS)
    target_link_libraries(strata-dsv41 PRIVATE ${CMAKE_DL_LIBS})
  endif()
  if(COMMAND strata_utf8_manifest)
    strata_utf8_manifest(strata-dsv41)
  endif()
  set_target_properties(strata-dsv41 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_q10_cuda_test.cu")
    add_executable(ds4_q10_cuda_test
      "${_dsv41_tests_dir}/ds4_q10_cuda_test.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_iq.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gguf.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_kernels.cu"
    )
    target_include_directories(ds4_q10_cuda_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}"
      "${_dsv41_engine_root}/include"
    )
    target_compile_options(ds4_q10_cuda_test PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    )
    target_link_libraries(ds4_q10_cuda_test PRIVATE
      strata_dsv41_host
      strata_dsv41_kernels
      ${_dsv41_gpu_runtime}
      Threads::Threads
    )
    set_target_properties(ds4_q10_cuda_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    add_test(NAME ds4_q10_cuda_test COMMAND ds4_q10_cuda_test)
    set_tests_properties(ds4_q10_cuda_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()

# Host multi-vendor architecture & policy unit test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_mv_arch_test.cpp")
  add_executable(ds4_mv_arch_test "${_dsv41_tests_dir}/ds4_mv_arch_test.cpp")
  target_include_directories(ds4_mv_arch_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  set_target_properties(ds4_mv_arch_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_mv_arch_test COMMAND ds4_mv_arch_test)
endif()
