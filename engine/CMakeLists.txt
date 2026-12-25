# ---------------------------------------------------------------------------
# Metal shaders -> sydrix.metallib (sydrix_add_metallib is defined in the root CMakeLists.txt)
# ---------------------------------------------------------------------------
set(SYDRIX_METALLIB "${CMAKE_CURRENT_BINARY_DIR}/sydrix.metallib")
file(GLOB_RECURSE SYDRIX_SHADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.metal")
file(GLOB_RECURSE SYDRIX_SHADER_HEADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.h")
sydrix_add_metallib(sydrix_metallib
  OUTPUT "${SYDRIX_METALLIB}"
  SOURCES ${SYDRIX_SHADERS}
  INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common"
  DEPENDS ${SYDRIX_SHADER_HEADERS})

# ---------------------------------------------------------------------------
# Vendored header-only deps (third_party/README.md)
# ---------------------------------------------------------------------------
add_library(sydrix_nlohmann_json INTERFACE)
target_include_directories(sydrix_nlohmann_json SYSTEM INTERFACE
  "${PROJECT_SOURCE_DIR}/third_party/nlohmann-json/include")
# Engine code never relies on implicit conversions (json -> T); keep them off.
target_compile_definitions(sydrix_nlohmann_json INTERFACE JSON_USE_IMPLICIT_CONVERSIONS=0)

# ---------------------------------------------------------------------------
# libsydrix (static) — the engine
# ---------------------------------------------------------------------------
# Core AI has a Swift interface only: its bridge becomes one object of the library, which names the
# frameworks it needs itself. An SDK without Core AI (before macOS 27) gets a stand-in.
execute_process(COMMAND xcrun --sdk macosx --show-sdk-path
  OUTPUT_VARIABLE sydrix_sdk OUTPUT_STRIP_TRAILING_WHITESPACE)
if(EXISTS "${sydrix_sdk}/System/Library/Frameworks/CoreAI.framework")
  set(sydrix_coreai "${CMAKE_CURRENT_BINARY_DIR}/coreai_bridge.o")
  set(sydrix_coreai_src "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/ane/coreai_bridge.swift")
  add_custom_command(OUTPUT "${sydrix_coreai}"
    COMMAND xcrun --sdk macosx swiftc -c -parse-as-library -swift-version 5 -O
            -target "arm64-apple-macos${CMAKE_OSX_DEPLOYMENT_TARGET}" -module-name sydrix_coreai
            "${sydrix_coreai_src}" -o "${sydrix_coreai}"
    DEPENDS "${sydrix_coreai_src}" VERBATIM)
  set_source_files_properties("${sydrix_coreai}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
else()
  set(sydrix_coreai src/backends/ane/coreai_stub.cpp)
endif()

add_library(sydrix STATIC
  ${sydrix_coreai}
  src/backends/ane/ane_probe.mm
  src/backends/ane/coreai_graph_set.cpp
  src/backends/ane/coreml_graph_set.mm
  src/backends/ane/frameworks.cpp
  src/backends/cpu/cpu_info.cpp
  src/backends/metal/command_stream.cpp
  src/backends/metal/kernels.cpp
  src/backends/metal/chip_id.cpp
  src/backends/metal/chip_profile.cpp
  src/backends/metal/metal_device.cpp
  src/backends/metal/metal_impl.cpp
  src/backends/metal/op_profiler.cpp
  src/backends/metal/ops.cpp
  src/backends/metal/ops_latent.cpp
  src/backends/metal/ops_recurrent.cpp
  src/backends/metal/residency.cpp
  src/backends/metal/weight_views.cpp
  src/blocks/attention/gated_mla.cpp
  src/blocks/attention/gqa.cpp
  src/blocks/ffn/dense.cpp
  src/blocks/ffn/dense_swiglu.cpp
  src/blocks/ffn/moe.cpp
  src/blocks/linear_attn/delta_net.cpp
  src/blocks/linear_attn/mamba2.cpp
  src/blocks/registry.cpp
  src/capi/sydrix_capi.cpp
  src/core/arch_descriptor.cpp
  src/core/log.cpp
  src/core/xxh64.cpp
  src/format/ane_manifest.cpp
  src/format/ane_products.cpp
  src/format/mapped_file.cpp
  src/format/read_ahead.cpp
  src/format/sdx_file.cpp
  src/resource/coordinator.cpp
  src/resource/memory.cpp
  src/resource/resource_policy.cpp
  src/resource/squeeze.cpp
  src/resource/watchdog.cpp
  src/runtime/carry_book.cpp
  src/runtime/execution_plan.cpp
  src/runtime/ane_offload.cpp
  src/runtime/ane_products.cpp
  src/runtime/ane_share.cpp
  src/runtime/gpu_forward.cpp
  src/runtime/gpu_pacer.cpp
  src/runtime/memory_estimate.cpp
  src/runtime/model.cpp
  src/runtime/model_source.cpp
  src/runtime/pass_planner.cpp
  src/runtime/runtime.cpp
  src/runtime/session.cpp
  src/runtime/session_generate.cpp
  src/runtime/session_state.cpp
  src/runtime/state_layout.cpp
  src/runtime/state_pool.cpp
  src/runtime/weight_store.cpp
  src/sampling/sampler.cpp)
add_dependencies(sydrix sydrix_metallib)

target_include_directories(sydrix
  PUBLIC  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
target_include_directories(sydrix SYSTEM PRIVATE "${PROJECT_SOURCE_DIR}/third_party/metal-cpp")
target_compile_definitions(sydrix PRIVATE
  SYDRIX_DEFAULT_METALLIB="${SYDRIX_METALLIB}"
  SYDRIX_VERSION_STRING="${PROJECT_VERSION}")
target_compile_options(sydrix PRIVATE -Wall -Wextra -Wpedantic $<$<BOOL:${SYDRIX_WERROR}>:-Werror>)
set_source_files_properties(src/backends/ane/ane_probe.mm src/backends/ane/coreml_graph_set.mm
  PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_link_libraries(sydrix PUBLIC
  "-framework Foundation" "-framework Metal" "-framework CoreML" "-framework IOKit"
  "-framework CoreFoundation" "-framework CoreVideo" "-framework IOSurface" objc)
target_link_libraries(sydrix PRIVATE sydrix_nlohmann_json)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(SYDRIX_BUILD_TESTS)
  add_executable(sydrix_engine_tests
    tests/test_main.cpp
    tests/test_carry.cpp
    tests/test_capi.cpp
    tests/test_compare.cpp
    tests/test_coordinator.cpp
    tests/test_ane_offload.cpp
    tests/test_ane_products.cpp
    tests/test_forward.cpp
    tests/test_gemm.cpp
    tests/test_unpack.cpp
    tests/test_generate.cpp
    tests/test_golden.cpp
    tests/test_gpu_pacer.cpp
    tests/test_memory.cpp
    tests/test_pass_planner.cpp
    tests/test_model_load.cpp
    tests/test_portability.cpp
    tests/test_residency.cpp
    tests/test_ref_ops.cpp
    tests/test_sampler.cpp
    tests/test_sampler_gpu.cpp
    tests/test_scratch.cpp
    tests/test_sdx_file.cpp
    tests/test_session_state.cpp
    tests/test_squeeze.cpp
    tests/test_state_layout.cpp
    tests/test_watchdog.cpp
    tests/test_weight_store.cpp
    tests/test_weight_views.cpp
    tests/reference/dtype_codec.cpp
    tests/reference/ref_forward.cpp
    tests/reference/ref_ops.cpp
    tests/support/compare.cpp
    tests/support/engine_fixture.cpp
    tests/support/npz.cpp
    tests/support/tiny_model.cpp)
  # The CPU side of the comparisons does the bulk of the work (300 M random logits in the sampler
  # test alone), so it is optimised in Debug builds too. The engine under test is not.
  set_source_files_properties(
    tests/test_sampler_gpu.cpp
    tests/test_gemm.cpp
    tests/test_unpack.cpp
    tests/reference/dtype_codec.cpp
    tests/reference/ref_forward.cpp
    tests/reference/ref_ops.cpp
    tests/support/compare.cpp
    tests/support/npz.cpp
    tests/test_golden.cpp
    PROPERTIES COMPILE_OPTIONS "-O2")
  target_include_directories(sydrix_engine_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
  target_include_directories(sydrix_engine_tests SYSTEM PRIVATE
    "${PROJECT_SOURCE_DIR}/third_party/metal-cpp")
  target_compile_definitions(sydrix_engine_tests PRIVATE
    SYDRIX_TEST_TMP_DIR="${CMAKE_CURRENT_BINARY_DIR}/test-tmp"
    SYDRIX_TEST_METALLIB="${SYDRIX_METALLIB}"
    SYDRIX_REPO_DIR="${PROJECT_SOURCE_DIR}"
    ACCELERATE_NEW_LAPACK)
  target_compile_options(sydrix_engine_tests PRIVATE -Wall -Wextra $<$<BOOL:${SYDRIX_WERROR}>:-Werror>)
  target_link_libraries(sydrix_engine_tests PRIVATE sydrix sydrix_nlohmann_json
    "-framework Accelerate")
  add_test(NAME sydrix_engine_tests COMMAND sydrix_engine_tests)
endif()
