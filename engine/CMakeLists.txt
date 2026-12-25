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

# Every source file belongs to the engine; a new one needs no entry here.
file(GLOB_RECURSE SYDRIX_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/src/*.mm")
list(FILTER SYDRIX_SOURCES EXCLUDE REGEX "/coreai_stub[.]cpp$")  # only as ${sydrix_coreai}
add_library(sydrix STATIC ${sydrix_coreai} ${SYDRIX_SOURCES})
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
  file(GLOB_RECURSE SYDRIX_TEST_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp")
  add_executable(sydrix_engine_tests ${SYDRIX_TEST_SOURCES})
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
