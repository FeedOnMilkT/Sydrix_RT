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
add_library(sydrix STATIC
  src/backends/ane/ane_probe.mm
  src/backends/cpu/cpu_info.cpp
  src/backends/metal/metal_device.cpp
  src/backends/metal/metal_impl.cpp
  src/capi/sydrix_capi.cpp
  src/format/sdx_file.cpp
  src/runtime/runtime.cpp)
add_dependencies(sydrix sydrix_metallib)

target_include_directories(sydrix
  PUBLIC  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
target_include_directories(sydrix SYSTEM PRIVATE "${PROJECT_SOURCE_DIR}/third_party/metal-cpp")
target_compile_definitions(sydrix PRIVATE
  SYDRIX_DEFAULT_METALLIB="${SYDRIX_METALLIB}"
  SYDRIX_VERSION_STRING="${PROJECT_VERSION}")
target_compile_options(sydrix PRIVATE -Wall -Wextra -Wpedantic $<$<BOOL:${SYDRIX_WERROR}>:-Werror>)
set_source_files_properties(src/backends/ane/ane_probe.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_link_libraries(sydrix PUBLIC
  "-framework Foundation" "-framework Metal" "-framework CoreML" objc)
target_link_libraries(sydrix PRIVATE sydrix_nlohmann_json)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(SYDRIX_BUILD_TESTS)
  add_executable(sydrix_engine_tests
    tests/test_main.cpp
    tests/test_sdx_file.cpp
    tests/test_capi.cpp)
  target_include_directories(sydrix_engine_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_compile_definitions(sydrix_engine_tests PRIVATE
    SYDRIX_TEST_TMP_DIR="${CMAKE_CURRENT_BINARY_DIR}/test-tmp")
  target_compile_options(sydrix_engine_tests PRIVATE -Wall -Wextra $<$<BOOL:${SYDRIX_WERROR}>:-Werror>)
  target_link_libraries(sydrix_engine_tests PRIVATE sydrix sydrix_nlohmann_json)
  add_test(NAME sydrix_engine_tests COMMAND sydrix_engine_tests)
endif()
