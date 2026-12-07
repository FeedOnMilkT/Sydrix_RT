# ---------------------------------------------------------------------------
# Metal shaders -> sydrix.metallib (built at configure-detected toolchain only)
# ---------------------------------------------------------------------------
execute_process(
  COMMAND xcrun -sdk macosx -f metal
  OUTPUT_VARIABLE SYDRIX_METAL_COMPILER
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE metal_lookup
  ERROR_QUIET)
execute_process(
  COMMAND xcrun -sdk macosx metal --version
  RESULT_VARIABLE metal_probe OUTPUT_QUIET ERROR_QUIET)

set(SYDRIX_METALLIB "${CMAKE_CURRENT_BINARY_DIR}/sydrix.metallib")
file(GLOB_RECURSE SYDRIX_SHADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.metal")
file(GLOB_RECURSE SYDRIX_SHADER_HEADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.h")

if(metal_lookup EQUAL 0 AND metal_probe EQUAL 0)
  set(air_files "")
  foreach(src IN LISTS SYDRIX_SHADERS)
    file(RELATIVE_PATH rel "${CMAKE_CURRENT_SOURCE_DIR}/shaders" "${src}")
    string(REPLACE "/" "_" stem "${rel}")
    set(air "${CMAKE_CURRENT_BINARY_DIR}/air/${stem}.air")
    add_custom_command(
      OUTPUT "${air}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/air"
      COMMAND xcrun -sdk macosx metal -std=metal3.1 -O3 -Wall -Werror
              -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common" -c "${src}" -o "${air}"
      DEPENDS "${src}" ${SYDRIX_SHADER_HEADERS}
      COMMENT "metal ${rel}"
      VERBATIM)
    list(APPEND air_files "${air}")
  endforeach()
  add_custom_command(
    OUTPUT "${SYDRIX_METALLIB}"
    COMMAND xcrun -sdk macosx metallib ${air_files} -o "${SYDRIX_METALLIB}"
    DEPENDS ${air_files}
    COMMENT "metallib sydrix.metallib"
    VERBATIM)
  add_custom_target(sydrix_metallib ALL DEPENDS "${SYDRIX_METALLIB}")
else()
  message(WARNING "Metal Toolchain not available: GPU kernels will not be built. "
                  "Run `xcodebuild -downloadComponent MetalToolchain`.")
  add_custom_target(sydrix_metallib)
endif()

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
  target_link_libraries(sydrix_engine_tests PRIVATE sydrix)
  add_test(NAME sydrix_engine_tests COMMAND sydrix_engine_tests)
endif()
