cmake_minimum_required(VERSION 3.28)
# Before project(), which would leave an empty value in the cache. Same as in .cargo/config.toml.
if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
  set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING
    "Minimum macOS (MLAllComputeDevices needs 14)" FORCE)
endif()
project(Sydrix_RT VERSION 0.1.0 LANGUAGES C CXX OBJCXX)

if(NOT APPLE)
  message(FATAL_ERROR "Sydrix_RT targets Apple Silicon macOS only")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(SYDRIX_BUILD_TESTS "Build engine unit tests" ON)
option(SYDRIX_WERROR "Treat warnings as errors in engine sources" ON)
option(SYDRIX_BUILD_BENCH "Build the C++ tools under tools/bench and tools/eval" ON)

if(SYDRIX_BUILD_TESTS)
  enable_testing()
endif()

# ---------------------------------------------------------------------------
# Metal toolchain + sydrix_add_metallib(): shared by the engine and the benchmarks
# ---------------------------------------------------------------------------
execute_process(
  COMMAND xcrun -sdk macosx metal --version
  RESULT_VARIABLE sydrix_metal_probe OUTPUT_QUIET ERROR_QUIET)
if(sydrix_metal_probe EQUAL 0)
  set(SYDRIX_HAVE_METAL ON)
else()
  set(SYDRIX_HAVE_METAL OFF)
  message(WARNING "Metal Toolchain not available: GPU kernels will not be built. "
                  "Run `xcodebuild -downloadComponent MetalToolchain`.")
endif()

# sydrix_add_metallib(<target> OUTPUT <path.metallib> SOURCES <a.metal>...
#                     [INCLUDE_DIRS <dir>...] [DEPENDS <header>...])
# Compiles each .metal to .air (metal3.1, -O3, warnings are errors) for the deployment target and
# links one metallib.
# Without the toolchain the target exists but builds nothing.
function(sydrix_add_metallib target)
  cmake_parse_arguments(ARG "" "OUTPUT" "SOURCES;INCLUDE_DIRS;DEPENDS" ${ARGN})
  if(NOT SYDRIX_HAVE_METAL)
    add_custom_target(${target})
    return()
  endif()
  set(air_dir "${CMAKE_CURRENT_BINARY_DIR}/air/${target}")
  set(include_flags "")
  foreach(dir IN LISTS ARG_INCLUDE_DIRS)
    list(APPEND include_flags -I "${dir}")
  endforeach()
  set(air_files "")
  foreach(src IN LISTS ARG_SOURCES)
    file(RELATIVE_PATH rel "${CMAKE_CURRENT_SOURCE_DIR}" "${src}")
    string(REPLACE "/" "_" stem "${rel}")
    set(air "${air_dir}/${stem}.air")
    add_custom_command(
      OUTPUT "${air}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${air_dir}"
      COMMAND xcrun -sdk macosx metal -std=metal3.1 -O3 -Wall -Werror
              -mmacosx-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET} ${include_flags}
              -c "${src}" -o "${air}"
      DEPENDS "${src}" ${ARG_DEPENDS}
      COMMENT "metal ${rel}"
      VERBATIM)
    list(APPEND air_files "${air}")
  endforeach()
  get_filename_component(lib_name "${ARG_OUTPUT}" NAME)
  add_custom_command(
    OUTPUT "${ARG_OUTPUT}"
    COMMAND xcrun -sdk macosx metallib ${air_files} -o "${ARG_OUTPUT}"
    DEPENDS ${air_files}
    COMMENT "metallib ${lib_name}"
    VERBATIM)
  add_custom_target(${target} ALL DEPENDS "${ARG_OUTPUT}")
endfunction()

add_subdirectory(engine)

if(SYDRIX_BUILD_BENCH)
  add_subdirectory(tools/bench/kernels)
  add_subdirectory(tools/bench/roofline)
  add_subdirectory(tools/bench/stress)
  add_subdirectory(tools/bench/profiles)
  add_subdirectory(tools/eval)
endif()
