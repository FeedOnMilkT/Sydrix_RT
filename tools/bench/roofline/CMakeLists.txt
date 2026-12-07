# sydrix_roofline: CPU/GPU roofline microbenchmark (development-plan.md §5.2). Build it with the
# release preset for meaningful CPU numbers: `scripts/dev roofline` does that.
set(SYDRIX_ROOFLINE_METALLIB "${CMAKE_CURRENT_BINARY_DIR}/roofline.metallib")
sydrix_add_metallib(sydrix_roofline_metallib
  OUTPUT "${SYDRIX_ROOFLINE_METALLIB}"
  SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/roofline.metal")

add_executable(sydrix_roofline
  roofline_main.cpp
  gpu_bench.cpp
  cpu_bench.cpp)
add_dependencies(sydrix_roofline sydrix_roofline_metallib)
target_include_directories(sydrix_roofline SYSTEM PRIVATE "${PROJECT_SOURCE_DIR}/third_party/metal-cpp")
target_compile_definitions(sydrix_roofline PRIVATE
  SYDRIX_ROOFLINE_METALLIB="${SYDRIX_ROOFLINE_METALLIB}")
target_compile_options(sydrix_roofline PRIVATE -Wall -Wextra $<$<BOOL:${SYDRIX_WERROR}>:-Werror>)
# libsydrix provides the metal-cpp implementation symbols and the system frameworks.
target_link_libraries(sydrix_roofline PRIVATE sydrix "-framework Accelerate")
