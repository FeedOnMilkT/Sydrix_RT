add_executable(sydrix_stress_probe
  probe.cpp
  "${PROJECT_SOURCE_DIR}/engine/src/backends/metal/metal_impl.cpp")

target_include_directories(sydrix_stress_probe SYSTEM PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/metal-cpp")
target_compile_options(sydrix_stress_probe PRIVATE
  -Wall -Wextra -Wpedantic $<$<BOOL:${SYDRIX_WERROR}>:-Werror>)
target_link_libraries(sydrix_stress_probe PRIVATE
  "-framework Foundation" "-framework Metal" objc)
