# sydrix_stress_probe: responsiveness and memory timeline next to a running model. It links the
# engine's internals on purpose: scenarios must read the system's memory as the watchdog does.
add_executable(sydrix_stress_probe probe.cpp)
target_include_directories(sydrix_stress_probe PRIVATE "${PROJECT_SOURCE_DIR}/engine/src")
target_include_directories(sydrix_stress_probe SYSTEM PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/metal-cpp")
target_compile_options(sydrix_stress_probe PRIVATE
  -Wall -Wextra -Wpedantic $<$<BOOL:${SYDRIX_WERROR}>:-Werror>)
target_link_libraries(sydrix_stress_probe PRIVATE sydrix)
