# sydrix_eval_probe: what the evaluation observes of one model (ADR-011); sydrix_hw_check: whether
# the hardware counters of sydrix_hw_counters count right (ADR-013). The counter library is for
# these tools only: nothing in engine/ may use it.
add_library(sydrix_hw_counters STATIC hw_counters.cpp)
target_include_directories(sydrix_hw_counters PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(sydrix_hw_counters PRIVATE -Wall -Wextra $<$<BOOL:${SYDRIX_WERROR}>:-Werror>)
target_link_libraries(sydrix_hw_counters PUBLIC "-framework CoreFoundation" "-framework IOKit")

add_executable(sydrix_hw_check hw_check.cpp)
target_include_directories(sydrix_hw_check SYSTEM PRIVATE "${PROJECT_SOURCE_DIR}/third_party/metal-cpp")
target_compile_options(sydrix_hw_check PRIVATE -Wall -Wextra $<$<BOOL:${SYDRIX_WERROR}>:-Werror>)
target_link_libraries(sydrix_hw_check PRIVATE sydrix_hw_counters sydrix)

add_executable(sydrix_eval_probe eval_probe.cpp)
target_include_directories(sydrix_eval_probe PRIVATE
  "${PROJECT_SOURCE_DIR}/engine/src" "${PROJECT_SOURCE_DIR}/engine/shaders")
target_include_directories(sydrix_eval_probe SYSTEM PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/metal-cpp")
target_compile_definitions(sydrix_eval_probe PRIVATE
  SYDRIX_METALLIB_PATH="${CMAKE_BINARY_DIR}/engine/sydrix.metallib")
target_compile_options(sydrix_eval_probe PRIVATE -Wall -Wextra $<$<BOOL:${SYDRIX_WERROR}>:-Werror>)
target_link_libraries(sydrix_eval_probe PRIVATE sydrix sydrix_hw_counters sydrix_nlohmann_json)
