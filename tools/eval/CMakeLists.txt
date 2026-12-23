# sydrix_eval_probe: time lines, per-kernel numbers and split quality of one model (ADR-011)
add_executable(sydrix_eval_probe eval_probe.cpp)
target_include_directories(sydrix_eval_probe PRIVATE
  "${PROJECT_SOURCE_DIR}/engine/src" "${PROJECT_SOURCE_DIR}/engine/shaders")
target_include_directories(sydrix_eval_probe SYSTEM PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/metal-cpp")
target_compile_definitions(sydrix_eval_probe PRIVATE 
  SYDRIX_METALLIB_PATH="${CMAKE_BINARY_DIR}/engine/sydrix.metallib")
target_compile_options(sydrix_eval_probe PRIVATE -Wall -Wextra $<$<BOOL:${SYDRIX_WERROR}>:-Werror>)
target_link_libraries(sydrix_eval_probe PRIVATE sydrix sydrix_nlohmann_json)
