# sydrix_kernel_profile: GPU time and effective bandwidth per kernel (ADR-008 step 0). It links the
# engine's internals on purpose: the per-op profiler is not part of the C ABI.
# `scripts/dev profile-ops` builds it with the release preset and runs it.
add_executable(sydrix_kernel_profile kernel_profile.cpp)
target_include_directories(sydrix_kernel_profile PRIVATE
  "${PROJECT_SOURCE_DIR}/engine/src" "${PROJECT_SOURCE_DIR}/engine/shaders")
target_include_directories(sydrix_kernel_profile SYSTEM PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/metal-cpp")
target_compile_definitions(sydrix_kernel_profile PRIVATE
  SYDRIX_METALLIB_PATH="${CMAKE_BINARY_DIR}/engine/sydrix.metallib")
target_compile_options(sydrix_kernel_profile PRIVATE -Wall -Wextra $<$<BOOL:${SYDRIX_WERROR}>:-Werror>)
target_link_libraries(sydrix_kernel_profile PRIVATE sydrix sydrix_nlohmann_json)
