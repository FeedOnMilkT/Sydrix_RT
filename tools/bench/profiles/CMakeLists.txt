# sydrix_foreground: a fixed "someone is using the Mac" load, for judging the resource profiles
# (ADR-012). A program of its own: it shares nothing with the engine but the machine.
add_executable(sydrix_foreground foreground.cpp)
target_include_directories(sydrix_foreground SYSTEM PRIVATE
  "${PROJECT_SOURCE_DIR}/third_party/metal-cpp")
target_compile_options(sydrix_foreground PRIVATE -Wall -Wextra $<$<BOOL:${SYDRIX_WERROR}>:-Werror>)
# metal-cpp's implementation and the frameworks come with the engine library.
target_link_libraries(sydrix_foreground PRIVATE sydrix)
