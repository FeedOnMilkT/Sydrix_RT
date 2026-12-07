cmake_minimum_required(VERSION 3.28)
project(Sydrix_RT VERSION 0.1.0 LANGUAGES C CXX OBJCXX)

if(NOT APPLE)
  message(FATAL_ERROR "Sydrix_RT targets Apple Silicon macOS only")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "Minimum macOS (MLAllComputeDevices needs 14)")

option(SYDRIX_BUILD_TESTS "Build engine unit tests" ON)
option(SYDRIX_WERROR "Treat warnings as errors in engine sources" ON)

if(SYDRIX_BUILD_TESTS)
  enable_testing()
endif()

add_subdirectory(engine)
