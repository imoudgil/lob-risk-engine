cmake_minimum_required(VERSION 3.25)
project(lob_risk_engine VERSION 0.1.0 LANGUAGES CXX)

# ------------------------------------------------------------------------- language & build
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g")

option(LOB_BUILD_TESTS "Build the GoogleTest suites" ON)
option(LOB_BUILD_BENCH "Build the throughput/latency benchmark" ON)
option(LOB_BUILD_PYTHON "Build the pybind11 module lob_engine" OFF)
option(LOB_NATIVE "Tune code generation for the build machine" OFF)
set(LOB_SANITIZE "" CACHE STRING "Sanitizer list, e.g. 'address,undefined' or 'thread'")

if(SKBUILD)  # pip install . (scikit-build-core): only the Python extension
  set(LOB_BUILD_TESTS OFF)
  set(LOB_BUILD_BENCH OFF)
  set(LOB_BUILD_PYTHON ON)
endif()

if(LOB_SANITIZE)
  message(STATUS "lob: sanitizers enabled: ${LOB_SANITIZE}")
  # Applied globally so GoogleTest and every TU share the same instrumentation.
  add_compile_options(-fsanitize=${LOB_SANITIZE} -fno-omit-frame-pointer -g)
  if(NOT LOB_SANITIZE STREQUAL "thread")
    add_compile_options(-fno-sanitize-recover=all)
  endif()
  add_link_options(-fsanitize=${LOB_SANITIZE})
endif()

# Strict warnings for first-party code only (third-party code is consumed as SYSTEM).
set(LOB_WARNINGS
    -Wall -Wextra -Werror -Wpedantic
    -Wshadow -Wconversion -Wsign-conversion -Wold-style-cast -Wnon-virtual-dtor
    -Woverloaded-virtual -Wcast-align -Wformat=2 -Wimplicit-fallthrough
    -Wmisleading-indentation -Wundef)

find_package(Threads REQUIRED)

# ------------------------------------------------------------------------- core library
add_library(lob_core STATIC cpp/src/order_book.cpp cpp/src/engine_pipeline.cpp)
add_library(lob::core ALIAS lob_core)
target_include_directories(lob_core PUBLIC ${PROJECT_SOURCE_DIR}/cpp/include)
target_compile_features(lob_core PUBLIC cxx_std_20)
target_compile_options(lob_core PRIVATE ${LOB_WARNINGS})
target_link_libraries(lob_core PUBLIC Threads::Threads)
set_target_properties(lob_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(LOB_NATIVE)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-march=native" LOB_HAS_MARCH_NATIVE)
  check_cxx_compiler_flag("-mcpu=native" LOB_HAS_MCPU_NATIVE)
  if(LOB_HAS_MARCH_NATIVE)
    target_compile_options(lob_core PUBLIC -march=native)
  elseif(LOB_HAS_MCPU_NATIVE)
    target_compile_options(lob_core PUBLIC -mcpu=native)
  endif()
endif()

# ------------------------------------------------------------------------- tests
if(LOB_BUILD_TESTS)
  enable_testing()
  include(FetchContent)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz
    URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SYSTEM)
  FetchContent_MakeAvailable(googletest)
  include(GoogleTest)

  function(lob_add_test name)
    add_executable(${name} cpp/tests/${name}.cpp)
    target_link_libraries(${name} PRIVATE lob_core GTest::gtest_main)
    target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR}/cpp/testing)
    target_compile_options(${name} PRIVATE ${LOB_WARNINGS})
    gtest_discover_tests(${name} DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT 60
                         PROPERTIES TIMEOUT 1800 LABELS ${name})
  endfunction()

  lob_add_test(test_alloc_guard)
  lob_add_test(test_book_invariants)
  lob_add_test(test_differential_fuzz)
  lob_add_test(test_spsc_stress)
  lob_add_test(test_adversarial)
endif()

# ------------------------------------------------------------------------- benchmark
if(LOB_BUILD_BENCH)
  add_executable(bench_throughput cpp/bench/bench_throughput.cpp)
  target_link_libraries(bench_throughput PRIVATE lob_core)
  target_include_directories(bench_throughput PRIVATE ${PROJECT_SOURCE_DIR}/cpp/testing)
  target_compile_options(bench_throughput PRIVATE ${LOB_WARNINGS})
endif()

# ------------------------------------------------------------------------- python module
if(LOB_BUILD_PYTHON)
  find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(lob_engine cpp/src/bindings.cpp)
  target_link_libraries(lob_engine PRIVATE lob_core)
  target_compile_options(lob_engine PRIVATE ${LOB_WARNINGS})
  if(SKBUILD)
    install(TARGETS lob_engine LIBRARY DESTINATION .)
  else()
    set_target_properties(lob_engine PROPERTIES LIBRARY_OUTPUT_DIRECTORY
                                                ${CMAKE_BINARY_DIR}/python)
  endif()
endif()
