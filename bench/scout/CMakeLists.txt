# Mate scout bench, outside the wheel build. Builds against any checkout:
#   cmake -S bench/scout -B <dir> -DPFC_ROOT=<checkout> [-DVARIANT=<label>]
#   cmake --build <dir> --config Release
# A checkout without fast_checks.hpp (the baseline) builds with the bench's
# own copy of it, used only by verify.
cmake_minimum_required(VERSION 3.18)
project(scout_bench LANGUAGES CXX)

set(PFC_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH "checkout whose src/ to build")
set(VARIANT "" CACHE STRING "label printed on every output line")
set(DEFS "" CACHE STRING "extra compile definitions for the gauntlet")

add_executable(scout_bench
    ${CMAKE_CURRENT_SOURCE_DIR}/scout_bench.cpp
    ${PFC_ROOT}/src/backend.cpp
    ${PFC_ROOT}/src/scout.cpp
    ${PFC_ROOT}/src/mate_tt.cpp
    ${PFC_ROOT}/src/flat_cache.cpp
    ${PFC_ROOT}/src/singleton_registry.cpp
)
target_include_directories(scout_bench PRIVATE ${PFC_ROOT}/vendor ${PFC_ROOT}/src)
if (NOT EXISTS ${PFC_ROOT}/src/fast_checks.hpp)
  target_include_directories(scout_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
endif()
target_compile_features(scout_bench PRIVATE cxx_std_17)
target_compile_definitions(scout_bench PRIVATE BENCH_VARIANT="${VARIANT}")
if (MSVC)
  target_compile_options(scout_bench PRIVATE /permissive- /Zc:__cplusplus /arch:AVX2)
endif()

add_executable(gauntlet
    ${CMAKE_CURRENT_SOURCE_DIR}/gauntlet.cpp
    ${PFC_ROOT}/src/backend.cpp
    ${PFC_ROOT}/src/scout.cpp
    ${PFC_ROOT}/src/mate_tt.cpp
    ${PFC_ROOT}/src/flat_cache.cpp
    ${PFC_ROOT}/src/singleton_registry.cpp
)
target_include_directories(gauntlet PRIVATE ${PFC_ROOT}/vendor ${PFC_ROOT}/src)
target_compile_features(gauntlet PRIVATE cxx_std_17)
target_compile_definitions(gauntlet PRIVATE BENCH_VARIANT="${VARIANT}" CHESS_USE_PEXT ${DEFS})
if (MSVC)
  target_compile_options(gauntlet PRIVATE /permissive- /Zc:__cplusplus /arch:AVX2)
endif()
