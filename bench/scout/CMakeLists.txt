# Mate scout bench, outside the wheel build. Builds against any checkout:
#   cmake -S bench/scout -B <dir> -DPFC_ROOT=<checkout> [-DREF_LEAF=ON]
#         [-DREF_CHECK=ON] [-DCLOCK_EVERY=<n>]
#   cmake --build <dir> --config Release
# A checkout without fast_checks.hpp (the baseline) builds with the bench's
# own copy of it, used only by verify.
cmake_minimum_required(VERSION 3.18)
project(scout_bench LANGUAGES CXX)

set(PFC_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH "checkout whose src/ to build")
option(REF_LEAF "slow leaf mate test" OFF)
option(REF_CHECK "chess.hpp givesCheck in attack" OFF)
set(CLOCK_EVERY "" CACHE STRING "kClockEvery override (empty = source default)")
set(VARIANT "" CACHE STRING "label printed on every output line")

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
file(READ ${PFC_ROOT}/src/scout.hpp SCOUT_HPP)
string(FIND "${SCOUT_HPP}" "finish_depth" HAS_FINISH)
if (HAS_FINISH GREATER -1)
  target_compile_definitions(scout_bench PRIVATE BENCH_HAS_FINISH)
endif()
if (REF_LEAF)
  target_compile_definitions(scout_bench PRIVATE SCOUT_REF_LEAF)
endif()
if (REF_CHECK)
  target_compile_definitions(scout_bench PRIVATE SCOUT_REF_CHECK)
endif()
if (NOT CLOCK_EVERY STREQUAL "")
  target_compile_definitions(scout_bench PRIVATE SCOUT_CLOCK_EVERY=${CLOCK_EVERY})
endif()
if (MSVC)
  target_compile_options(scout_bench PRIVATE /permissive- /Zc:__cplusplus /arch:AVX2)
endif()
