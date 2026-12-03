# Standalone C++ bench for MCTSTree, outside the wheel build. Builds against
# any checkout's sources, so the same bench runs on two revisions:
#   cmake -S bench -B <dir> -DPFC_ROOT=<checkout> [-DBENCH_NEW=ON [-DBENCH_STAGE2=ON]] [-DWALK_CHECK=ON] [-DBENCH_COUNT_ALLOC=OFF]
#   cmake --build <dir> --config Release
cmake_minimum_required(VERSION 3.18)
project(mcts_bench LANGUAGES CXX)

set(PFC_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH "checkout whose src/ to build")
set(ORT_ROOT "${PFC_ROOT}/third_party/onnxruntime" CACHE PATH "ONNX Runtime release directory")
option(BENCH_NEW "sources keep no board per node" OFF)
option(BENCH_STAGE2 "leaf tokens are written during the descent" OFF)
option(WALK_CHECK "check the walk board after every descent" OFF)
option(BENCH_COUNT_ALLOC "count heap use with a global operator new" ON)

if (EXISTS ${PFC_ROOT}/src/mate_tt.cpp)
  set(HAS_MATE_TT ON)
endif()
add_executable(mcts_bench
    ${CMAKE_CURRENT_SOURCE_DIR}/mcts_bench.cpp
    ${PFC_ROOT}/src/backend.cpp
    ${PFC_ROOT}/src/mcts.cpp
    ${PFC_ROOT}/src/cache.cpp
    ${PFC_ROOT}/src/singleton_registry.cpp
    ${PFC_ROOT}/src/controller.cpp
    ${PFC_ROOT}/src/scout.cpp
    $<$<BOOL:${HAS_MATE_TT}>:${PFC_ROOT}/src/mate_tt.cpp>
)
target_include_directories(mcts_bench PRIVATE
    ${PFC_ROOT}/vendor ${PFC_ROOT}/src "${ORT_ROOT}/include")
target_link_libraries(mcts_bench PRIVATE "${ORT_ROOT}/lib/onnxruntime.lib" psapi)
target_compile_features(mcts_bench PRIVATE cxx_std_17)
if (NOT BENCH_COUNT_ALLOC)
  target_compile_definitions(mcts_bench PRIVATE BENCH_NO_ALLOC_COUNT)
endif()
if (BENCH_NEW)
  target_compile_definitions(mcts_bench PRIVATE BENCH_NEW)
endif()
if (BENCH_STAGE2)
  target_compile_definitions(mcts_bench PRIVATE BENCH_STAGE2)
endif()
if (EXISTS ${PFC_ROOT}/src/mate_tt.cpp)
  target_compile_definitions(mcts_bench PRIVATE BENCH_MATE_TT)
endif()
if (WALK_CHECK)
  target_compile_definitions(mcts_bench PRIVATE MCTS_WALK_CHECK)
endif()
if (MSVC)
  target_compile_options(mcts_bench PRIVATE /permissive- /Zc:__cplusplus /arch:AVX2)
endif()
add_custom_command(TARGET mcts_bench POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${ORT_ROOT}/lib/onnxruntime.dll" $<TARGET_FILE_DIR:mcts_bench>)

# Leaf encoder bench: encoders alone and in tree search
add_executable(encoding_bench
    ${CMAKE_CURRENT_SOURCE_DIR}/encoding_bench.cpp
    ${PFC_ROOT}/src/backend.cpp
    ${PFC_ROOT}/src/mcts.cpp
    ${PFC_ROOT}/src/cache.cpp
    ${PFC_ROOT}/src/singleton_registry.cpp
    ${PFC_ROOT}/src/controller.cpp
    ${PFC_ROOT}/src/scout.cpp
    ${PFC_ROOT}/src/mate_tt.cpp
)
target_include_directories(encoding_bench PRIVATE
    ${PFC_ROOT}/vendor ${PFC_ROOT}/src "${ORT_ROOT}/include")
target_link_libraries(encoding_bench PRIVATE "${ORT_ROOT}/lib/onnxruntime.lib")
target_compile_features(encoding_bench PRIVATE cxx_std_17)
if (MSVC)
  target_compile_options(encoding_bench PRIVATE /permissive- /Zc:__cplusplus /arch:AVX2)
endif()
add_custom_command(TARGET encoding_bench POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${ORT_ROOT}/lib/onnxruntime.dll" $<TARGET_FILE_DIR:encoding_bench>)
