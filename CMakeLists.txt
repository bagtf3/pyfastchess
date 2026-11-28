cmake_minimum_required(VERSION 3.18)
project(pyfastchess LANGUAGES CXX)

# Tell pybind11 to use modern FindPython
set(PYBIND11_FINDPYTHON ON)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 REQUIRED CONFIG)

# Build the python extension module (explicit, no variables hiding sources)
pybind11_add_module(pyfastchess._core
    src/backend.cpp
    src/binding.cpp
    src/mcts.cpp
    src/cache.cpp
    src/singleton_registry.cpp
    src/controller.cpp
    src/scout.cpp
)

# ONNX Runtime (CPU) for the search controller: the official
# onnxruntime-win-x64 release unpacked into third_party/onnxruntime
set(ORT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH
    "ONNX Runtime release directory (include/, lib/)")
if (NOT EXISTS "${ORT_ROOT}/include/onnxruntime_cxx_api.h")
  message(FATAL_ERROR "ONNX Runtime not found at ${ORT_ROOT}; see README")
endif()
target_include_directories(pyfastchess._core PRIVATE "${ORT_ROOT}/include")
target_link_libraries(pyfastchess._core PRIVATE "${ORT_ROOT}/lib/onnxruntime.lib")

# Explicit include dirs (same style as your working file)
target_include_directories(pyfastchess._core PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/vendor
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_features(pyfastchess._core PRIVATE cxx_std_17)

# 32-bit proof signatures in the priors cache (56-byte CacheEntry)
option(PF_PROOF_SIG32 "Store 32-bit proof signatures" OFF)
if (PF_PROOF_SIG32)
  target_compile_definitions(pyfastchess._core PRIVATE PF_PROOF_SIG32)
endif()
if (MSVC)
  target_compile_options(pyfastchess._core PRIVATE /permissive- /Zc:__cplusplus /arch:AVX2)
endif()

# Keep the module name stable so "import pyfastchess._core" works
set_target_properties(pyfastchess._core PROPERTIES OUTPUT_NAME "_core")

# Install the extension into the pyfastchess package directory (same as your original)
if (WIN32)
  install(TARGETS pyfastchess._core
    RUNTIME DESTINATION pyfastchess
    LIBRARY DESTINATION pyfastchess
    ARCHIVE DESTINATION pyfastchess)
  # next to _core so __init__.py's add_dll_directory finds this copy
  install(FILES "${ORT_ROOT}/lib/onnxruntime.dll" DESTINATION pyfastchess)
else()
  install(TARGETS pyfastchess._core
    LIBRARY DESTINATION pyfastchess)
endif()
