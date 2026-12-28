cmake_minimum_required(VERSION 3.20)
project(BWGFGraphics VERSION 0.4.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(bwgf_core STATIC
    src/bwgsl_compiler.cpp
    src/bwgf_runtime.cpp
    src/bwgf_scene3d.cpp
    src/bwgf_ref_backend.cpp
)

target_include_directories(bwgf_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_executable(bwgslc
    tools/bwgslc.cpp
)
target_link_libraries(bwgslc PRIVATE bwgf_core)

add_executable(bwgf_demo
    tools/bwgf_demo.cpp
)
target_link_libraries(bwgf_demo PRIVATE bwgf_core)
