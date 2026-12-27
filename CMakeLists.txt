cmake_minimum_required(VERSION 3.20)
project(BWGFGraphics VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(bwgf_graphics INTERFACE)
target_include_directories(bwgf_graphics INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(bwgf_graphics_cli src/main.cpp)
target_link_libraries(bwgf_graphics_cli PRIVATE bwgf_graphics)
