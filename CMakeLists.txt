cmake_minimum_required(VERSION 3.20)
project(BWGFGraphics VERSION 0.7.0 LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(BWGF_TOP_LEVEL ON)
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    endif()
else()
    set(BWGF_TOP_LEVEL OFF)
endif()

option(BWGF_BUILD_TOOLS "Build bwgslc, bwgf_demo and bwgf_risc" ON)
option(BWGF_BUILD_TESTS "Build the tests" ${BWGF_TOP_LEVEL})
option(BWGF_INSTALL "Add install rules" ${BWGF_TOP_LEVEL})
option(BWGF_SANITIZE "Build with address and undefined-behavior sanitizers" OFF)

include(GNUInstallDirs)

add_library(bwgf_core STATIC
    src/bwgf_ir.cpp
    src/bwgsl_compiler.cpp
    src/bwgf_runtime.cpp
    src/bwgf_scene3d.cpp
    src/bwgf_shader_vm.cpp
    src/bwgf_ref_backend.cpp
    src/bwgf_gpu_codegen.cpp
)
add_library(BWGF::core ALIAS bwgf_core)
set_target_properties(bwgf_core PROPERTIES EXPORT_NAME core)
target_compile_features(bwgf_core PUBLIC cxx_std_20)
target_include_directories(bwgf_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

function(bwgf_configure target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
    endif()
    if(BWGF_SANITIZE)
        target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-sanitize-recover=all -g)
        target_link_options(${target} PUBLIC -fsanitize=address,undefined)
    endif()
endfunction()
bwgf_configure(bwgf_core)

if(BWGF_BUILD_TOOLS OR BWGF_BUILD_TESTS)
    add_executable(bwgslc tools/bwgslc.cpp)
    target_link_libraries(bwgslc PRIVATE bwgf_core)
    bwgf_configure(bwgslc)

    add_executable(bwgf_demo tools/bwgf_demo.cpp)
    target_link_libraries(bwgf_demo PRIVATE bwgf_core)
    target_compile_definitions(bwgf_demo PRIVATE BWGF_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders")
    bwgf_configure(bwgf_demo)

    add_executable(bwgf_risc src/main.cpp)
    target_link_libraries(bwgf_risc PRIVATE bwgf_core)
    bwgf_configure(bwgf_risc)
endif()

if(BWGF_BUILD_TESTS)
    enable_testing()
    add_executable(bwgf_tests
        tests/test_main.cpp
        tests/test_compiler.cpp
        tests/test_scene.cpp
        tests/test_backend.cpp
        tests/test_gpu_codegen.cpp
    )
    target_link_libraries(bwgf_tests PRIVATE bwgf_core)
    target_compile_definitions(bwgf_tests PRIVATE BWGF_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/shaders")
    bwgf_configure(bwgf_tests)

    add_test(NAME unit COMMAND bwgf_tests)
    add_test(NAME risc_self_test COMMAND bwgf_risc --self-test)
    add_test(NAME demo COMMAND bwgf_demo)
    foreach(shader ddg_surface lit_mesh mirror_rays heat_step fill_gradient textured_glow)
        add_test(NAME bwgslc_${shader}
            COMMAND bwgslc ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}.bwgsl ${CMAKE_CURRENT_BINARY_DIR}/${shader}.bwgir)
    endforeach()
    add_test(NAME bwgslc_gpu_fragment COMMAND bwgslc --target=bwgfgpu
        ${CMAKE_CURRENT_SOURCE_DIR}/shaders/textured_glow.bwgsl ${CMAKE_CURRENT_BINARY_DIR}/textured_glow.bin)
    add_test(NAME bwgslc_gpu_compute COMMAND bwgslc --target=bwgfgpu --buffer=0=0x24100
        ${CMAKE_CURRENT_SOURCE_DIR}/shaders/fill_gradient.bwgsl ${CMAKE_CURRENT_BINARY_DIR}/fill_gradient.bin)
endif()

if(BWGF_INSTALL)
    include(CMakePackageConfigHelpers)
    install(TARGETS bwgf_core EXPORT BWGFGraphicsTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(EXPORT BWGFGraphicsTargets NAMESPACE BWGF:: FILE BWGFGraphicsConfig.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/BWGFGraphics)
    write_basic_package_version_file(BWGFGraphicsConfigVersion.cmake COMPATIBILITY SameMinorVersion)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/BWGFGraphicsConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/BWGFGraphics)
    if(TARGET bwgslc)
        install(TARGETS bwgslc RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
endif()
