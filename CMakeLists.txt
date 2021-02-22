cmake_minimum_required(VERSION 3.18)
project(depth_splatting LANGUAGES CUDA CXX C)

include(cmake/StringifyShaders.cmake)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(targetname depth_splatting)

set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

set(ARGS_BUILD_EXAMPLE OFF CACHE BOOL "" FORCE)
set(ARGS_BUILD_UNITTESTS OFF CACHE BOOL "" FORCE)

set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

set(LIB_ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/dependencies)

set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
set(GTEST_CREATE_SHARED_LIBRARY ON CACHE BOOL "" FORCE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

set(HDF5_EXTERNALLY_CONFIGURED 1)
set(HDF5_GENERATE_HEADERS OFF CACHE BOOL "Turn off header generation for HDF5" FORCE)
set(HDF5_BUILD_FORTRAN OFF)
set(HDF5_BUILD_CPP_LIB OFF)
set(HDF5_BUILD_HL_LIB OFF)
set(BUILD_SHARED_LIBS OFF)
set(HDF5_BUILD_TOOLS OFF)
set(HDF5_BUILD_EXAMPLES OFF)
set(BUILD_TESTING OFF)

add_subdirectory(${LIB_ROOT_DIR}/glfw)
add_subdirectory(${LIB_ROOT_DIR}/tinyply)
add_subdirectory(${LIB_ROOT_DIR}/googletest)
add_subdirectory(${LIB_ROOT_DIR}/args)
add_subdirectory(${LIB_ROOT_DIR}/tinycolormap)
add_subdirectory(${LIB_ROOT_DIR}/hdf5)

find_package(OpenMP)

file(GLOB_RECURSE SRC "src/*.cpp" "src/*.c" "src/*.h" "src/shaders/*" "src/*.cu" "src/*.cuh")

set(SHADER_DIR ${CMAKE_SOURCE_DIR}/src/shaders)
stringify_shaders(
    splat.vert
    splat.frag
    acc.vert
    acc.frag
    visibility.vert
    visibility.frag
    fullscreenquad.vert
    final.frag
    splatcount.frag
    interpolate.frag
    copy.frag
    clearacctexture.frag
    finalacc.frag
    mesh.vert
    mesh.frag
    diff.frag
    tangentframe.geom
)
set(GENERATED_HEADERS
    ${GENERATED_HEADER_DIR}/splat.vert.h
    ${GENERATED_HEADER_DIR}/splat.frag.h
    ${GENERATED_HEADER_DIR}/acc.vert.h
    ${GENERATED_HEADER_DIR}/acc.frag.h
    ${GENERATED_HEADER_DIR}/visibility.vert.h
    ${GENERATED_HEADER_DIR}/visibility.frag.h
    ${GENERATED_HEADER_DIR}/fullscreenquad.vert.h
    ${GENERATED_HEADER_DIR}/final.frag.h
    ${GENERATED_HEADER_DIR}/splatcount.frag.h
    ${GENERATED_HEADER_DIR}/interpolate.frag.h
    ${GENERATED_HEADER_DIR}/copy.frag.h
    ${GENERATED_HEADER_DIR}/clearacctexture.frag.h
    ${GENERATED_HEADER_DIR}/finalacc.frag.h
    ${GENERATED_HEADER_DIR}/mesh.vert.h
    ${GENERATED_HEADER_DIR}/mesh.frag.h
    ${GENERATED_HEADER_DIR}/diff.frag.h
    ${GENERATED_HEADER_DIR}/tangentframe.geom.h
)

add_executable(${targetname}
    ${SRC}
    ${GENERATED_HEADERS}
)

set_target_properties(${targetname} PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_property(TARGET ${targetname} PROPERTY CUDA_ARCHITECTURES 52 60 61 70 75 80 86)

target_include_directories(${targetname}
    PRIVATE ${LIB_ROOT_DIR}/glfw/include
    PRIVATE ${LIB_ROOT_DIR}/tinyply/source
    PRIVATE ${LIB_ROOT_DIR}/glad
    PRIVATE ${LIB_ROOT_DIR}/KHR
    PRIVATE ${LIB_ROOT_DIR}/glm
    PRIVATE ${LIB_ROOT_DIR}/tinycolormap/include
    PRIVATE src
    PRIVATE ${GENERATED_HEADER_DIR}
    PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
    PRIVATE ${LIB_ROOT_DIR}/eigen
    PRIVATE ${LIB_ROOT_DIR}/hdf5/src
)

find_package(OpenGL REQUIRED)

target_compile_definitions(${targetname} PRIVATE GLFW_INCLUDE_NONE)

target_link_libraries(${targetname}
    PRIVATE ${OPENGL_gl_LIBRARY}
    PRIVATE glfw
    PRIVATE tinyply
    PRIVATE args
    PRIVATE hdf5-static
    PRIVATE cuda
    )
    
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
target_link_libraries(${targetname}
    PRIVATE stdc++fs
    PRIVATE OpenMP::OpenMP_CXX
)
endif()

# ---------------- UNIT TESTS -----------------------
set(unit_test_name run_unit_tests)
add_executable(${unit_test_name}
    tests/tests.cpp
    tests/kdtree_test.cpp
    src/pointcloud.cpp
    src/glad.c
    src/lodepng.cpp
    src/globalstate.cpp
    src/kdtree.cu
    )
set_target_properties(${unit_test_name} PROPERTIES
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    GTEST_LINKED_AS_SHARED_LIBRARY 1
)
set_property(TARGET ${unit_test_name} PROPERTY CUDA_ARCHITECTURES 52 60 61 70 75 80 86)
target_include_directories(${unit_test_name}
    PRIVATE ${LIB_ROOT_DIR}/glfw/include
    PRIVATE ${LIB_ROOT_DIR}/tinyply/source
    PRIVATE ${LIB_ROOT_DIR}/glad
    PRIVATE ${LIB_ROOT_DIR}/KHR
    PRIVATE ${LIB_ROOT_DIR}/glm
    PRIVATE src
    PRIVATE ${GENERATED_HEADER_DIR}
    PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
    PRIVATE ${LIB_ROOT_DIR}/eigen
    PRIVATE ${LIB_ROOT_DIR}/tinycolormap/include
)
target_compile_definitions(${unit_test_name} PRIVATE GLFW_INCLUDE_NONE)
target_link_libraries(${unit_test_name}
    PRIVATE ${OPENGL_gl_LIBRARY}
    PRIVATE glfw
    PRIVATE tinyply
    PRIVATE gtest_main
    PRIVATE cuda
)