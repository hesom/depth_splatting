cmake_minimum_required(VERSION 3.17)
project(depth_splatting LANGUAGES CXX C)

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

if (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
# set cuda compiler to Clang too
    set(USE_CLANG ON)
    find_package(CUDA REQUIRED)
    list(APPEND CMAKE_CXX_SOURCE_FILE_EXTENSIONS cu)
    SET(OUTPUTFILE ${CMAKE_CURRENT_BINARY_DIR}/cuda_script) # No suffix required
    SET(CUDAFILE ${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_cuda.cu)
    execute_process(COMMAND clang -fuse-ld=ld -fexceptions --cuda-gpu-arch=sm_62 --cuda-path=${CUDA_TOOLKIT_ROOT_DIR} -L${CUDA_TOOLKIT_ROOT_DIR}/lib64 -lcudart ${CUDAFILE} -o ${OUTPUTFILE})
    execute_process(COMMAND clang --version)
    execute_process(COMMAND ${OUTPUTFILE} RESULT_VARIABLE CUDA_RETURN_CODE OUTPUT_VARIABLE ARCH)
    if(${CUDA_RETURN_CODE} EQUAL 0)
	    SET(CUDA_SUCCESS "TRUE")
    else() 
        SET(CUDA_SUCCESS "FALSE")
    endif() 
    if (${CUDA_SUCCESS})
        message(STATUS "CUDA Architecture: ${ARCH}")
    else()
        message(WARNING ${ARCH})
    endif()

    add_compile_options("-Wno-unused-command-line-argument;-Wno-unused-result;-Wno-deprecated-declarations;-Wno-unsupported-target-opt")
    add_compile_options("$<$<CONFIG:DEBUG>:-g;-gcodeview;>")
    add_compile_options("$<$<CONFIG:RELWITHDEBINFO>:-g;-gcodeview;>")
    add_compile_options("-fuse-ld=ld;-fexceptions;--cuda-gpu-arch=sm_${ARCH};--cuda-path=${CUDA_TOOLKIT_ROOT_DIR}")
else()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 14)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
endif()

set(LIB_ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/dependencies)

set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
set(GTEST_CREATE_SHARED_LIBRARY ON CACHE BOOL "" FORCE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

add_subdirectory(${LIB_ROOT_DIR}/glfw)
add_subdirectory(${LIB_ROOT_DIR}/tinyply)
add_subdirectory(${LIB_ROOT_DIR}/googletest)
add_subdirectory(${LIB_ROOT_DIR}/args)

file(GLOB_RECURSE SRC "src/*.cpp" "src/*.c" "src/*.h" "src/shaders/*" "src/*.cu")

set(SHADER_DIR ${CMAKE_SOURCE_DIR}/src/shaders)
stringify_shaders(
    splat.vert
    splat.frag
    acc.vert
    acc.frag
    visibility.vert
    fullscreenquad.vert
    final.frag
    splatcount.frag
    peel.vert
    peel.frag
    interpolate.frag
    copy.frag
)
set(GENERATED_HEADERS
    ${GENERATED_HEADER_DIR}/splat.vert.h
    ${GENERATED_HEADER_DIR}/splat.frag.h
    ${GENERATED_HEADER_DIR}/acc.vert.h
    ${GENERATED_HEADER_DIR}/acc.frag.h
    ${GENERATED_HEADER_DIR}/visibility.vert.h
    ${GENERATED_HEADER_DIR}/fullscreenquad.vert.h
    ${GENERATED_HEADER_DIR}/final.frag.h
    ${GENERATED_HEADER_DIR}/splatcount.frag.h
    ${GENERATED_HEADER_DIR}/peel.vert.h
    ${GENERATED_HEADER_DIR}/peel.frag.h
    ${GENERATED_HEADER_DIR}/interpolate.frag.h
    ${GENERATED_HEADER_DIR}/copy.frag.h
)

add_executable(${targetname}
    ${SRC}
    ${GENERATED_HEADERS}
)

set_target_properties(${targetname} PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

target_include_directories(${targetname}
    PRIVATE ${LIB_ROOT_DIR}/glfw/include
    PRIVATE ${LIB_ROOT_DIR}/tinyply/source
    PRIVATE ${LIB_ROOT_DIR}/glad
    PRIVATE ${LIB_ROOT_DIR}/KHR
    PRIVATE ${LIB_ROOT_DIR}/glm
    PRIVATE src
    PRIVATE ${GENERATED_HEADER_DIR}
    PRIVATE ${CUDA_INCLUDE_DIRS}
)

find_package(OpenGL REQUIRED)

target_compile_definitions(${targetname} PRIVATE GLFW_INCLUDE_NONE)

target_link_libraries(${targetname}
    PRIVATE ${OPENGL_gl_LIBRARY}
    PRIVATE glfw
    PRIVATE tinyply
    PRIVATE args
    PRIVATE ${CUDA_LIBRARIES}
)

# ---------------- UNIT TESTS -----------------------
set(unit_test_name run_unit_tests)
add_executable(${unit_test_name}
    tests/tests.cpp
    src/pointcloud.cpp
    src/pointcloudcuda.cpp
    src/pointcloudcuda.cu
    src/glad.c
    )
set_target_properties(${unit_test_name} PROPERTIES
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    GTEST_LINKED_AS_SHARED_LIBRARY 1
)
target_include_directories(${unit_test_name}
    PRIVATE ${LIB_ROOT_DIR}/glfw/include
    PRIVATE ${LIB_ROOT_DIR}/tinyply/source
    PRIVATE ${LIB_ROOT_DIR}/glad
    PRIVATE ${LIB_ROOT_DIR}/KHR
    PRIVATE ${LIB_ROOT_DIR}/glm
    PRIVATE src
    PRIVATE ${GENERATED_HEADER_DIR}
    PRIVATE ${CUDA_INCLUDE_DIRS}
)
target_compile_definitions(${unit_test_name} PRIVATE GLFW_INCLUDE_NONE)
target_link_libraries(${unit_test_name}
    PRIVATE ${OPENGL_gl_LIBRARY}
    PRIVATE glfw
    PRIVATE tinyply
    PRIVATE gtest_main
    PRIVATE ${CUDA_LIBRARIES}
)