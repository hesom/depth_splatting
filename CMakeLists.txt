cmake_minimum_required(VERSION 3.17)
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
set(CMAKE_CUDA_STANDARD 11)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

set(LIB_ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/dependencies)

set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
set(GTEST_CREATE_SHARED_LIBRARY ON CACHE BOOL "" FORCE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

add_subdirectory(${LIB_ROOT_DIR}/glfw)
add_subdirectory(${LIB_ROOT_DIR}/tinyply)
add_subdirectory(${LIB_ROOT_DIR}/args)
add_subdirectory(${LIB_ROOT_DIR}/tinycolormap)

find_package(OpenMP)
find_package(OpenGL REQUIRED)

file(GLOB_RECURSE SRC "src/*.cpp" "src/*.c" "src/*.h" "src/shaders/*" "src/*.cu")

set(SHADER_DIR ${CMAKE_SOURCE_DIR}/src/shaders)
stringify_shaders(
    splat.vert
    splat.frag
    splat_hist.vert
    acc.vert
    acc.frag
    splat_anisotropic.vert
    splatcount_anisotropic.frag
    splatcount_hist.frag
    histogram_pass.vert
    histogram_pass.frag
    hist_visibility.frag
    minmax_pass.frag
    minmax_pass.vert
    visibility.vert
    visibility.frag
    fullscreenquad.vert
    final.frag
    splatcount.frag
    interpolate.frag
    copy.frag
    clearacctexture.frag
    clearhist.frag
    finalacc.frag
    mesh.vert
    mesh.frag
    diff.frag
    tangentframe.geom
    texture.frag
)
set(GENERATED_HEADERS
    ${GENERATED_HEADER_DIR}/splat.vert.h
    ${GENERATED_HEADER_DIR}/splat_hist.vert.h
    ${GENERATED_HEADER_DIR}/splat.frag.h
    ${GENERATED_HEADER_DIR}/acc.vert.h
    ${GENERATED_HEADER_DIR}/acc.frag.h
    ${GENERATED_HEADER_DIR}/splat_anisotropic.vert.h
    ${GENERATED_HEADER_DIR}/splatcount_anisotropic.frag.h
    ${GENERATED_HEADER_DIR}/splatcount_hist.frag.h
    ${GENERATED_HEADER_DIR}/visibility.vert.h
    ${GENERATED_HEADER_DIR}/visibility.frag.h
    ${GENERATED_HEADER_DIR}/fullscreenquad.vert.h
    ${GENERATED_HEADER_DIR}/final.frag.h
    ${GENERATED_HEADER_DIR}/histogram_pass.frag.h
    ${GENERATED_HEADER_DIR}/histogram_pass.vert.h
    ${GENERATED_HEADER_DIR}/hist_visibility.frag.h
    ${GENERATED_HEADER_DIR}/minmax_pass.vert.h
    ${GENERATED_HEADER_DIR}/minmax_pass.frag.h
    ${GENERATED_HEADER_DIR}/splatcount.frag.h
    ${GENERATED_HEADER_DIR}/interpolate.frag.h
    ${GENERATED_HEADER_DIR}/copy.frag.h
    ${GENERATED_HEADER_DIR}/clearacctexture.frag.h
    ${GENERATED_HEADER_DIR}/clearhist.frag.h
    ${GENERATED_HEADER_DIR}/finalacc.frag.h
    ${GENERATED_HEADER_DIR}/mesh.vert.h
    ${GENERATED_HEADER_DIR}/mesh.frag.h
    ${GENERATED_HEADER_DIR}/diff.frag.h
    ${GENERATED_HEADER_DIR}/tangentframe.geom.h
    ${GENERATED_HEADER_DIR}/texture.frag.h
)

add_executable(${targetname}
    ${SRC}
    main.cpp
    ${GENERATED_HEADERS}
)

macro(add_eval_script arg)
    add_executable(${arg}
        ${SRC}
        ${arg}.cpp
        ${GENERATED_HEADERS}
    )

    set_target_properties(${arg} PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
    set_property(TARGET ${arg} PROPERTY CUDA_ARCHITECTURES 60 61 70 72 75 80)

    target_include_directories(${arg}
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
    )

    target_compile_definitions(${arg} PRIVATE GLFW_INCLUDE_NONE)

    target_link_libraries(${arg}
        PRIVATE ${OPENGL_gl_LIBRARY}
        PRIVATE glfw
        PRIVATE tinyply
        PRIVATE args
    )

    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_link_libraries(${arg}
            PRIVATE stdc++fs
            PRIVATE OpenMP::OpenMP_CXX
        )
        target_compile_options(${arg} PRIVATE -w)
    endif()

    if(WIN32 OR MSVC)
        set(WIN_DATASET_DIR "D:/Large_Datasets/")
        target_compile_definitions(${arg}
            PRIVATE DATA_DIR="${WIN_DATASET_DIR}"
        )
    elseif(UNIX)
        set(LINUX_DATASET_DIR "/home/sommerhoff/projects/datasets/")
        target_compile_definitions(${arg}
            PRIVATE DATA_DIR="${LINUX_DATASET_DIR}"
        )
    endif()
endmacro()

set_target_properties(${targetname} PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

set_property(TARGET ${targetname} PROPERTY CUDA_ARCHITECTURES 60 61 70 72 75 80)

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
)

target_compile_definitions(${targetname} PRIVATE GLFW_INCLUDE_NONE)

target_link_libraries(${targetname}
    PRIVATE ${OPENGL_gl_LIBRARY}
    PRIVATE glfw
    PRIVATE tinyply
    PRIVATE args
)
    
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
target_link_libraries(${targetname}
    PRIVATE stdc++fs
    PRIVATE OpenMP::OpenMP_CXX
)

target_compile_options(${targetname} PRIVATE -w)
endif()

if(WIN32 OR MSVC)
    set(WIN_DATASET_DIR "D:/Large_Datasets/")
    target_compile_definitions(${targetname}
        PRIVATE DATA_DIR="${WIN_DATASET_DIR}"
    )
elseif(UNIX)
    set(LINUX_DATASET_DIR "/home/sommerhoff/projects/datasets/")
    target_compile_definitions(${targetname}
        PRIVATE DATA_DIR="${LINUX_DATASET_DIR}"
    )
endif()

add_eval_script(eval_fountain)
add_eval_script(eval_iclnuim)
add_eval_script(eval_wall)
add_eval_script(eval_totempole)
add_eval_script(eval_bricks)
add_eval_script(eval_tomb)