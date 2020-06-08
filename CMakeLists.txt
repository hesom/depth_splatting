cmake_minimum_required(VERSION 3.12)
project(depth_splatting)

include(cmake/StringifyShaders.cmake)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(targetname depth_splatting)

set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(LIB_ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/dependencies)

add_subdirectory(${LIB_ROOT_DIR}/glfw)
add_subdirectory(${LIB_ROOT_DIR}/tinyply)

file(GLOB_RECURSE SRC "src/*.cpp" "src/*.c" "src/*.h" "src/shaders/*")

set(SHADER_DIR ${CMAKE_SOURCE_DIR}/src/shaders)

add_executable(${targetname}
    ${SRC}
)

set_target_properties(${targetname} PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

target_include_directories(${targetname}
    PRIVATE ${LIB_ROOT_DIR}/glfw/include
    PRIVATE ${LIB_ROOT_DIR}/tinyply/source
    PRIVATE ${LIB_ROOT_DIR}/glad
    PRIVATE ${LIB_ROOT_DIR}/KHR
    PRIVATE ${LIB_ROOT_DIR}/glm
    PRIVATE ${SRC}
)

find_package(OpenGL REQUIRED)

target_compile_definitions(${targetname} PRIVATE GLFW_INCLUDE_NONE)

target_link_libraries(${targetname}
    PRIVATE ${OPENGL_gl_LIBRARY}
    PRIVATE glfw
    PRIVATE tinyply
)