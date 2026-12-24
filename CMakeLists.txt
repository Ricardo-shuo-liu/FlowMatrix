cmake_minimum_required(VERSION 3.16)
project(flowmatrix C CXX)

file(
    GLOB LIB_SOURCES
    CONFIGURE_DEPENDS
    src/core/*.c
    src/autograd/*.c
    src/autograd/ops/*.c
    src/autograd/backward/*.c
    src/phi/*.c
)

add_library(flowmatrix_lib STATIC ${LIB_SOURCES})
target_include_directories(flowmatrix_lib PUBLIC Include)
enable_testing()
add_subdirectory(tests)
