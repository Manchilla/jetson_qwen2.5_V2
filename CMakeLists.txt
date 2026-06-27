cmake_minimum_required(VERSION 3.22)
project(jetson_qwen25_trt_awq LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(CUDAToolkit REQUIRED)

add_subdirectory(plugins)
add_subdirectory(runtime)
add_subdirectory(app)
add_subdirectory(benchmark)
