add_library(qwen_trt_plugins SHARED
  rmsnorm_kernel.cu
  awq_linear_kernel.cu
  rope_kv_cache_kernel.cu
  decode_attention_kernel.cu
  plugin_registry.cpp
)

find_path(TENSORRT_INCLUDE_DIR NvInfer.h
  PATHS
    /usr/include
    /usr/include/x86_64-linux-gnu
    /usr/include/aarch64-linux-gnu
    /usr/local/cuda/include
)
find_library(TENSORRT_INFER_LIB nvinfer)

if(TENSORRT_INCLUDE_DIR AND TENSORRT_INFER_LIB)
  target_sources(qwen_trt_plugins PRIVATE awq_linear_plugin.cpp rope_kv_cache_plugin.cpp decode_attention_plugin.cpp)
  target_include_directories(qwen_trt_plugins PRIVATE ${TENSORRT_INCLUDE_DIR})
  target_link_libraries(qwen_trt_plugins PUBLIC ${TENSORRT_INFER_LIB})
  target_compile_definitions(qwen_trt_plugins PRIVATE QWEN_TRT_PLUGIN_CLASSES=1)
  message(STATUS "TensorRT plugin classes enabled: ${TENSORRT_INCLUDE_DIR}")
else()
  message(STATUS "TensorRT plugin classes disabled: NvInfer.h/libnvinfer not found")
endif()

target_include_directories(qwen_trt_plugins
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(qwen_trt_plugins PUBLIC CUDA::cudart)

set_target_properties(qwen_trt_plugins PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/plugins
  CUDA_ARCHITECTURES "87"
)
