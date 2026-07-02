add_library(qwen_runtime STATIC
  kv_cache_manager.cpp
  sampler.cpp
  streamer.cpp
  trt_engine_runner.cpp
  llm_runtime.cpp
)

find_path(TENSORRT_INCLUDE_DIR NvInfer.h
  PATHS
    /usr/include
    /usr/include/x86_64-linux-gnu
    /usr/include/aarch64-linux-gnu
    /usr/local/cuda/include
)
find_library(TENSORRT_INFER_LIB nvinfer)

target_include_directories(qwen_runtime PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(qwen_runtime PUBLIC CUDA::cudart ${CMAKE_DL_LIBS})
if(TENSORRT_INCLUDE_DIR AND TENSORRT_INFER_LIB)
  target_include_directories(qwen_runtime PUBLIC ${TENSORRT_INCLUDE_DIR})
  target_link_libraries(qwen_runtime PUBLIC ${TENSORRT_INFER_LIB})
  target_compile_definitions(qwen_runtime PUBLIC QWEN_TRT_RUNTIME=1)
  message(STATUS "TensorRT runtime enabled: ${TENSORRT_INCLUDE_DIR}")
else()
  target_compile_definitions(qwen_runtime PUBLIC QWEN_TRT_RUNTIME=0)
  message(STATUS "TensorRT runtime disabled: NvInfer.h/libnvinfer not found")
endif()
