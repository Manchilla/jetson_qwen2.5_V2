add_library(qwen_runtime STATIC
  kv_cache_manager.cpp
  sampler.cpp
  streamer.cpp
  trt_engine_runner.cpp
  llm_runtime.cpp
)

target_include_directories(qwen_runtime PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(qwen_runtime PUBLIC CUDA::cudart)
