add_executable(qwen_trt_cli main.cpp)
target_link_libraries(qwen_trt_cli PRIVATE qwen_runtime)
set_target_properties(qwen_trt_cli PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/app)
