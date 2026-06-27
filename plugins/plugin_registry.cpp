#include <cstdio>

extern "C" const char* qwen_trt_plugin_registry_version() {
  return "qwen_trt_plugins_smoke_v0";
}

extern "C" void qwen_trt_plugin_registry_describe() {
  std::puts("qwen_trt_plugins: CUDA kernel scaffold loaded");
}
