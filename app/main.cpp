#include "llm_runtime.h"

#include <iostream>
#include <string>

namespace {

std::string arg_value(int argc, char** argv, const std::string& name, const std::string& fallback) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (argv[i] == name) {
      return argv[i + 1];
    }
  }
  return fallback;
}

}  // namespace

int main(int argc, char** argv) {
  RuntimeOptions options;
  options.runtime_config = arg_value(argc, argv, "--runtime-config", "configs/runtime_config.json");
  options.prompt = arg_value(argc, argv, "--prompt", "简单介绍一下 Jetson Orin Nano。");

  LLMRuntime runtime;
  return runtime.generate(options);
}
