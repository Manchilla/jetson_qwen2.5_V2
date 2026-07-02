#include "llm_runtime.h"

#include <iostream>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string arg_value(int argc, char** argv, const std::string& name, const std::string& fallback) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (argv[i] == name) {
      return argv[i + 1];
    }
  }
  return fallback;
}

std::vector<std::int32_t> parse_input_ids(const std::string& text) {
  std::vector<std::int32_t> ids;
  std::stringstream ss(text);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) {
      ids.push_back(static_cast<std::int32_t>(std::stoi(item)));
    }
  }
  return ids;
}

}  // namespace

int main(int argc, char** argv) {
  RuntimeOptions options;
  options.runtime_config = arg_value(argc, argv, "--runtime-config", "configs/runtime_config.json");
  options.prompt = arg_value(argc, argv, "--prompt", "简单介绍一下 Jetson Orin Nano。");
  auto ids = arg_value(argc, argv, "--input-ids", "");
  if (!ids.empty()) {
    options.input_ids = parse_input_ids(ids);
  }
  auto max_new_tokens = arg_value(argc, argv, "--max-new-tokens", "");
  if (!max_new_tokens.empty()) {
    options.max_new_tokens = std::stoi(max_new_tokens);
  }

  LLMRuntime runtime;
  return runtime.generate(options);
}
