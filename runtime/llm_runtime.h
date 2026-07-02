#pragma once

#include <string>
#include <cstdint>
#include <vector>

struct RuntimeOptions {
  std::string runtime_config;
  std::string prompt;
  std::vector<std::int32_t> input_ids;
  int max_new_tokens{0};
};

class LLMRuntime {
 public:
  int generate(const RuntimeOptions& options);
};
