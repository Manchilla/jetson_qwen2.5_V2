#pragma once

#include <string>

struct RuntimeOptions {
  std::string runtime_config;
  std::string prompt;
};

class LLMRuntime {
 public:
  int generate(const RuntimeOptions& options);
};
