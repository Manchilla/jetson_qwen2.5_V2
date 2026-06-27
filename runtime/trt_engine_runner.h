#pragma once

#include <string>

class TensorRTEngineRunner {
 public:
  explicit TensorRTEngineRunner(std::string plan_path);
  bool load();
  const std::string& plan_path() const { return plan_path_; }

 private:
  std::string plan_path_;
  bool loaded_{false};
};
