#include "trt_engine_runner.h"

#include <fstream>

TensorRTEngineRunner::TensorRTEngineRunner(std::string plan_path) : plan_path_(std::move(plan_path)) {}

bool TensorRTEngineRunner::load() {
  // This lightweight runner validates plan presence now. Deserialization and
  // enqueueV3 binding are added after the TensorRT network builders emit real
  // Qwen prefill/decode engines.
  std::ifstream f(plan_path_, std::ios::binary);
  loaded_ = f.good();
  return loaded_;
}
