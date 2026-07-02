#include "trt_engine_runner.h"

#if QWEN_TRT_RUNTIME
#include <NvInferRuntime.h>
#endif

#include <fstream>
#include <iostream>
#include <iterator>

namespace {

#if QWEN_TRT_RUNTIME
class TrtLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override {
    if (severity <= Severity::kWARNING) {
      std::cerr << "[TensorRT] " << msg << std::endl;
    }
  }
};

TrtLogger& logger() {
  static TrtLogger instance;
  return instance;
}
#endif

std::size_t volume(nvinfer1::Dims dims) {
  std::size_t total = 1;
  for (int i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] < 0) {
      return 0;
    }
    total *= static_cast<std::size_t>(dims.d[i]);
  }
  return total;
}

}  // namespace

TensorRTEngineRunner::TensorRTEngineRunner(std::string plan_path) : plan_path_(std::move(plan_path)) {}

TensorRTEngineRunner::~TensorRTEngineRunner() {
#if QWEN_TRT_RUNTIME
  delete context_;
  delete engine_;
  delete runtime_;
#endif
}

bool TensorRTEngineRunner::load() {
#if !QWEN_TRT_RUNTIME
  std::cerr << "[runtime] TensorRT C++ runtime support is not compiled in this build" << std::endl;
  return false;
#else
  std::ifstream f(plan_path_, std::ios::binary);
  if (!f.good()) {
    std::cerr << "[runtime] TensorRT plan not found: " << plan_path_ << std::endl;
    return false;
  }
  std::vector<char> plan((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  runtime_ = nvinfer1::createInferRuntime(logger());
  if (runtime_ == nullptr) {
    std::cerr << "[runtime] failed to create TensorRT runtime" << std::endl;
    return false;
  }
  engine_ = runtime_->deserializeCudaEngine(plan.data(), plan.size());
  if (engine_ == nullptr) {
    std::cerr << "[runtime] failed to deserialize TensorRT plan: " << plan_path_ << std::endl;
    return false;
  }
  context_ = engine_->createExecutionContext();
  if (context_ == nullptr) {
    std::cerr << "[runtime] failed to create TensorRT execution context" << std::endl;
    return false;
  }
  return true;
#endif
}

bool TensorRTEngineRunner::set_tensor_address(const std::string& name, void* ptr) {
#if !QWEN_TRT_RUNTIME
  (void) name;
  (void) ptr;
  return false;
#else
  return context_ != nullptr && context_->setTensorAddress(name.c_str(), ptr);
#endif
}

bool TensorRTEngineRunner::execute(cudaStream_t stream) {
#if !QWEN_TRT_RUNTIME
  (void) stream;
  return false;
#else
  return context_ != nullptr && context_->enqueueV3(stream);
#endif
}

std::vector<std::string> TensorRTEngineRunner::input_names() const {
  std::vector<std::string> names;
#if QWEN_TRT_RUNTIME
  if (engine_ == nullptr) {
    return names;
  }
  for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
    const char* name = engine_->getIOTensorName(i);
    if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
      names.emplace_back(name);
    }
  }
#endif
  return names;
}

std::vector<std::string> TensorRTEngineRunner::output_names() const {
  std::vector<std::string> names;
#if QWEN_TRT_RUNTIME
  if (engine_ == nullptr) {
    return names;
  }
  for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
    const char* name = engine_->getIOTensorName(i);
    if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT) {
      names.emplace_back(name);
    }
  }
#endif
  return names;
}

nvinfer1::Dims TensorRTEngineRunner::tensor_shape(const std::string& name) const {
#if !QWEN_TRT_RUNTIME
  (void) name;
  return nvinfer1::Dims{};
#else
  if (engine_ == nullptr) {
    return nvinfer1::Dims{};
  }
  return engine_->getTensorShape(name.c_str());
#endif
}

nvinfer1::DataType TensorRTEngineRunner::tensor_dtype(const std::string& name) const {
#if !QWEN_TRT_RUNTIME
  (void) name;
  return nvinfer1::DataType::kFLOAT;
#else
  return engine_->getTensorDataType(name.c_str());
#endif
}

std::size_t TensorRTEngineRunner::tensor_volume(const std::string& name) const {
  return volume(tensor_shape(name));
}
