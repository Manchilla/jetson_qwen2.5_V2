#pragma once

#include <cuda_runtime.h>

#if QWEN_TRT_RUNTIME
#include <NvInfer.h>
#else
namespace nvinfer1 {
struct Dims {
  int nbDims{0};
  int d[8]{};
};
enum class DataType { kFLOAT, kHALF, kINT32 };
}  // namespace nvinfer1
#endif

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

class TensorRTEngineRunner {
 public:
  explicit TensorRTEngineRunner(std::string plan_path);
  ~TensorRTEngineRunner();

  TensorRTEngineRunner(const TensorRTEngineRunner&) = delete;
  TensorRTEngineRunner& operator=(const TensorRTEngineRunner&) = delete;

  bool load();
  bool set_tensor_address(const std::string& name, void* ptr);
  bool execute(cudaStream_t stream);

  std::vector<std::string> input_names() const;
  std::vector<std::string> output_names() const;
  nvinfer1::Dims tensor_shape(const std::string& name) const;
  nvinfer1::DataType tensor_dtype(const std::string& name) const;
  std::size_t tensor_volume(const std::string& name) const;

  const std::string& plan_path() const { return plan_path_; }
  bool loaded() const { return engine_ != nullptr && context_ != nullptr; }

 private:
  std::string plan_path_;
#if QWEN_TRT_RUNTIME
  nvinfer1::IRuntime* runtime_{nullptr};
  nvinfer1::ICudaEngine* engine_{nullptr};
  nvinfer1::IExecutionContext* context_{nullptr};
#else
  void* runtime_{nullptr};
  void* engine_{nullptr};
  void* context_{nullptr};
#endif
};
