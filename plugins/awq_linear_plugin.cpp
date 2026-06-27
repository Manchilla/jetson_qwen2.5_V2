#include "qwen_plugin_kernels.h"

#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <NvInferRuntimePlugin.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using nvinfer1::DataType;
using nvinfer1::DimsExprs;
using nvinfer1::DynamicPluginTensorDesc;
using nvinfer1::IExprBuilder;
using nvinfer1::IPluginCreator;
using nvinfer1::IPluginV2;
using nvinfer1::IPluginV2DynamicExt;
using nvinfer1::PluginField;
using nvinfer1::PluginFieldCollection;
using nvinfer1::PluginFieldType;
using nvinfer1::PluginTensorDesc;
using nvinfer1::TensorFormat;

constexpr char kPluginName[] = "AWQLinearPlugin";
constexpr char kPluginVersion[] = "1";

template <typename T>
void write_bytes(char*& dst, const T& value) {
  std::memcpy(dst, &value, sizeof(T));
  dst += sizeof(T);
}

template <typename T>
void read_bytes(const char*& src, T& value) {
  std::memcpy(&value, src, sizeof(T));
  src += sizeof(T);
}

template <typename T>
void write_vector(char*& dst, const std::vector<T>& values) {
  std::size_t bytes = values.size() * sizeof(T);
  std::memcpy(dst, values.data(), bytes);
  dst += bytes;
}

template <typename T>
void read_vector(const char*& src, std::vector<T>& values, std::size_t count) {
  values.resize(count);
  std::size_t bytes = count * sizeof(T);
  std::memcpy(values.data(), src, bytes);
  src += bytes;
}

class AWQLinearPlugin final : public IPluginV2DynamicExt {
 public:
  AWQLinearPlugin(
      std::string name,
      int in_features,
      int out_features,
      int group_size,
      std::vector<std::int32_t> qweight,
      std::vector<std::int32_t> qzeros,
      std::vector<half> scales)
      : name_(std::move(name)),
        in_features_(in_features),
        out_features_(out_features),
        group_size_(group_size),
        qweight_host_(std::move(qweight)),
        qzeros_host_(std::move(qzeros)),
        scales_host_(std::move(scales)) {}

  AWQLinearPlugin(std::string name, void const* data, std::size_t length) : name_(std::move(name)) {
    const char* ptr = static_cast<const char*>(data);
    const char* end = ptr + length;
    read_bytes(ptr, in_features_);
    read_bytes(ptr, out_features_);
    read_bytes(ptr, group_size_);
    std::size_t qweight_count = 0;
    std::size_t qzeros_count = 0;
    std::size_t scales_count = 0;
    read_bytes(ptr, qweight_count);
    read_bytes(ptr, qzeros_count);
    read_bytes(ptr, scales_count);
    read_vector(ptr, qweight_host_, qweight_count);
    read_vector(ptr, qzeros_host_, qzeros_count);
    read_vector(ptr, scales_host_, scales_count);
    if (ptr != end) {
      qweight_host_.clear();
      qzeros_host_.clear();
      scales_host_.clear();
    }
    if (std::getenv("QWEN_PLUGIN_DEBUG") != nullptr) {
      std::fprintf(stderr,
          "[AWQLinearPluginDeserialize] in=%d out=%d group=%d qweight=%zu qzeros=%zu scales=%zu q0=%d z0=%d s0_bits=0x%04x trailing=%td\n",
          in_features_,
          out_features_,
          group_size_,
          qweight_host_.size(),
          qzeros_host_.size(),
          scales_host_.size(),
          qweight_host_.empty() ? 0 : qweight_host_[0],
          qzeros_host_.empty() ? 0 : qzeros_host_[0],
          scales_host_.empty() ? 0 : static_cast<unsigned>(*reinterpret_cast<std::uint16_t const*>(&scales_host_[0])),
          end - ptr);
    }
  }

  ~AWQLinearPlugin() noexcept override { releaseDevice(); }

  int32_t getNbOutputs() const noexcept override { return 1; }

  DimsExprs getOutputDimensions(
      int32_t outputIndex, DimsExprs const* inputs, int32_t nbInputs, IExprBuilder& exprBuilder) noexcept override {
    (void) exprBuilder;
    if (outputIndex != 0 || nbInputs != 1) {
      return DimsExprs{};
    }
    DimsExprs out = inputs[0];
    if (out.nbDims > 0) {
      out.d[out.nbDims - 1] = exprBuilder.constant(out_features_);
    }
    return out;
  }

  bool supportsFormatCombination(
      int32_t pos, PluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override {
    if (nbInputs != 1 || nbOutputs != 1 || pos < 0 || pos > 1) {
      return false;
    }
    return inOut[pos].format == TensorFormat::kLINEAR && inOut[pos].type == DataType::kHALF;
  }

  void configurePlugin(
      DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const* out, int32_t nbOutputs)
      noexcept override {
    (void) in;
    (void) nbInputs;
    (void) out;
    (void) nbOutputs;
  }

  std::size_t getWorkspaceSize(
      PluginTensorDesc const* inputs, int32_t nbInputs, PluginTensorDesc const* outputs, int32_t nbOutputs)
      const noexcept override {
    (void) inputs;
    (void) nbInputs;
    (void) outputs;
    (void) nbOutputs;
    return 0;
  }

  int32_t enqueue(
      PluginTensorDesc const* inputDesc,
      PluginTensorDesc const* outputDesc,
      void const* const* inputs,
      void* const* outputs,
      void* workspace,
      cudaStream_t stream) noexcept override {
    (void) outputDesc;
    (void) workspace;
    if (!ensureDevice()) {
      return 1;
    }
    int rows = 1;
    for (int i = 0; i + 1 < inputDesc[0].dims.nbDims; ++i) {
      rows *= inputDesc[0].dims.d[i];
    }
    bool debug = std::getenv("QWEN_PLUGIN_DEBUG") != nullptr;
    if (debug && !debug_printed_) {
      std::int32_t q0 = 0;
      std::int32_t z0 = 0;
      half s0{};
      cudaMemcpy(&q0, qweight_dev_, sizeof(q0), cudaMemcpyDeviceToHost);
      cudaMemcpy(&z0, qzeros_dev_, sizeof(z0), cudaMemcpyDeviceToHost);
      cudaMemcpy(&s0, scales_dev_, sizeof(s0), cudaMemcpyDeviceToHost);
      std::fprintf(stderr,
          "[AWQLinearPluginEnqueue] nbDims=%d dims=",
          inputDesc[0].dims.nbDims);
      for (int i = 0; i < inputDesc[0].dims.nbDims; ++i) {
        std::fprintf(stderr, "%s%ld", i == 0 ? "" : "x", static_cast<long>(inputDesc[0].dims.d[i]));
      }
      std::fprintf(stderr,
          " rows=%d in=%d out=%d group=%d input=%p output=%p q0=%d z0=%d s0_bits=0x%04x stream=%p\n",
          rows,
          in_features_,
          out_features_,
          group_size_,
          inputs[0],
          outputs[0],
          q0,
          z0,
          static_cast<unsigned>(*reinterpret_cast<std::uint16_t const*>(&s0)),
          stream);
      debug_printed_ = true;
    }
    half input_debug[4]{};
    if (debug) {
      cudaMemcpy(input_debug, inputs[0], sizeof(input_debug), cudaMemcpyDeviceToHost);
    }
    auto status = qwen_awq_linear_w4a16_fp16(
        static_cast<const half*>(inputs[0]),
        static_cast<const std::int32_t*>(qweight_dev_),
        static_cast<const std::int32_t*>(qzeros_dev_),
        static_cast<const half*>(scales_dev_),
        static_cast<half*>(outputs[0]),
        rows,
        in_features_,
        out_features_,
        group_size_,
        stream);
    if (debug) {
      cudaError_t sync_status = cudaStreamSynchronize(stream);
      if (status == cudaSuccess) {
        status = sync_status;
      }
      half output_debug[8]{};
      cudaMemcpy(output_debug, outputs[0], sizeof(output_debug), cudaMemcpyDeviceToHost);
      std::fprintf(stderr,
          "[AWQLinearPluginEnqueueData] x0..3=[%.6g %.6g %.6g %.6g] y0..7=[%.6g %.6g %.6g %.6g %.6g %.6g %.6g %.6g]\n",
          __half2float(input_debug[0]),
          __half2float(input_debug[1]),
          __half2float(input_debug[2]),
          __half2float(input_debug[3]),
          __half2float(output_debug[0]),
          __half2float(output_debug[1]),
          __half2float(output_debug[2]),
          __half2float(output_debug[3]),
          __half2float(output_debug[4]),
          __half2float(output_debug[5]),
          __half2float(output_debug[6]),
          __half2float(output_debug[7]));
      if (status != cudaSuccess) {
        std::fprintf(stderr, "[AWQLinearPluginEnqueue] cuda error: %s\n", cudaGetErrorString(status));
      }
    }
    return status == cudaSuccess ? 0 : 1;
  }

  DataType getOutputDataType(int32_t index, DataType const* inputTypes, int32_t nbInputs) const noexcept override {
    (void) index;
    (void) inputTypes;
    (void) nbInputs;
    return DataType::kHALF;
  }

  IPluginV2DynamicExt* clone() const noexcept override {
    auto* p = new AWQLinearPlugin(name_, in_features_, out_features_, group_size_, qweight_host_, qzeros_host_, scales_host_);
    p->namespace_ = namespace_;
    return p;
  }

  int32_t initialize() noexcept override { return 0; }

  void terminate() noexcept override { releaseDevice(); }

  std::size_t getSerializationSize() const noexcept override {
    return sizeof(in_features_) + sizeof(out_features_) + sizeof(group_size_) + 3 * sizeof(std::size_t)
        + qweight_host_.size() * sizeof(std::int32_t) + qzeros_host_.size() * sizeof(std::int32_t)
        + scales_host_.size() * sizeof(half);
  }

  void serialize(void* buffer) const noexcept override {
    char* ptr = static_cast<char*>(buffer);
    write_bytes(ptr, in_features_);
    write_bytes(ptr, out_features_);
    write_bytes(ptr, group_size_);
    std::size_t qweight_count = qweight_host_.size();
    std::size_t qzeros_count = qzeros_host_.size();
    std::size_t scales_count = scales_host_.size();
    write_bytes(ptr, qweight_count);
    write_bytes(ptr, qzeros_count);
    write_bytes(ptr, scales_count);
    write_vector(ptr, qweight_host_);
    write_vector(ptr, qzeros_host_);
    write_vector(ptr, scales_host_);
  }

  void destroy() noexcept override { delete this; }

  char const* getPluginType() const noexcept override { return kPluginName; }
  char const* getPluginVersion() const noexcept override { return kPluginVersion; }

  void setPluginNamespace(char const* pluginNamespace) noexcept override {
    namespace_ = pluginNamespace == nullptr ? "" : pluginNamespace;
  }

  char const* getPluginNamespace() const noexcept override { return namespace_.c_str(); }

 private:
  bool ensureDevice() noexcept {
    if (qweight_dev_ != nullptr) {
      return true;
    }
    if (qweight_host_.empty() || qzeros_host_.empty() || scales_host_.empty()) {
      return false;
    }
    std::size_t qweight_bytes = qweight_host_.size() * sizeof(std::int32_t);
    std::size_t qzeros_bytes = qzeros_host_.size() * sizeof(std::int32_t);
    std::size_t scales_bytes = scales_host_.size() * sizeof(half);
    if (cudaMalloc(&qweight_dev_, qweight_bytes) != cudaSuccess) return false;
    if (cudaMalloc(&qzeros_dev_, qzeros_bytes) != cudaSuccess) return false;
    if (cudaMalloc(&scales_dev_, scales_bytes) != cudaSuccess) return false;
    if (cudaMemcpy(qweight_dev_, qweight_host_.data(), qweight_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (cudaMemcpy(qzeros_dev_, qzeros_host_.data(), qzeros_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    if (cudaMemcpy(scales_dev_, scales_host_.data(), scales_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    return true;
  }

  void releaseDevice() noexcept {
    if (qweight_dev_ != nullptr) {
      cudaFree(qweight_dev_);
      qweight_dev_ = nullptr;
    }
    if (qzeros_dev_ != nullptr) {
      cudaFree(qzeros_dev_);
      qzeros_dev_ = nullptr;
    }
    if (scales_dev_ != nullptr) {
      cudaFree(scales_dev_);
      scales_dev_ = nullptr;
    }
  }

  std::string name_;
  std::string namespace_;
  int in_features_{0};
  int out_features_{0};
  int group_size_{128};
  std::vector<std::int32_t> qweight_host_;
  std::vector<std::int32_t> qzeros_host_;
  std::vector<half> scales_host_;
  void* qweight_dev_{nullptr};
  void* qzeros_dev_{nullptr};
  void* scales_dev_{nullptr};
  bool debug_printed_{false};
};

class AWQLinearPluginCreator final : public IPluginCreator {
 public:
  AWQLinearPluginCreator() {
    fields_.emplace_back(PluginField{"qweight", nullptr, PluginFieldType::kINT32, 0});
    fields_.emplace_back(PluginField{"qzeros", nullptr, PluginFieldType::kINT32, 0});
    fields_.emplace_back(PluginField{"scales", nullptr, PluginFieldType::kINT16, 0});
    fields_.emplace_back(PluginField{"in_features", nullptr, PluginFieldType::kINT32, 1});
    fields_.emplace_back(PluginField{"out_features", nullptr, PluginFieldType::kINT32, 1});
    fields_.emplace_back(PluginField{"group_size", nullptr, PluginFieldType::kINT32, 1});
    fc_.nbFields = static_cast<int32_t>(fields_.size());
    fc_.fields = fields_.data();
  }

  char const* getPluginName() const noexcept override { return kPluginName; }
  char const* getPluginVersion() const noexcept override { return kPluginVersion; }
  PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }

  IPluginV2* createPlugin(char const* name, PluginFieldCollection const* fc) noexcept override {
    int in_features = 0;
    int out_features = 0;
    int group_size = 128;
    std::vector<std::int32_t> qweight;
    std::vector<std::int32_t> qzeros;
    std::vector<half> scales;
    for (int i = 0; fc != nullptr && i < fc->nbFields; ++i) {
      PluginField const& f = fc->fields[i];
      if (std::strcmp(f.name, "qweight") == 0) {
        auto* p = static_cast<const std::int32_t*>(f.data);
        qweight.assign(p, p + f.length);
      } else if (std::strcmp(f.name, "qzeros") == 0) {
        auto* p = static_cast<const std::int32_t*>(f.data);
        qzeros.assign(p, p + f.length);
      } else if (std::strcmp(f.name, "scales") == 0) {
        auto* p = static_cast<const std::int16_t*>(f.data);
        scales.resize(f.length);
        for (int32_t j = 0; j < f.length; ++j) {
          std::uint16_t bits = static_cast<std::uint16_t>(p[j]);
          std::memcpy(&scales[j], &bits, sizeof(bits));
        }
      } else if (std::strcmp(f.name, "in_features") == 0) {
        in_features = *static_cast<const std::int32_t*>(f.data);
      } else if (std::strcmp(f.name, "out_features") == 0) {
        out_features = *static_cast<const std::int32_t*>(f.data);
      } else if (std::strcmp(f.name, "group_size") == 0) {
        group_size = *static_cast<const std::int32_t*>(f.data);
      }
    }
    if (std::getenv("QWEN_PLUGIN_DEBUG") != nullptr) {
      std::fprintf(stderr,
          "[AWQLinearPluginCreator] in=%d out=%d group=%d qweight=%zu qzeros=%zu scales=%zu q0=%d z0=%d s0_bits=0x%04x\n",
          in_features,
          out_features,
          group_size,
          qweight.size(),
          qzeros.size(),
          scales.size(),
          qweight.empty() ? 0 : qweight[0],
          qzeros.empty() ? 0 : qzeros[0],
          scales.empty() ? 0 : static_cast<unsigned>(*reinterpret_cast<std::uint16_t const*>(&scales[0])));
    }
    if (in_features <= 0 || out_features <= 0 || qweight.empty() || qzeros.empty() || scales.empty()) {
      return nullptr;
    }
    return new AWQLinearPlugin(name, in_features, out_features, group_size, std::move(qweight), std::move(qzeros), std::move(scales));
  }

  IPluginV2* deserializePlugin(char const* name, void const* serialData, std::size_t serialLength) noexcept override {
    return new AWQLinearPlugin(name, serialData, serialLength);
  }

  void setPluginNamespace(char const* pluginNamespace) noexcept override {
    namespace_ = pluginNamespace == nullptr ? "" : pluginNamespace;
  }

  char const* getPluginNamespace() const noexcept override { return namespace_.c_str(); }

 private:
  std::string namespace_;
  std::vector<PluginField> fields_;
  PluginFieldCollection fc_{};
};

}  // namespace

REGISTER_TENSORRT_PLUGIN(AWQLinearPluginCreator);
