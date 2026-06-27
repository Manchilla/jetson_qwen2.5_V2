#include "qwen_plugin_kernels.h"

#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <NvInferRuntimePlugin.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstring>
#include <string>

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

constexpr char kPluginName[] = "RoPEKVCacheUpdatePlugin";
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

class RoPEKVCacheUpdatePlugin final : public IPluginV2DynamicExt {
 public:
  RoPEKVCacheUpdatePlugin(
      std::string name, int q_heads, int kv_heads, int head_dim, int max_seq_len, int past_len, float rope_theta)
      : name_(std::move(name)),
        q_heads_(q_heads),
        kv_heads_(kv_heads),
        head_dim_(head_dim),
        max_seq_len_(max_seq_len),
        past_len_(past_len),
        rope_theta_(rope_theta) {}

  RoPEKVCacheUpdatePlugin(std::string name, void const* data, std::size_t length) : name_(std::move(name)) {
    (void) length;
    const char* ptr = static_cast<const char*>(data);
    read_bytes(ptr, q_heads_);
    read_bytes(ptr, kv_heads_);
    read_bytes(ptr, head_dim_);
    read_bytes(ptr, max_seq_len_);
    read_bytes(ptr, past_len_);
    read_bytes(ptr, rope_theta_);
  }

  int32_t getNbOutputs() const noexcept override { return 1; }

  DimsExprs getOutputDimensions(
      int32_t outputIndex, DimsExprs const* inputs, int32_t nbInputs, IExprBuilder& exprBuilder) noexcept override {
    (void) exprBuilder;
    if (outputIndex != 0 || nbInputs != 5) {
      return DimsExprs{};
    }
    return inputs[0];
  }

  bool supportsFormatCombination(
      int32_t pos, PluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override {
    if (nbInputs != 5 || nbOutputs != 1 || pos < 0 || pos > 5) {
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
    std::size_t q_bytes = static_cast<std::size_t>(q_heads_) * head_dim_ * sizeof(half);
    std::size_t k_bytes = static_cast<std::size_t>(kv_heads_) * head_dim_ * sizeof(half);
    return q_bytes + k_bytes;
  }

  int32_t enqueue(
      PluginTensorDesc const* inputDesc,
      PluginTensorDesc const* outputDesc,
      void const* const* inputs,
      void* const* outputs,
      void* workspace,
      cudaStream_t stream) noexcept override {
    (void) inputDesc;
    (void) outputDesc;
    std::size_t q_elems = static_cast<std::size_t>(q_heads_) * head_dim_;
    std::size_t k_elems = static_cast<std::size_t>(kv_heads_) * head_dim_;
    half* q_tmp = static_cast<half*>(workspace);
    half* k_tmp = q_tmp + q_elems;
    cudaError_t status = cudaMemcpyAsync(q_tmp, inputs[0], q_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream);
    if (status != cudaSuccess) {
      return 1;
    }
    status = cudaMemcpyAsync(k_tmp, inputs[1], k_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream);
    if (status != cudaSuccess) {
      return 1;
    }
    status = qwen_rope_kv_cache_update_fp16(
        q_tmp,
        k_tmp,
        static_cast<const half*>(inputs[2]),
        const_cast<half*>(static_cast<const half*>(inputs[3])),
        const_cast<half*>(static_cast<const half*>(inputs[4])),
        q_heads_,
        kv_heads_,
        1,
        head_dim_,
        max_seq_len_,
        past_len_,
        rope_theta_,
        stream);
    if (status != cudaSuccess) {
      return 1;
    }
    status = cudaMemcpyAsync(outputs[0], q_tmp, q_elems * sizeof(half), cudaMemcpyDeviceToDevice, stream);
    return status == cudaSuccess ? 0 : 1;
  }

  DataType getOutputDataType(int32_t index, DataType const* inputTypes, int32_t nbInputs) const noexcept override {
    (void) index;
    (void) inputTypes;
    (void) nbInputs;
    return DataType::kHALF;
  }

  IPluginV2DynamicExt* clone() const noexcept override {
    auto* p = new RoPEKVCacheUpdatePlugin(name_, q_heads_, kv_heads_, head_dim_, max_seq_len_, past_len_, rope_theta_);
    p->namespace_ = namespace_;
    return p;
  }

  int32_t initialize() noexcept override { return 0; }
  void terminate() noexcept override {}

  std::size_t getSerializationSize() const noexcept override { return 5 * sizeof(int) + sizeof(float); }

  void serialize(void* buffer) const noexcept override {
    char* ptr = static_cast<char*>(buffer);
    write_bytes(ptr, q_heads_);
    write_bytes(ptr, kv_heads_);
    write_bytes(ptr, head_dim_);
    write_bytes(ptr, max_seq_len_);
    write_bytes(ptr, past_len_);
    write_bytes(ptr, rope_theta_);
  }

  void destroy() noexcept override { delete this; }
  char const* getPluginType() const noexcept override { return kPluginName; }
  char const* getPluginVersion() const noexcept override { return kPluginVersion; }

  void setPluginNamespace(char const* pluginNamespace) noexcept override {
    namespace_ = pluginNamespace == nullptr ? "" : pluginNamespace;
  }

  char const* getPluginNamespace() const noexcept override { return namespace_.c_str(); }

 private:
  std::string name_;
  std::string namespace_;
  int q_heads_{0};
  int kv_heads_{0};
  int head_dim_{0};
  int max_seq_len_{0};
  int past_len_{0};
  float rope_theta_{1000000.0f};
};

class RoPEKVCacheUpdatePluginCreator final : public IPluginCreator {
 public:
  RoPEKVCacheUpdatePluginCreator() {
    fields_[0] = PluginField{"q_heads", nullptr, PluginFieldType::kINT32, 1};
    fields_[1] = PluginField{"kv_heads", nullptr, PluginFieldType::kINT32, 1};
    fields_[2] = PluginField{"head_dim", nullptr, PluginFieldType::kINT32, 1};
    fields_[3] = PluginField{"max_seq_len", nullptr, PluginFieldType::kINT32, 1};
    fields_[4] = PluginField{"past_len", nullptr, PluginFieldType::kINT32, 1};
    fields_[5] = PluginField{"rope_theta", nullptr, PluginFieldType::kFLOAT32, 1};
    fc_.nbFields = 6;
    fc_.fields = fields_;
  }

  char const* getPluginName() const noexcept override { return kPluginName; }
  char const* getPluginVersion() const noexcept override { return kPluginVersion; }
  PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }

  IPluginV2* createPlugin(char const* name, PluginFieldCollection const* fc) noexcept override {
    int q_heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int max_seq_len = 0;
    int past_len = 0;
    float rope_theta = 1000000.0f;
    for (int i = 0; fc != nullptr && i < fc->nbFields; ++i) {
      PluginField const& f = fc->fields[i];
      if (std::strcmp(f.name, "q_heads") == 0) q_heads = *static_cast<const int*>(f.data);
      else if (std::strcmp(f.name, "kv_heads") == 0) kv_heads = *static_cast<const int*>(f.data);
      else if (std::strcmp(f.name, "head_dim") == 0) head_dim = *static_cast<const int*>(f.data);
      else if (std::strcmp(f.name, "max_seq_len") == 0) max_seq_len = *static_cast<const int*>(f.data);
      else if (std::strcmp(f.name, "past_len") == 0) past_len = *static_cast<const int*>(f.data);
      else if (std::strcmp(f.name, "rope_theta") == 0) rope_theta = *static_cast<const float*>(f.data);
    }
    if (q_heads <= 0 || kv_heads <= 0 || head_dim <= 0 || max_seq_len <= 0 || past_len < 0) {
      return nullptr;
    }
    return new RoPEKVCacheUpdatePlugin(name, q_heads, kv_heads, head_dim, max_seq_len, past_len, rope_theta);
  }

  IPluginV2* deserializePlugin(char const* name, void const* serialData, std::size_t serialLength) noexcept override {
    return new RoPEKVCacheUpdatePlugin(name, serialData, serialLength);
  }

  void setPluginNamespace(char const* pluginNamespace) noexcept override {
    namespace_ = pluginNamespace == nullptr ? "" : pluginNamespace;
  }

  char const* getPluginNamespace() const noexcept override { return namespace_.c_str(); }

 private:
  std::string namespace_;
  PluginField fields_[6]{};
  PluginFieldCollection fc_{};
};

}  // namespace

REGISTER_TENSORRT_PLUGIN(RoPEKVCacheUpdatePluginCreator);
