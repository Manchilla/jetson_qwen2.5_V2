#include "llm_runtime.h"

#include "kv_cache_manager.h"
#include "sampler.h"
#include "streamer.h"
#include "trt_engine_runner.h"

#if QWEN_TRT_RUNTIME
#include <NvInfer.h>
#endif
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if QWEN_TRT_RUNTIME
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if !QWEN_TRT_RUNTIME

int LLMRuntime::generate(const RuntimeOptions& options) {
  (void) options;
  KVCacheManager cache(/*layers=*/28, /*batch=*/1, /*kv_heads=*/2, /*max_seq_len=*/1024, /*head_dim=*/128);
  if (!cache.allocate()) {
    std::cerr << "[runtime] failed to allocate KV Cache" << std::endl;
    return 2;
  }
  Streamer streamer;
  streamer.write("[runtime] TensorRT C++ runtime support is not compiled in this build.");
  streamer.write("\n[runtime] KV cache bytes per tensor: ");
  streamer.write(std::to_string(cache.bytes_per_cache()));
  streamer.finish();
  return 2;
}

#else

namespace {

struct RuntimeConfig {
  int max_seq_len{1024};
  int max_new_tokens{16};
  int batch_size{1};
  int layers{28};
  int kv_heads{2};
  int head_dim{128};
  int pad_token_id{151643};
  std::filesystem::path root;
  std::filesystem::path plugin_library;
  std::filesystem::path prefill_engine_path;
  std::filesystem::path decode_engine_path;
  std::vector<std::int64_t> eos_token_ids{151645, 151643};
};

struct DeviceBuffer {
  void* ptr{nullptr};
  std::size_t bytes{0};

  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t nbytes) { allocate(nbytes); }
  ~DeviceBuffer() { release(); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  bool allocate(std::size_t nbytes) {
    release();
    bytes = nbytes;
    return cudaMalloc(&ptr, bytes) == cudaSuccess;
  }

  void release() {
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
    }
    bytes = 0;
  }
};

std::string read_text(const std::filesystem::path& path) {
  std::ifstream f(path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::filesystem::path resolve_path(const std::filesystem::path& root, const std::string& value) {
  std::filesystem::path p(value);
  return p.is_absolute() ? p : root / p;
}

std::string extract_string(const std::string& text, const std::string& key, const std::string& fallback) {
  std::string needle = "\"" + key + "\"";
  auto pos = text.find(needle);
  if (pos == std::string::npos) {
    return fallback;
  }
  pos = text.find(':', pos);
  pos = text.find('"', pos);
  if (pos == std::string::npos) {
    return fallback;
  }
  auto end = text.find('"', pos + 1);
  if (end == std::string::npos) {
    return fallback;
  }
  return text.substr(pos + 1, end - pos - 1);
}

int extract_int(const std::string& text, const std::string& key, int fallback) {
  std::string needle = "\"" + key + "\"";
  auto pos = text.find(needle);
  if (pos == std::string::npos) {
    return fallback;
  }
  pos = text.find(':', pos);
  if (pos == std::string::npos) {
    return fallback;
  }
  ++pos;
  while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) {
    ++pos;
  }
  auto end = pos;
  while (end < text.size() && (std::isdigit(static_cast<unsigned char>(text[end])) || text[end] == '-')) {
    ++end;
  }
  if (end == pos) {
    return fallback;
  }
  return std::stoi(text.substr(pos, end - pos));
}

RuntimeConfig load_config(const std::string& config_path) {
  RuntimeConfig cfg;
  std::filesystem::path path(config_path);
  if (!path.is_absolute()) {
    path = std::filesystem::current_path() / path;
  }
  cfg.root = path.parent_path().filename() == "configs" ? path.parent_path().parent_path() : path.parent_path();
  std::string text = read_text(path);
  cfg.max_seq_len = extract_int(text, "max_seq_len", cfg.max_seq_len);
  cfg.max_new_tokens = extract_int(text, "max_new_tokens", cfg.max_new_tokens);
  cfg.batch_size = extract_int(text, "batch_size", cfg.batch_size);
  cfg.pad_token_id = extract_int(text, "pad_token_id", cfg.pad_token_id);
  cfg.plugin_library = resolve_path(cfg.root, extract_string(text, "plugin_library", "build/plugins/libqwen_trt_plugins.so"));
  cfg.prefill_engine_path = resolve_path(cfg.root, extract_string(text, "prefill_engine_path", "plans/qwen2_5_1_5b_awq_prefill.plan"));
  cfg.decode_engine_path = resolve_path(cfg.root, extract_string(text, "decode_engine_path", "plans/qwen2_5_1_5b_awq_decode.plan"));
  return cfg;
}

std::size_t dtype_size(nvinfer1::DataType dtype) {
  switch (dtype) {
    case nvinfer1::DataType::kFLOAT:
      return 4;
    case nvinfer1::DataType::kHALF:
      return 2;
    case nvinfer1::DataType::kINT32:
      return 4;
    default:
      return 0;
  }
}

bool bind_cache(TensorRTEngineRunner& runner, KVCacheManager& cache, int layers) {
  for (int layer = 0; layer < layers; ++layer) {
    std::string k_name = "layer" + std::to_string(layer) + "_k_cache";
    std::string v_name = "layer" + std::to_string(layer) + "_v_cache";
    if (!runner.set_tensor_address(k_name, cache.layer_k_cache(layer)) ||
        !runner.set_tensor_address(v_name, cache.layer_v_cache(layer))) {
      std::cerr << "[runtime] failed to bind KV cache for layer " << layer << std::endl;
      return false;
    }
  }
  return true;
}

std::vector<float> copy_logits_to_host(TensorRTEngineRunner& runner, const std::string& output_name, DeviceBuffer& output) {
  std::size_t n = runner.tensor_volume(output_name);
  auto dtype = runner.tensor_dtype(output_name);
  std::vector<float> logits(n, 0.0f);
  if (dtype == nvinfer1::DataType::kFLOAT) {
    cudaMemcpy(logits.data(), output.ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
  } else if (dtype == nvinfer1::DataType::kHALF) {
    std::vector<half> tmp(n);
    cudaMemcpy(tmp.data(), output.ptr, n * sizeof(half), cudaMemcpyDeviceToHost);
    for (std::size_t i = 0; i < n; ++i) {
      logits[i] = __half2float(tmp[i]);
    }
  }
  return logits;
}

bool contains_token(const std::vector<std::int64_t>& ids, std::int64_t token) {
  return std::find(ids.begin(), ids.end(), token) != ids.end();
}

bool contains_name(const std::vector<std::string>& names, const std::string& name) {
  return std::find(names.begin(), names.end(), name) != names.end();
}

int seq_len_from_input(TensorRTEngineRunner& runner) {
  auto dims = runner.tensor_shape("input_ids");
  if (dims.nbDims != 2) {
    return 0;
  }
  return dims.d[1];
}

}  // namespace

int LLMRuntime::generate(const RuntimeOptions& options) {
  RuntimeConfig cfg = load_config(options.runtime_config);
  int max_new_tokens = options.max_new_tokens > 0 ? options.max_new_tokens : cfg.max_new_tokens;
  if (cfg.batch_size != 1) {
    std::cerr << "[runtime] only batch=1 is supported" << std::endl;
    return 2;
  }
  if (options.input_ids.empty()) {
    std::cerr << "[runtime] tokenizer is not linked in this C++ runtime yet; pass --input-ids with comma-separated token ids" << std::endl;
    return 2;
  }
  void* plugin_handle = dlopen(cfg.plugin_library.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (plugin_handle == nullptr) {
    std::cerr << "[runtime] failed to load plugin library: " << cfg.plugin_library << " error=" << dlerror() << std::endl;
    return 2;
  }

  TensorRTEngineRunner prefill(cfg.prefill_engine_path.string());
  TensorRTEngineRunner decode(cfg.decode_engine_path.string());
  if (!prefill.load() || !decode.load()) {
    return 2;
  }

  int prefill_seq_len = seq_len_from_input(prefill);
  int decode_seq_len = seq_len_from_input(decode);
  if (prefill_seq_len <= 0 || decode_seq_len != 1) {
    std::cerr << "[runtime] unexpected engine shapes: prefill_seq_len=" << prefill_seq_len
              << " decode_seq_len=" << decode_seq_len << std::endl;
    return 2;
  }
  int prompt_len = static_cast<int>(options.input_ids.size());
  if (prompt_len > prefill_seq_len) {
    std::cerr << "[runtime] fixed-shape prefill engine accepts at most " << prefill_seq_len
              << " input token ids; got " << prompt_len << std::endl;
    return 2;
  }
  if (prompt_len + max_new_tokens > cfg.max_seq_len) {
    std::cerr << "[runtime] requested context would exceed max_seq_len=" << cfg.max_seq_len
              << ": prompt_len=" << prompt_len << " max_new_tokens=" << max_new_tokens << std::endl;
    return 2;
  }

  KVCacheManager cache(cfg.layers, cfg.batch_size, cfg.kv_heads, cfg.max_seq_len, cfg.head_dim);
  if (!cache.allocate()) {
    std::cerr << "[runtime] failed to allocate KV Cache" << std::endl;
    return 2;
  }

  cudaStream_t stream{};
  cudaStreamCreate(&stream);

  std::vector<std::int32_t> padded_input(static_cast<std::size_t>(prefill_seq_len), static_cast<std::int32_t>(cfg.pad_token_id));
  std::copy(options.input_ids.begin(), options.input_ids.end(), padded_input.begin());
  DeviceBuffer prefill_input(static_cast<std::size_t>(prefill_seq_len) * sizeof(std::int32_t));
  cudaMemcpy(prefill_input.ptr, padded_input.data(), prefill_input.bytes, cudaMemcpyHostToDevice);
  std::int32_t last_token_index_host = static_cast<std::int32_t>(prompt_len - 1);
  DeviceBuffer last_token_index(sizeof(std::int32_t));
  cudaMemcpy(last_token_index.ptr, &last_token_index_host, sizeof(last_token_index_host), cudaMemcpyHostToDevice);
  std::string prefill_output_name = prefill.output_names().at(0);
  DeviceBuffer prefill_output(prefill.tensor_volume(prefill_output_name) * dtype_size(prefill.tensor_dtype(prefill_output_name)));
  bool prefill_bound = prefill.set_tensor_address("input_ids", prefill_input.ptr) &&
      prefill.set_tensor_address(prefill_output_name, prefill_output.ptr) &&
      bind_cache(prefill, cache, cfg.layers);
  if (contains_name(prefill.input_names(), "last_token_index")) {
    prefill_bound = prefill_bound && prefill.set_tensor_address("last_token_index", last_token_index.ptr);
  }
  if (!prefill_bound) {
    std::cerr << "[runtime] failed to bind prefill tensors" << std::endl;
    cudaStreamDestroy(stream);
    return 2;
  }
  if (!prefill.execute(stream)) {
    std::cerr << "[runtime] prefill enqueue failed" << std::endl;
    cudaStreamDestroy(stream);
    return 2;
  }
  cudaStreamSynchronize(stream);
  cache.set_current_len(prompt_len);

  Sampler sampler;
  Streamer streamer;
  auto logits = copy_logits_to_host(prefill, prefill_output_name, prefill_output);
  std::int64_t next_token = sampler.greedy(logits);
  streamer.write("[runtime] generated token ids:");
  streamer.write(" " + std::to_string(next_token));
  if (contains_token(cfg.eos_token_ids, next_token) || max_new_tokens <= 1) {
    streamer.finish();
    cudaStreamDestroy(stream);
    return 0;
  }

  DeviceBuffer decode_input(sizeof(std::int32_t));
  DeviceBuffer past_len_input(sizeof(std::int32_t));
  std::string decode_output_name = decode.output_names().at(0);
  DeviceBuffer decode_output(decode.tensor_volume(decode_output_name) * dtype_size(decode.tensor_dtype(decode_output_name)));
  if (!decode.set_tensor_address("input_ids", decode_input.ptr) ||
      !decode.set_tensor_address("past_len", past_len_input.ptr) ||
      !decode.set_tensor_address(decode_output_name, decode_output.ptr) ||
      !bind_cache(decode, cache, cfg.layers)) {
    std::cerr << "[runtime] failed to bind decode tensors" << std::endl;
    cudaStreamDestroy(stream);
    return 2;
  }

  for (int generated = 1; generated < max_new_tokens; ++generated) {
    std::int32_t token_i32 = static_cast<std::int32_t>(next_token);
    std::int32_t past_i32 = static_cast<std::int32_t>(cache.current_len());
    cudaMemcpy(decode_input.ptr, &token_i32, sizeof(token_i32), cudaMemcpyHostToDevice);
    cudaMemcpy(past_len_input.ptr, &past_i32, sizeof(past_i32), cudaMemcpyHostToDevice);
    if (!decode.execute(stream)) {
      std::cerr << "[runtime] decode enqueue failed at step " << generated << std::endl;
      cudaStreamDestroy(stream);
      return 2;
    }
    cudaStreamSynchronize(stream);
    cache.advance(1);
    logits = copy_logits_to_host(decode, decode_output_name, decode_output);
    next_token = sampler.greedy(logits);
    streamer.write(" " + std::to_string(next_token));
    if (contains_token(cfg.eos_token_ids, next_token)) {
      break;
    }
  }
  streamer.finish();
  cudaStreamDestroy(stream);
  (void) plugin_handle;
  return 0;
}

#endif
