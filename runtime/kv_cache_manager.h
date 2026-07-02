#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

class KVCacheManager {
 public:
  KVCacheManager(int layers, int batch, int kv_heads, int max_seq_len, int head_dim);
  ~KVCacheManager();

  KVCacheManager(const KVCacheManager&) = delete;
  KVCacheManager& operator=(const KVCacheManager&) = delete;

  bool allocate();
  void release();

  void* k_cache() const { return k_cache_; }
  void* v_cache() const { return v_cache_; }
  void* layer_k_cache(int layer_idx) const;
  void* layer_v_cache(int layer_idx) const;
  int current_len() const { return current_len_; }
  int past_len() const { return current_len_; }
  void set_current_len(int value) { current_len_ = value; }
  void advance(int tokens) { current_len_ += tokens; }
  std::size_t bytes_per_cache() const;
  std::size_t bytes_per_layer() const;

 private:
  int layers_;
  int batch_;
  int kv_heads_;
  int max_seq_len_;
  int head_dim_;
  int current_len_{0};
  void* k_cache_{nullptr};
  void* v_cache_{nullptr};
};
