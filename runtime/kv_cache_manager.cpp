#include "kv_cache_manager.h"

#include <cuda_fp16.h>

KVCacheManager::KVCacheManager(int layers, int batch, int kv_heads, int max_seq_len, int head_dim)
    : layers_(layers), batch_(batch), kv_heads_(kv_heads), max_seq_len_(max_seq_len), head_dim_(head_dim) {}

KVCacheManager::~KVCacheManager() {
  release();
}

std::size_t KVCacheManager::bytes_per_cache() const {
  return static_cast<std::size_t>(layers_) * batch_ * kv_heads_ * max_seq_len_ * head_dim_ * sizeof(half);
}

std::size_t KVCacheManager::bytes_per_layer() const {
  return static_cast<std::size_t>(batch_) * kv_heads_ * max_seq_len_ * head_dim_ * sizeof(half);
}

void* KVCacheManager::layer_k_cache(int layer_idx) const {
  return static_cast<char*>(k_cache_) + static_cast<std::size_t>(layer_idx) * bytes_per_layer();
}

void* KVCacheManager::layer_v_cache(int layer_idx) const {
  return static_cast<char*>(v_cache_) + static_cast<std::size_t>(layer_idx) * bytes_per_layer();
}

bool KVCacheManager::allocate() {
  release();
  current_len_ = 0;
  auto bytes = bytes_per_cache();
  // Runtime owns KV Cache lifetime. TensorRT plugins receive raw pointers but
  // do not allocate or free the cache themselves.
  return cudaMalloc(&k_cache_, bytes) == cudaSuccess && cudaMalloc(&v_cache_, bytes) == cudaSuccess;
}

void KVCacheManager::release() {
  if (k_cache_ != nullptr) {
    cudaFree(k_cache_);
    k_cache_ = nullptr;
  }
  if (v_cache_ != nullptr) {
    cudaFree(v_cache_);
    v_cache_ = nullptr;
  }
}
