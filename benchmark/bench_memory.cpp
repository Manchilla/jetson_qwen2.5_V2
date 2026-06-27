#include "kv_cache_manager.h"

#include <iostream>

int main() {
  KVCacheManager cache(/*layers=*/28, /*batch=*/1, /*kv_heads=*/2, /*max_seq_len=*/1024, /*head_dim=*/128);
  std::cout << "kv_cache_bytes_per_tensor=" << cache.bytes_per_cache() << std::endl;
  std::cout << "kv_cache_total_bytes=" << cache.bytes_per_cache() * 2 << std::endl;
  bool ok = cache.allocate();
  std::cout << "cuda_allocation_ok=" << (ok ? "true" : "false") << std::endl;
  return ok ? 0 : 2;
}
