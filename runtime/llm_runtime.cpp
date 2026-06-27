#include "llm_runtime.h"

#include "kv_cache_manager.h"
#include "streamer.h"

#include <iostream>

int LLMRuntime::generate(const RuntimeOptions& options) {
  KVCacheManager cache(/*layers=*/28, /*batch=*/1, /*kv_heads=*/2, /*max_seq_len=*/1024, /*head_dim=*/128);
  if (!cache.allocate()) {
    std::cerr << "[runtime] failed to allocate KV Cache" << std::endl;
    return 2;
  }

  // This executable is currently a runtime scaffold. It proves CLI parsing,
  // CUDA allocation, and streaming wiring while the full TensorRT engines are
  // being built by engine/build_*_engine.py.
  Streamer streamer;
  streamer.write("[runtime] prompt accepted: ");
  streamer.write(options.prompt);
  streamer.write("\n[runtime] KV cache bytes per tensor: ");
  streamer.write(std::to_string(cache.bytes_per_cache()));
  streamer.write("\n[runtime] TensorRT generation path pending real plan build.");
  streamer.finish();
  return 0;
}
