#pragma once

#include <cstdint>
#include <vector>

class Sampler {
 public:
  int64_t greedy(const std::vector<float>& logits) const;
};
