#include "sampler.h"

#include <algorithm>

int64_t Sampler::greedy(const std::vector<float>& logits) const {
  auto it = std::max_element(logits.begin(), logits.end());
  return static_cast<int64_t>(std::distance(logits.begin(), it));
}
