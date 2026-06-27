#pragma once

#include <string>

class Streamer {
 public:
  void write(const std::string& text) const;
  void finish() const;
};
