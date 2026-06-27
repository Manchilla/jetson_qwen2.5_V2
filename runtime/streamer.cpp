#include "streamer.h"

#include <iostream>

void Streamer::write(const std::string& text) const {
  std::cout << text << std::flush;
}

void Streamer::finish() const {
  std::cout << std::endl;
}
