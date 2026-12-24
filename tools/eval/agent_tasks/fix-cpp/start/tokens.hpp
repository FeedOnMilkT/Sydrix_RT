#pragma once

#include <string>
#include <string_view>

// Splits a line at `separator`. A separator inside double quotes does not count, and the quotes
// are not part of the result. An empty line has one empty field.
class Splitter {
 public:
  explicit Splitter(char separator) : separator_(separator) {}
  std::vector<std::string> split(std::string_view line);

 private:
  char separator_;
};
