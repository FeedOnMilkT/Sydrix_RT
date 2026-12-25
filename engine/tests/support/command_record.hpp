#pragma once
// What passes of a tiny model have the GPU do, compared with the record of it in
// engine/tests/commands/. The results of a model do not show when a change for another one takes
// away what makes it fast; its record does.
#include <functional>
#include <string>

#include "runtime/runtime.hpp"

namespace sydrix::test {

class CommandRecord {
 public:
  // `name`: of the file, without its suffix.
  CommandRecord(runtime::Runtime& runtime, std::string name)
      : runtime_(runtime), name_(std::move(name)) {}

  // Runs `pass` and adds what it encodes under `title`.
  void add(const std::string& title, const std::function<void()>& pass);
  // Fails the running test if the record is another one, and shows where. With
  // SYDRIX_UPDATE_COMMANDS=1 the file is written instead. Pipelines of another GPU have other
  // limits, so the records count on the chip that they were made on only.
  void check() const;

 private:
  runtime::Runtime& runtime_;
  std::string name_;
  std::string text_;
};

}  // namespace sydrix::test
