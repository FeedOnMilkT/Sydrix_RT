#pragma once
// Tiny models that have every kind of Block between them. A new Block gets a model of its own here,
// and with it the tests that go through all of them: its scratch (test_scratch.cpp) and what it
// has the GPU do (test_command_log.cpp).
#include <string>
#include <utility>
#include <vector>

#include "support/tiny_model.hpp"

namespace sydrix::test {

// By name.
std::vector<std::pair<std::string, TinyConfig>> tiny_configs();

TinyConfig wide_tiny();
TinyConfig hybrid_tiny();
TinyConfig gated_tiny();
TinyConfig softmax_moe_tiny();
TinyConfig partial_tiny();

}  // namespace sydrix::test
