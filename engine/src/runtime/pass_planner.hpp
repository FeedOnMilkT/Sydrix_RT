#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "format/ane_products.hpp"

namespace sydrix::runtime {

// Splits a prefill into passes and says which of them to share with the Neural Engine, so that the
// whole takes the least time by the calibration's measurements (ADR-014 ⑧). Plain arithmetic.
class PassPlanner {
 public:
  explicit PassPlanner(const format::AneProducts& measured);

  struct Pass {
    uint32_t tokens = 0;
    std::optional<uint32_t> set;  // none: the GPU alone, for all that is left
  };
  // The first pass of the best plan for `remaining` tokens behind `context` others. `asleep`: the
  // Neural Engine has to be woken up for it.
  [[nodiscard]] Pass next(size_t remaining, size_t context, bool asleep) const;
  // How long that plan takes.
  [[nodiscard]] double milliseconds(size_t remaining, size_t context, bool asleep) const;

  // From now on plans only with these sets, by index; none = the GPU alone. `always`: shares every
  // pass that they can take, however long that takes. For tools.
  void share_only(std::span<const uint32_t> sets, bool always = false);

  // Tokens of a shared pass are a multiple of this unless it is the last one: two chunks of whole
  // tiles of the GPU's matrix products.
  static constexpr uint32_t kStep = 64;

 private:
  struct Times {
    std::vector<format::PassTime> at_start;
    double context_ms = 0.0;
    [[nodiscard]] double of(size_t tokens, size_t context) const;
  };
  struct Set {
    uint32_t most = 0;  // tokens of a pass
    Times times;
    bool allowed = true;
  };
  struct Plan {
    double ms = 0.0;
    Pass first;
  };
  [[nodiscard]] Plan best(size_t remaining, size_t context, bool asleep, uint32_t passes) const;

  Times alone_;
  double wake_ms_ = 0.0;
  std::vector<Set> sets_;
  bool always_ = false;
};

}  // namespace sydrix::runtime
