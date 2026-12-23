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
  // The first pass of the best plan for `remaining` tokens. `asleep`: the Neural Engine has to be
  // woken up for it.
  [[nodiscard]] Pass next(size_t remaining, bool asleep) const;
  // How long that plan takes.
  [[nodiscard]] double milliseconds(size_t remaining, bool asleep) const;

  // From now on plans only with these sets, by index; none = the GPU alone. For tools.
  void share_only(std::span<const uint32_t> sets);

  // Tokens of a shared pass are a multiple of this unless it is the last one: two chunks of whole
  // tiles of the GPU's matrix products.
  static constexpr uint32_t kStep = 64;

 private:
  struct Set {
    uint32_t most = 0;  // tokens of a pass
    std::vector<format::PassTime> times;
    bool allowed = true;
  };
  struct Plan {
    double ms = 0.0;
    Pass first;
  };
  [[nodiscard]] double alone(size_t tokens) const;
  [[nodiscard]] Plan best(size_t remaining, bool asleep, uint32_t passes) const;

  std::vector<format::PassTime> alone_;
  double wake_ms_ = 0.0;
  std::vector<Set> sets_;
};

}  // namespace sydrix::runtime
