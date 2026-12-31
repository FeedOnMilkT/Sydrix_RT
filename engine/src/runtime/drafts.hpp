#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "runtime/execution_plan.hpp"

namespace sydrix::runtime {

// Drafts for generate(): a guess at the next tokens, which a pass runs together with the one that
// is known (ADR-025). They never change what is generated, only how long it takes. An agent writes
// much that it has read before, such as the code that it edits, so the guess is what came after the
// last tokens when they were there before.

// Tokens to guess with, and how many of the last ones were the same there.
struct Draft {
  std::array<int32_t, kMaxDraftRows - 1> tokens{};
  uint32_t count = 0;
  uint32_t match = 0;
};

// Finds the latest place before the end of the history with the same last tokens. A table of fixed
// size, in which a later place replaces an earlier one with the same hash: that costs guesses in a
// long context, and nothing else.
class DraftIndex {
 public:
  // Two tokens the same are followed by the same one in 4 of 10 places, three in 6 to 7.
  static constexpr uint32_t kMatch = 3;
  static constexpr uint32_t kLongestMatch = 32;  // more are not counted
  static constexpr uint64_t kBytes = 1ULL << 20;  // 262144 places

  // `table`: kBytes, whatever is in there.
  explicit DraftIndex(std::span<uint32_t> table) : table_(table) {}

  // What came after the last tokens of `history`, at most `most` tokens. The history is that of the
  // last call with more behind it, unless drop_after() was told otherwise.
  Draft find(std::span<const int32_t> history, uint32_t most);
  // The history has only its first `n` tokens left.
  void drop_after(size_t n);

 private:
  std::span<uint32_t> table_;  // the place of the token after three others; 0: none
  size_t indexed_ = 0;         // tokens of the history that are in the table; 0: clear it first
};

// Whether a guess pays, and how long it should be: as long as tokens come fastest with it, judged
// by how often guesses were right in this session and how long the GPU takes for a pass.
class DraftPolicy {
 public:
  DraftPolicy();

  // Tokens to guess, `most` at most, after a match of `match` tokens. `pass_seconds`: of a pass of
  // 1, 2, ... tokens, 0 = not known yet.
  [[nodiscard]] uint32_t length(uint32_t match, uint32_t most,
                                std::span<const double, kMaxDraftRows> pass_seconds) const;
  // The first `right` of `count` tokens were right.
  void learn(uint32_t match, uint32_t count, uint32_t right);
  // Nothing was guessed because length() is 0. After some of these it is tried again.
  void pass_up(uint32_t match);

 private:
  // How often the token at one place of a guess was right if those before it were.
  struct Chance {
    double right = 0.0;
    double tried = 0.0;
  };
  struct Kind {
    uint32_t from = 0;  // tokens of the match
    std::array<Chance, kMaxDraftRows - 1> chances;
  };
  static constexpr size_t kKinds = 4;
  [[nodiscard]] size_t kind_of(uint32_t match) const;
  [[nodiscard]] double chance(size_t kind, uint32_t place) const;

  std::array<Kind, kKinds> kinds_;
};

}  // namespace sydrix::runtime
