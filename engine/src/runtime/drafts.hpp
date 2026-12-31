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
  bool head = false;  // the GPU guesses them with the model's draft head, so they are not here yet
};

// Finds the latest place before the end of the history with the same last tokens. A table of fixed
// size, in which a later place replaces an earlier one with the same hash: that costs guesses in a
// long context, and nothing else.
class DraftIndex {
 public:
  // Two tokens the same are followed by the same one in 4 of 10 places, three in 6 to 7.
  static constexpr uint32_t kMatch = 3;
  static constexpr uint32_t kLongestMatch = 32;   // more are not counted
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

// Whether a guess pays, where from, and how long it should be: as long as tokens come fastest with
// it, judged by how often guesses were right in this session and how long the GPU takes for a pass.
class DraftPolicy {
 public:
  DraftPolicy();

  // How long the GPU takes for a pass of 1, 2, ... tokens, in seconds; 0 = not known yet.
  using PassSeconds = std::array<double, kMaxDraftRows>;
  // Cuts `found`, what the DraftIndex has, to the length that pays, or has the draft head guess at
  // most `most` tokens if that pays more. `with_head`: the times with the head's part, null if it
  // cannot guess here. After some calls that end with no guess it is tried again.
  [[nodiscard]] Draft choose(const Draft& found, uint32_t most, const PassSeconds& plain,
                             const PassSeconds* with_head);
  // The first `right` tokens of the draft were right.
  void learn(const Draft& draft, uint32_t right);

 private:
  // How often the token at one place of a guess was right if those before it were.
  struct Chance {
    double right = 0.0;
    double tried = 0.0;
  };
  using Chances = std::array<Chance, kMaxDraftRows - 1>;
  // Drafts are judged by the length of the match, and those of the head on their own.
  static constexpr size_t kMatches = 4;
  static constexpr size_t kHead = kMatches;
  struct Length {
    uint32_t count = 0;
    double speed = 1.0;  // tokens in the time of a pass of one
  };
  // `cost`: of passes of 1, 2, ... tokens, in those of one.
  [[nodiscard]] Length best(size_t kind, uint32_t most, const PassSeconds& cost) const;
  [[nodiscard]] static size_t kind_of(const Draft& draft);
  [[nodiscard]] double chance(size_t kind, uint32_t place) const;
  void fade(size_t kind);

  std::array<Chances, kMatches + 1> kinds_;
};

}  // namespace sydrix::runtime
