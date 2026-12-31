#include "runtime/drafts.hpp"

#include <algorithm>

namespace sydrix::runtime {

namespace {

// What a session knows at its start: how often guesses were right in recorded replies of an agent,
// for the first and the second token. By the length of the match, then those of the draft head.
struct Prior {
  uint32_t match;
  std::array<double, kMaxDraftRows - 1> chances;
};
constexpr std::array<Prior, 5> kPriors = {{{DraftIndex::kMatch, {0.62, 0.70}},
                                           {5, {0.73, 0.81}},
                                           {8, {0.82, 0.88}},
                                           {16, {0.93, 0.94}},
                                           {0, {0.86, 0.82}}}};
constexpr double kPriorWeight = 24.0;  // as if it had been tried so many times
constexpr double kFade = 0.98;         // of what was learned, with every guess
// What a pass with a guess takes besides its time on the GPU, in passes of one token: no other pass
// is in flight, and the recurrent state often has to be brought back. 1 of 17 ms for Qwen3.5-4B.
constexpr double kOverhead = 0.06;
// Passes of 2 and 3 tokens in those of one, until there has been one.
constexpr std::array<double, kMaxDraftRows> kRowsCost = {1.0, 1.25, 1.5};
// Of a guess of the draft head, the same. Its layer is one of 32, and half of the vocabulary's
// matrix is read for every guess.
constexpr double kHeadCost = 0.13;

size_t place_of(const int32_t* t, size_t places) {
  static_assert(DraftIndex::kMatch == 3);
  uint64_t h = static_cast<uint32_t>(t[0]);
  h = h * 0x9E3779B97F4A7C15ULL + static_cast<uint32_t>(t[1]);
  h = h * 0x9E3779B97F4A7C15ULL + static_cast<uint32_t>(t[2]);
  h = (h ^ (h >> 32)) * 0xD6E8FEB86659FD93ULL;
  return static_cast<size_t>((h ^ (h >> 32)) % places);
}

}  // namespace

Draft DraftIndex::find(std::span<const int32_t> history, uint32_t most) {
  if (indexed_ == 0) {
    std::ranges::fill(table_, 0U);
  }
  // Only places that a token comes after: the last tokens would find themselves otherwise.
  for (size_t at = std::max<size_t>(indexed_, kMatch); at < history.size(); ++at) {
    table_[place_of(&history[at - kMatch], table_.size())] = static_cast<uint32_t>(at);
  }
  indexed_ = history.size();

  Draft draft;
  if (history.size() <= kMatch) {
    return draft;
  }
  const size_t end = history.size();
  const size_t from = table_[place_of(&history[end - kMatch], table_.size())];
  while (draft.match < std::min<size_t>(from, kLongestMatch) &&
         history[from - 1 - draft.match] == history[end - 1 - draft.match]) {
    ++draft.match;
  }
  if (draft.match < kMatch) {
    return {};
  }
  draft.count = std::min<uint32_t>(most, static_cast<uint32_t>(draft.tokens.size()));
  for (uint32_t i = 0; i < draft.count; ++i) {
    // What repeats with a short period goes on with the guess itself.
    draft.tokens[i] = from + i < end ? history[from + i] : draft.tokens[from + i - end];
  }
  return draft;
}

void DraftIndex::drop_after(size_t n) {
  if (n < indexed_) {
    indexed_ = 0;  // an entry may have replaced one that still counts, so all are made again
  }
}

DraftPolicy::DraftPolicy() { static_assert(kPriors.size() == kHead + 1); }

size_t DraftPolicy::kind_of(const Draft& draft) {
  if (draft.head) {
    return kHead;
  }
  size_t kind = 0;
  while (kind + 1 < kMatches && draft.match >= kPriors[kind + 1].match) {
    ++kind;
  }
  return kind;
}

double DraftPolicy::chance(size_t kind, uint32_t place) const {
  const Chance& c = kinds_[kind][place];
  return (kPriors[kind].chances[place] * kPriorWeight + c.right) / (kPriorWeight + c.tried);
}

DraftPolicy::Length DraftPolicy::best(size_t kind, uint32_t most, const PassSeconds& cost) const {
  Length best;
  double tokens = 1.0;
  double all_right = 1.0;
  for (uint32_t n = 1; n <= std::min(most, kMaxDraftRows - 1); ++n) {
    all_right *= chance(kind, n - 1);
    tokens += all_right;
    if (const double speed = tokens / (cost[n] + kOverhead); speed > best.speed) {
      best = {n, speed};
    }
  }
  return best;
}

Draft DraftPolicy::choose(const Draft& found, uint32_t most, const PassSeconds& plain,
                          const PassSeconds* with_head) {
  const double one = plain[0];
  PassSeconds cost;
  Length copied;
  if (found.count != 0) {
    for (uint32_t n = 0; n < kMaxDraftRows; ++n) {
      cost[n] = one > 0.0 && plain[n] > 0.0 ? plain[n] / one : kRowsCost[n];
    }
    copied = best(kind_of(found), found.count, cost);
  }
  Length guessed;
  if (with_head != nullptr) {
    for (uint32_t n = 0; n < kMaxDraftRows; ++n) {
      cost[n] =
          one > 0.0 && (*with_head)[n] > 0.0 ? (*with_head)[n] / one : kRowsCost[n] + n * kHeadCost;
    }
    guessed = best(kHead, most, cost);
  }
  Draft draft = found;
  draft.count = copied.count;
  if (guessed.count != 0 && guessed.speed > copied.speed) {
    return {.count = guessed.count, .head = true};
  }
  if (draft.count == 0) {
    if (found.count != 0) {
      fade(kind_of(found));
    }
    if (with_head != nullptr) {
      fade(kHead);
    }
  }
  return draft;
}

void DraftPolicy::learn(const Draft& draft, uint32_t right) {
  auto& chances = kinds_[kind_of(draft)];
  for (uint32_t i = 0; i < std::min(draft.count, right + 1); ++i) {
    chances[i].right = chances[i].right * kFade + (i < right ? 1.0 : 0.0);
    chances[i].tried = chances[i].tried * kFade + 1.0;
  }
}

void DraftPolicy::fade(size_t kind) {
  for (Chance& c : kinds_[kind]) {
    c.right *= kFade;
    c.tried *= kFade;
  }
}

}  // namespace sydrix::runtime
