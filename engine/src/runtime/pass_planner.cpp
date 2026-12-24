#include "runtime/pass_planner.hpp"

#include <algorithm>
#include <cmath>

namespace sydrix::runtime {

namespace {

using format::PassTime;

// A plan looks this many shared passes ahead; with so many left, the first of them is the one with
// the least time per token.
constexpr uint32_t kDepth = 3;

// Between the measurements a straight line, past the last one the line through the last two.
double interpolate(std::span<const PassTime> t, size_t tokens) {
  const auto n = static_cast<double>(tokens);
  if (t.size() == 1) {
    return t[0].ms * n / t[0].tokens;
  }
  size_t i = 1;
  while (i + 1 < t.size() && t[i].tokens < tokens) {
    ++i;
  }
  const PassTime& a = t[i - 1];
  const PassTime& b = t[i];
  const double at = (n - a.tokens) / (static_cast<double>(b.tokens) - a.tokens);
  return std::max(0.0, a.ms + at * (b.ms - a.ms));
}

}  // namespace

PassPlanner::PassPlanner(const format::AneProducts& measured)
    : alone_{measured.alone, measured.context_ms}, wake_ms_(measured.wake_ms) {
  for (const auto& s : measured.sets) {
    sets_.push_back({s.times.back().tokens, {s.times, s.context_ms}});
  }
}

void PassPlanner::share_only(std::span<const uint32_t> sets, bool always) {
  always_ = always;
  for (uint32_t i = 0; i < sets_.size(); ++i) {
    sets_[i].allowed = std::ranges::find(sets, i) != sets.end();
  }
}

double PassPlanner::Times::of(size_t tokens, size_t context) const {
  return interpolate(at_start, tokens) +
         context_ms * 1e-6 * static_cast<double>(tokens) * static_cast<double>(context);
}

PassPlanner::Plan PassPlanner::best(size_t remaining, size_t context, bool asleep,
                                    uint32_t passes) const {
  Plan found{alone_.of(remaining, context), {static_cast<uint32_t>(remaining), std::nullopt}};
  if (passes == 0) {
    return found;
  }
  for (uint32_t i = 0; i < sets_.size(); ++i) {
    const Set& s = sets_[i];
    const auto consider = [&](size_t tokens) {
      if (!s.allowed || tokens < s.times.at_start.front().tokens || tokens > s.most) {
        return;
      }
      double ms = s.times.of(tokens, context) + (asleep ? wake_ms_ : 0.0);
      if (ms < found.ms && tokens < remaining) {
        ms += best(remaining - tokens, context + tokens, false, passes - 1).ms;
      }
      if (ms < found.ms) {
        found = {ms, {static_cast<uint32_t>(tokens), i}};
      }
    };
    consider(std::min<size_t>(remaining, s.most));
    if (remaining > s.most) {  // as many tokens in this pass as in the next one, or two
      for (const size_t parts : {2, 3}) {
        consider((remaining + parts * kStep - 1) / (parts * kStep) * kStep);
      }
    }
  }
  return found;
}

PassPlanner::Pass PassPlanner::next(size_t remaining, size_t context, bool asleep) const {
  size_t most = 0;
  std::optional<uint32_t> steady;  // the set with the least time per token at its longest pass
  double least = 0.0;
  for (uint32_t i = 0; i < sets_.size(); ++i) {
    const Set& s = sets_[i];
    const double each = s.times.of(s.most, context) / s.most;
    if (s.allowed && (!steady || each < least)) {
      steady = i;
      least = each;
    }
    most = std::max<size_t>(most, s.allowed ? s.most : 0);
  }
  if (always_ && steady) {
    return {static_cast<uint32_t>(std::min<size_t>(remaining, sets_[*steady].most)), steady};
  }
  if (steady && remaining > kDepth * most &&
      least * sets_[*steady].most < alone_.of(sets_[*steady].most, context)) {
    return {sets_[*steady].most, steady};
  }
  return best(remaining, context, asleep, kDepth).first;
}

double PassPlanner::milliseconds(size_t remaining, size_t context, bool asleep) const {
  double ms = 0.0;
  while (remaining != 0) {
    const Pass p = next(remaining, context, asleep);
    if (!p.set) {
      return ms + alone_.of(remaining, context);
    }
    ms += sets_[*p.set].times.of(p.tokens, context) + (asleep ? wake_ms_ : 0.0);
    asleep = false;
    remaining -= p.tokens;
    context += p.tokens;
  }
  return ms;
}

}  // namespace sydrix::runtime
