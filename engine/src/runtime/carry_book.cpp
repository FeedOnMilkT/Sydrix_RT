#include "runtime/carry_book.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace sydrix::runtime {

namespace {

constexpr uint32_t kNone = 0xFFFFFFFFU;
// How likely it is that a session goes back to a certain token falls with the distance d from the
// end like 1 / (d + kNear): often by a few dozen (a reply that the chat template renders anew), now
// and then to an earlier turn.
constexpr double kNear = 256.0;
// And how likely to a marked one, in the same measure: more likely than to all others together. A
// new user turn drops the reasoning since the one before, so it goes back to the end of that
// prompt.
constexpr double kMarked = 4.0;

}  // namespace

CarrySlots CarryBook::advance(size_t from, size_t to, size_t also) {
  if (slots_.empty()) {
    return {};
  }
  const uint32_t in = from == 0 ? kNone : slot_of(from);
  const bool can_spare = also != 0 && slots_.size() > kMinSlots && held(also) == also;
  const uint32_t out = take_slot(to, in, can_spare ? slot_of(also) : kNone);
  slots_[out] = {.tokens = to};
  return {in == kNone ? out : in, out};
}

void CarryBook::shorten(size_t from, size_t to) {
  if (!slots_.empty()) {
    slots_[slot_of(from)] = {.tokens = to};
  }
}

size_t CarryBook::held(size_t n) const {
  if (slots_.empty()) {
    return n;
  }
  size_t best = 0;
  for (const auto& s : slots_) {
    best = s.tokens <= n ? std::max(best, s.tokens) : best;
  }
  return best;
}

void CarryBook::drop_after(size_t n) {
  for (auto& s : slots_) {
    if (s.tokens > n) {
      s = {};
    }
  }
}

void CarryBook::mark(size_t n) {
  for (auto& s : slots_) {
    s.marked = s.marked || (n != 0 && s.tokens == n);
  }
}

uint32_t CarryBook::make_room(size_t n) {
  const uint32_t slot = take_slot(n, kNone, kNone);
  slots_[slot] = {};
  return slot;
}

void CarryBook::hold(uint32_t slot, size_t n) { slots_[slot] = {.tokens = n, .marked = true}; }

uint32_t CarryBook::slot_of(size_t n) const {
  const auto it = std::ranges::find(slots_, n, &Slot::tokens);
  return it == slots_.end() ? 0 : static_cast<uint32_t>(it - slots_.begin());
}

// A free slot, or the one whose loss costs the least: the tokens to repeat in its absence, those
// since the state before it, times how likely the session is to go back to it.
uint32_t CarryBook::take_slot(size_t end, uint32_t keep, uint32_t also) {
  uint32_t cheapest = 0;
  double least = std::numeric_limits<double>::infinity();
  for (uint32_t i = 0; i < slots_.size(); ++i) {
    const Slot& s = slots_[i];
    if (s.tokens == 0 || s.tokens == end) {
      return i;
    }
    if (i == keep || i == also) {
      continue;
    }
    size_t before = 0;
    size_t after = std::max(end, s.tokens);
    for (const auto& o : slots_) {
      before = o.tokens < s.tokens ? std::max(before, o.tokens) : before;
      after = o.tokens > s.tokens ? std::min(after, o.tokens) : after;
    }
    const auto distance = [end](size_t at) {
      return static_cast<double>(end - std::min(end, at)) + kNear;
    };
    const double chance =
        std::log(distance(s.tokens) / distance(after)) + (s.marked ? kMarked : 0.0);
    const double cost = static_cast<double>(s.tokens - before) * chance;
    if (cost < least) {
      least = cost;
      cheapest = i;
    }
  }
  return cheapest;
}

}  // namespace sydrix::runtime
