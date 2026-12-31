#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "runtime/gpu_forward.hpp"

namespace sydrix::runtime {

// Which slot holds the recurrent state after how many tokens (ADR-018). Such a state cannot be cut
// back like a cache: a session goes back to where a slot still has it, and repeats the tokens from
// there on. Every pass leaves its state in another slot than it started from, so slots that are not
// needed for the next pass are places to go back to; the book decides which ones to give up.
//
// Only bookkeeping. Without slots (a model that has no such state) everything is held.
class CarryBook {
 public:
  static constexpr uint32_t kMinSlots = 2;  // one to read, one to write

  explicit CarryBook(uint32_t slots) : slots_(slots) {}

  // The slots for a pass over the tokens [from, to). The state after `from` tokens must be held; if
  // the pass fails, drop_after(from). That after `also` tokens is not given up for it, provided
  // that there are more than kMinSlots.
  CarrySlots advance(size_t from, size_t to, size_t also = 0);
  // A pass turned out to be right for its first tokens only: the slot with the state after `from`
  // tokens, which must be held and be the latest, is now for that after `to`. The caller has it
  // computed there before any pass reads it.
  void shorten(size_t from, size_t to);
  // The most tokens, `n` at most, after which the state is held. That after none always is.
  [[nodiscard]] size_t held(size_t n) const;
  // Forgets the states after more than `n` tokens.
  void drop_after(size_t n);
  // The state after `n` tokens, if held, is one that the session will probably go back to.
  void mark(size_t n);
  // A slot for the state after `n` tokens that comes from elsewhere. It counts as free until hold()
  // says that the state is there.
  uint32_t make_room(size_t n);
  // The state after `n` tokens is in `slot`, which make_room() gave. The session has just been
  // brought back to it, so it is marked.
  void hold(uint32_t slot, size_t n);
  // Slot of the state after `n` tokens, which must be held.
  [[nodiscard]] uint32_t slot_of(size_t n) const;

 private:
  struct Slot {
    size_t tokens = 0;  // 0: free
    bool marked = false;
  };
  uint32_t take_slot(size_t end, uint32_t keep, uint32_t also);

  std::vector<Slot> slots_;
};

}  // namespace sydrix::runtime
