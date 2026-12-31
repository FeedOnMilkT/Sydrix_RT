// Session state as bytes (ADR-009): tokens x arrays in memory, arrays x tokens in the export, so
// that an export of n tokens is one contiguous block whatever max_context is and however many
// positions a layer keeps. Recurrent state is no matter of tokens: the bytes of every layer's slot,
// one after another.
#include <algorithm>
#include <cstring>
#include <string>

#include "runtime/session.hpp"

namespace sydrix::runtime {

namespace {

// Raise when the exported bytes change without the footprints doing so (e.g. another dtype). That
// makes every stored conversation useless, also those of models that the change does not touch.
constexpr uint64_t kStateLayoutVersion = 3;

uint64_t mix(uint64_t hash, uint64_t value) {  // FNV-1a over 8 bytes
  for (int i = 0; i < 8; ++i) {
    hash = (hash ^ (value >> (8 * i) & 0xFF)) * 0x100000001B3ULL;
  }
  return hash;
}

// Calls fn(slot, done, count) for every contiguous piece of positions [first, first + n) in an
// array of `capacity` slots; `done` of them came before.
template <typename Fn>
void for_each_piece(size_t first, size_t n, size_t capacity, Fn&& fn) {
  for (size_t done = 0; done < n;) {
    const size_t slot = (first + done) % capacity;
    const size_t count = std::min(n - done, capacity - slot);
    fn(slot, done, count);
    done += count;
  }
}

Status check_carry_piece(uint64_t all, uint64_t offset, uint64_t n) {
  if (n == 0 || offset > all || n > all - offset) {
    return {Code::kInvalidArgument, "recurrent state: no bytes, or past its " +
                                        std::to_string(all)};
  }
  return Status::ok();
}

}  // namespace

template <typename Fn>
void Session::for_each_state_array(Fn&& fn) const {
  const auto& state = pool_->gpu_state();
  for (const LayerState& held : state.layer_state) {
    if (held.buffer == nullptr) {
      continue;
    }
    auto* const base = static_cast<std::byte*>(held.buffer->contents());
    for (const BlockState* block : {&held.layout.mixer, &held.layout.ffn}) {
      std::byte* at = base + block->offset;
      for (uint64_t done = 0; done < block->bytes_per_position; done += block->run_bytes) {
        fn(StateArray{at, block->run_bytes, block->capacity, block->window != 0});
        at += block->run_bytes * block->capacity;
      }
    }
  }
}

template <typename Fn>
void Session::for_each_carry_piece(uint32_t slot, uint64_t offset, uint64_t n, Fn&& fn) const {
  uint64_t before = 0;
  for (const LayerState& held : pool_->gpu_state().layer_state) {
    if (held.buffer == nullptr) {
      continue;
    }
    const LayerStateLayout& layout = held.layout;
    std::byte* const base = static_cast<std::byte*>(held.buffer->contents()) + layout.carry_offset +
                            slot * layout.carry_stride;
    for (const BlockState* block : {&layout.mixer, &layout.ffn}) {
      const uint64_t from = std::max(offset, before);
      const uint64_t to = std::min(offset + n, before + block->carry_bytes);
      if (from < to) {
        fn(base + block->carry_offset + (from - before), from - offset, to - from);
      }
      before += block->carry_bytes;
    }
  }
}

Session::StateInfo Session::state_info() const {
  const auto& plan = model_.plan();
  uint64_t id = mix(0xCBF29CE484222325ULL, kStateLayoutVersion);
  uint32_t window = 0;
  for (const auto& layer : plan.layers) {
    layer.each_block([&](const blocks::Block& block) {
      const auto fp = block.footprint();
      if (!fp.stateful()) {
        return;
      }
      for (const char c : block.kind()) {
        id = mix(id, static_cast<uint8_t>(c));
      }
      id = mix(mix(id, fp.state_bytes_per_position), fp.state_run_bytes);
      id = mix(id, fp.state_window);
      if (fp.carry_bytes != 0) {
        id = mix(id, fp.carry_bytes);
      }
      window = std::max(window, fp.state_window);
    });
  }
  return {.bytes_per_token = plan.state_bytes_per_position,
          .layout_id = id,
          .window = window,
          .carry_bytes = plan.carry_bytes};
}

Result<bool> Session::export_state(size_t first, size_t n, std::span<std::byte> dst) const {
  if (auto s = check_state(); !s.is_ok()) {
    return s;
  }
  if (first > history_.size() || n > history_.size() - first) {
    return Status(Code::kInvalidArgument, "state export: tokens past the end of the session");
  }
  if (dst.size() != n * model_.plan().state_bytes_per_position) {
    return Status(Code::kInvalidArgument, "state export: wrong buffer size");
  }
  bool whole = true;
  std::byte* out = dst.data();
  for_each_state_array([&](const StateArray& a) {
    const size_t from = a.windowed ? std::max(first, held_from(a.capacity)) : first;
    const size_t gone = std::min(from - first, n);
    whole = whole && gone == 0;
    std::memset(out, 0, gone * a.run_bytes);
    for_each_piece(first + gone, n - gone, a.capacity, [&](size_t slot, size_t done, size_t count) {
      std::memcpy(out + (gone + done) * a.run_bytes, a.data + slot * a.run_bytes,
                  count * a.run_bytes);
    });
    out += n * a.run_bytes;
  });
  return whole;
}

Status Session::import_state(std::span<const int32_t> tokens, std::span<const std::byte> src,
                             bool whole) {
  if (pool_ == nullptr) {
    return check_state();
  }
  if (auto s = check_tokens(tokens); !s.is_ok()) {
    return s;
  }
  if (src.size() != tokens.size() * model_.plan().state_bytes_per_position) {
    return {Code::kInvalidArgument, "state import: wrong buffer size"};
  }
  if (tokens.empty()) {
    return Status::ok();
  }
  const size_t first = history_.size();
  const std::byte* in = src.data();
  for_each_state_array([&](const StateArray& a) {
    for_each_piece(first, tokens.size(), a.capacity, [&](size_t slot, size_t done, size_t count) {
      std::memcpy(a.data + slot * a.run_bytes, in + done * a.run_bytes, count * a.run_bytes);
    });
    in += tokens.size() * a.run_bytes;
  });
  history_.insert(history_.end(), tokens.begin(), tokens.end());
  written_ = std::max(written_, history_.size());
  if (!whole) {
    whole_from_ = history_.size();
  }
  incoming_ = {};
  logits_valid_ = false;
  return Status::ok();
}

Status Session::export_carry(size_t n, uint64_t offset, std::span<std::byte> dst) const {
  if (auto s = check_state(); !s.is_ok()) {
    return s;
  }
  if (auto s = check_carry_piece(model_.plan().carry_bytes, offset, dst.size()); !s.is_ok()) {
    return s;
  }
  if (n == 0 || n > history_.size() || carry_.held(n) != n) {
    return {Code::kInvalidArgument,
            "carry export: the state after " + std::to_string(n) + " tokens is not there"};
  }
  for_each_carry_piece(carry_.slot_of(n), offset, dst.size(),
                       [&](const std::byte* state, uint64_t done, uint64_t count) {
                         std::memcpy(dst.data() + done, state, count);
                       });
  return Status::ok();
}

Status Session::import_carry(uint64_t offset, std::span<const std::byte> src) {
  if (pool_ == nullptr) {
    return check_state();
  }
  const uint64_t all = model_.plan().carry_bytes;
  if (auto s = check_carry_piece(all, offset, src.size()); !s.is_ok()) {
    return s;
  }
  if (history_.empty() || (offset != 0 && offset != incoming_.done)) {
    return {Code::kInvalidArgument, "carry import: no tokens, or a piece is missing before this"};
  }
  if (offset == 0) {
    incoming_ = {.slot = carry_.make_room(history_.size())};
    logits_valid_ = false;
  }
  for_each_carry_piece(incoming_.slot, offset, src.size(),
                       [&](std::byte* state, uint64_t done, uint64_t count) {
                         std::memcpy(state, src.data() + done, count);
                       });
  incoming_.done = offset + src.size();
  if (incoming_.done == all) {
    carry_.hold(incoming_.slot, history_.size());
    incoming_ = {};
  }
  return Status::ok();
}

}  // namespace sydrix::runtime
