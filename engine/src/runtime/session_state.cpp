// Session state as bytes (ADR-009): tokens x arrays in memory, arrays x tokens in the export, so
// that an export of n tokens is one contiguous block whatever max_context is and however many
// positions a layer keeps.
#include <algorithm>
#include <cstring>
#include <string>

#include "runtime/session.hpp"

namespace sydrix::runtime {

namespace {

// Raise when the exported bytes change without the footprints doing so (e.g. another dtype).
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

namespace {

Status recurrent_state() {
  return {Code::kUnsupported, "the state of a recurrent model is not made of tokens"};
}

}  // namespace

Result<Session::StateInfo> Session::state_info() const {
  const auto& plan = model_.plan();
  if (plan.carry_bytes != 0) {
    return recurrent_state();
  }
  uint64_t id = mix(0xCBF29CE484222325ULL, kStateLayoutVersion);
  uint32_t window = 0;
  for (const auto& layer : plan.layers) {
    layer.each_block([&](const blocks::Block& block) {
      const auto fp = block.footprint();
      if (fp.state_bytes_per_position == 0) {
        return;
      }
      for (const char c : block.kind()) {
        id = mix(id, static_cast<uint8_t>(c));
      }
      id = mix(mix(id, fp.state_bytes_per_position), fp.state_run_bytes);
      id = mix(id, fp.state_window);
      window = std::max(window, fp.state_window);
    });
  }
  return StateInfo{plan.state_bytes_per_position, id, window};
}

Result<bool> Session::export_state(size_t first, size_t n, std::span<std::byte> dst) const {
  if (auto s = check_state(); !s.is_ok()) {
    return s;
  }
  if (model_.plan().carry_bytes != 0) {
    return recurrent_state();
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
  if (model_.plan().carry_bytes != 0) {
    return recurrent_state();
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
  logits_valid_ = false;
  return Status::ok();
}

}  // namespace sydrix::runtime
