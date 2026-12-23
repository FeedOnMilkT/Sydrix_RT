// Session state as bytes (ADR-009): tokens x arrays in memory, arrays x tokens in the export, so
// that an export of n tokens is one contiguous block whatever max_context is.
#include <cstring>
#include <string>

#include "runtime/session.hpp"

namespace sydrix::runtime {

namespace {

// Raise when the exported bytes change without the footprints doing so (e.g. another dtype).
constexpr uint64_t kStateLayoutVersion = 1;

uint64_t mix(uint64_t hash, uint64_t value) {  // FNV-1a over 8 bytes
  for (int i = 0; i < 8; ++i) {
    hash = (hash ^ (value >> (8 * i) & 0xFF)) * 0x100000001B3ULL;
  }
  return hash;
}

}  // namespace

template <typename Fn>
void Session::for_each_state_array(Fn&& fn) const {
  const auto& layers = model_.plan().layers;
  const auto& state = pool_->gpu_state();
  for (size_t i = 0; i < layers.size(); ++i) {
    if (state.layer_state[i] == nullptr) {
      continue;
    }
    auto* at = static_cast<std::byte*>(state.layer_state[i]->contents());
    for (const auto* block : {layers[i].mixer.get(), layers[i].ffn.get()}) {
      const auto fp = block->footprint();
      for (uint64_t done = 0; done < fp.state_bytes_per_position; done += fp.state_run_bytes) {
        fn(at, fp.state_run_bytes);
        at += fp.state_run_bytes * state.max_ctx;
      }
    }
  }
}

Session::StateInfo Session::state_info() const {
  const auto& plan = model_.plan();
  uint64_t id = mix(0xCBF29CE484222325ULL, kStateLayoutVersion);
  for (const auto& layer : plan.layers) {
    for (const auto* block : {layer.mixer.get(), layer.ffn.get()}) {
      const auto fp = block->footprint();
      id = mix(mix(mix(id, static_cast<uint64_t>(block->kind())), fp.state_bytes_per_position),
               fp.state_run_bytes);
    }
  }
  return {plan.state_bytes_per_position, id};
}

Status Session::export_state(size_t first, size_t n, std::span<std::byte> dst) const {
  if (auto s = check_state(); !s.is_ok()) {
    return s;
  }
  if (first > history_.size() || n > history_.size() - first) {
    return {Code::kInvalidArgument, "state export: tokens past the end of the session"};
  }
  if (dst.size() != n * model_.plan().state_bytes_per_position) {
    return {Code::kInvalidArgument, "state export: wrong buffer size"};
  }
  std::byte* out = dst.data();
  for_each_state_array([&](const std::byte* array, uint64_t run) {
    std::memcpy(out, array + first * run, n * run);
    out += n * run;
  });
  return Status::ok();
}

Status Session::import_state(std::span<const int32_t> tokens, std::span<const std::byte> src) {
  if (auto s = check_state(); !s.is_ok()) {
    return s;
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
  for_each_state_array([&](std::byte* array, uint64_t run) {
    std::memcpy(array + first * run, in, tokens.size() * run);
    in += tokens.size() * run;
  });
  history_.insert(history_.end(), tokens.begin(), tokens.end());
  logits_valid_ = false;
  return Status::ok();
}

}  // namespace sydrix::runtime
