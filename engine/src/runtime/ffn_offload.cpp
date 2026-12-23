#include "runtime/ffn_offload.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>

#include "core/clock.hpp"
#include "core/log.hpp"

namespace sydrix::runtime {

using backends::ane::kSlots;
using backends::metal::BufView;
using backends::metal::CommandStream;
using backends::metal::MetalOps;

namespace {

// Longest wait for the GPU to reach a layer; it only gets there if a command buffer has failed.
constexpr uint64_t kEventTimeoutMs = 10'000;

// False if any f16 value of the surface is an infinity or a NaN.
bool all_finite(const backends::ane::Surface& s, uint32_t channels, uint32_t tokens) {
  constexpr uint16_t kMagnitude = 0x7fff;
  constexpr uint16_t kInfinity = 0x7c00;
  const auto* bits = static_cast<const uint16_t*>(s.data);
  uint16_t largest = 0;
  for (uint32_t c = 0; c < channels; ++c) {
    const uint16_t* row = bits + static_cast<size_t>(c) * s.stride;
    for (uint32_t t = 0; t < tokens; ++t) {
      largest = std::max(largest, static_cast<uint16_t>(row[t] & kMagnitude));
    }
  }
  return largest < kInfinity;
}

}  // namespace

std::optional<OffloadArtifact> find_offload(const std::filesystem::path& root, uint32_t weight_bits,
                                            const format::SdxHeader& header,
                                            std::span<const backends::ane::Framework> frameworks) {
  for (const auto& fw : frameworks) {
    const auto dir = root / (std::string(fw.name) + "-" + std::to_string(weight_bits) + "bit");
    const auto path = dir / "manifest.json";
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || !fw.available()) {
      continue;
    }
    auto manifest = format::read_ane_manifest(path);
    Status st = manifest.status();
    if (st.is_ok() &&
        (manifest.value().framework != fw.name || manifest.value().weight_bits != weight_bits)) {
      st = {Code::kFormat, "made for another framework or weight width"};
    }
    if (st.is_ok()) {
      st = format::check_ane_sources(manifest.value(), header);
    }
    if (st.is_ok()) {
      return OffloadArtifact{&fw, dir, std::move(manifest.value())};
    }
    log::warn("ignoring the Neural Engine graphs in " + dir.string() + ": " + st.message());
  }
  return std::nullopt;
}

Result<std::unique_ptr<FfnOffload>> FfnOffload::create(backends::metal::MetalDevice& gpu,
                                                       resource::MemoryLedger& ledger,
                                                       const OffloadArtifact& artifact) {
  const auto& m = artifact.manifest;
  std::unique_ptr<FfnOffload> o(new FfnOffload());
  o->tokens_ = m.tokens;
  o->min_tokens_ = m.min_tokens;
  o->min_tokens_asleep_ = m.min_tokens_asleep;
  o->hidden_ = m.hidden;
  o->graph_flops_ = 2ULL * 3 * m.hidden * m.units * m.tokens;  // the three matrices of a SwiGLU
  // As many layers as there is memory for. The first ones go without: errors grow on their way
  // through all the later layers.
  const uint64_t layer_bytes = m.weight_bytes / m.layers.size();
  const uint64_t room = ledger.available();
  size_t fitting = m.layers.size();
  if (m.weight_bytes > room) {
    fitting = std::max<size_t>(1, room / layer_bytes);
  }
  const auto layers = std::span(m.layers).last(fitting);
  auto reserved = ledger.reserve(resource::MemCategory::kNeuralEngine,
                                 fitting == m.layers.size() ? m.weight_bytes : fitting * layer_bytes,
                                 "the Neural Engine's copy of FFN weights");
  if (!reserved.is_ok()) {
    return reserved.status();
  }
  o->reservation_ = std::move(reserved.value());
  o->layers_ = static_cast<uint32_t>(layers.size());

  backends::ane::GraphSetSpec spec{.channels = m.hidden, .tokens = m.tokens};
  o->graph_of_layer_.assign(m.layers.back().layer + 1, kNoGraph);
  for (const auto& layer : layers) {
    o->graph_of_layer_[layer.layer] = static_cast<uint32_t>(spec.graphs.size());
    spec.graphs.push_back(artifact.dir / layer.file);
  }
  o->calls_.reserve(kSlots * spec.graphs.size());
  auto graphs = artifact.framework->load(spec);
  if (!graphs.is_ok()) {
    return graphs.status();
  }
  o->graphs_ = std::move(graphs.value());
  for (uint32_t slot = 0; slot < kSlots; ++slot) {
    const auto input = o->graphs_->input(slot);
    const auto output = o->graphs_->output(slot);
    for (const auto& [surface, buffer] :
         {std::pair{input, &o->input_[slot]}, std::pair{output, &o->output_[slot]}}) {
      auto wrapped = gpu.wrap_host_memory(surface.data, surface.bytes);
      if (!wrapped.is_ok()) {
        return wrapped.status();
      }
      *buffer = std::move(wrapped.value());
    }
    // A new surface may hold anything, also values that overflow.
    std::memset(input.data, 0, input.bytes);
  }
  o->ready_ = NS::TransferPtr(gpu.device()->newSharedEvent());
  o->done_ = NS::TransferPtr(gpu.device()->newSharedEvent());
  if (!o->ready_ || !o->done_) {
    return Status(Code::kDevice, "cannot create a Metal shared event");
  }
  // An encoder ends at most at every hand-over, there and back, and with every command buffer.
  const uint64_t encoders = 2 * kSlots * spec.graphs.size() + backends::metal::kMaxPassCbs;
  if (auto samples = gpu.new_timestamp_buffer(static_cast<uint32_t>(2 * encoders));
      samples.is_ok()) {
    o->encoder_samples_ = std::move(samples.value());
  }
  // The first call of a graph is slow and brings its weights into memory.
  for (uint32_t i = 0; i < spec.graphs.size(); ++i) {
    if (auto st = o->run_graph({i, 0, m.tokens}); !st.is_ok()) {
      return st;
    }
  }
  o->reservation_.mark_taken();
  return o;
}

// Columns past the call's rows hold whatever an earlier pass left there: a token's result depends
// on nothing but the token, and nobody reads theirs.
Status FfnOffload::run_graph(const Call& call) {
  Status st = graphs_->run(call.graph, call.slot);
  if (st.is_ok() && !all_finite(graphs_->output(call.slot), hidden_, call.rows)) {
    st = {Code::kDevice, "a value left the range of the Neural Engine's arithmetic"};
  }
  if (!st.is_ok()) {
    failed_ = true;
  }
  last_used_ = core::monotonic_seconds();
  return st;
}

bool FfnOffload::Pass::covers(uint32_t layer, uint32_t rows) const {
  return rows >= o_.min_tokens_ && rows <= o_.tokens_ && layer < o_.graph_of_layer_.size() &&
         o_.graph_of_layer_[layer] != kNoGraph;
}

void FfnOffload::Pass::begin(CommandStream& stream, MetalOps& ops, BufView x, uint32_t layer,
                             uint32_t slot, uint32_t rows) {
  ops.to_channel_rows(x, {o_.input_[slot].get()}, rows, o_.hidden_,
                      o_.graphs_->input(slot).stride);
  open_[slot] = o_.calls_.size();
  o_.calls_.push_back({o_.graph_of_layer_[layer], slot, rows});
  if (!stepwise_) {
    stream.signal(o_.ready_.get(), o_.calls_before_ + o_.calls_.size());
  }
}

Status FfnOffload::Pass::end(CommandStream& stream, MetalOps& ops, BufView out, uint32_t slot,
                             bool whole) {
  const Call call = o_.calls_[open_[slot]];
  if (stepwise_) {
    if (auto st = stream.sync(); !st.is_ok()) {
      return st;
    }
    if (auto st = o_.run_graph(call); !st.is_ok()) {
      return st;
    }
  } else {
    stream.wait_for(o_.done_.get(), o_.calls_before_ + open_[slot] + 1);
  }
  const BufView result{o_.output_[slot].get()};
  const uint32_t stride = o_.graphs_->output(slot).stride;
  if (whole) {
    ops.from_channel_rows(out, result, call.rows, o_.hidden_, stride);
  } else {
    ops.add_channel_rows(out, result, call.rows, o_.hidden_, stride);
  }
  return Status::ok();
}

Status FfnOffload::Pass::run() {
  if (stepwise_) {
    return Status::ok();
  }
  Status st = Status::ok();
  double busy = 0.0;
  uint64_t done = o_.calls_before_;
  o_.calls_before_ += o_.calls_.size();
  for (const Call& call : o_.calls_) {
    if (!o_.ready_->waitUntilSignaledValue(done + 1, kEventTimeoutMs)) {
      o_.failed_ = true;
      st = {Code::kDevice, "the GPU did not reach a layer split with the Neural Engine"};
      break;
    }
    const double start = core::monotonic_seconds();
    st = o_.run_graph(call);
    const double end = core::monotonic_seconds();
    busy += end - start;
    if (!st.is_ok()) {
      break;
    }
    o_.done_->setSignaledValue(++done);
    if (trace_ != nullptr) {
      trace_->add({core::TraceUnit::kAne, "graph" + std::to_string(call.graph), start, end, 0,
                   o_.graph_flops_ * call.rows / o_.tokens_});
    }
  }
  o_.done_->setSignaledValue(o_.calls_before_);  // after an error: releases every wait that is left
  o_.busy_seconds_ = o_.busy_seconds_ + busy;
  return st;
}

}  // namespace sydrix::runtime
