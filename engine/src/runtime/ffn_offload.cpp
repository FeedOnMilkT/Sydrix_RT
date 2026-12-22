#include "runtime/ffn_offload.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>

#include "core/clock.hpp"
#include "core/log.hpp"

namespace sydrix::runtime {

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
  o->hidden_ = m.hidden;
  auto reserved = ledger.reserve(resource::MemCategory::kNeuralEngine, m.weight_bytes,
                                 "the Neural Engine's copy of FFN weights");
  if (!reserved.is_ok()) {
    return reserved.status();
  }
  o->reservation_ = std::move(reserved.value());

  backends::ane::GraphSetSpec spec{.channels = m.hidden, .tokens = m.tokens};
  o->graph_of_layer_.assign(m.layers.back().layer + 1, kNoGraph);
  for (const auto& layer : m.layers) {
    o->graph_of_layer_[layer.layer] = static_cast<uint32_t>(spec.graphs.size());
    spec.graphs.push_back(artifact.dir / layer.file);
  }
  o->pending_.reserve(spec.graphs.size());
  auto graphs = artifact.framework->load(spec);
  if (!graphs.is_ok()) {
    return graphs.status();
  }
  o->graphs_ = std::move(graphs.value());
  for (const auto& [surface, buffer] :
       {std::pair{o->graphs_->input(), &o->input_}, std::pair{o->graphs_->output(), &o->output_}}) {
    auto wrapped = gpu.wrap_host_memory(surface.data, surface.bytes);
    if (!wrapped.is_ok()) {
      return wrapped.status();
    }
    *buffer = std::move(wrapped.value());
  }
  o->event_ = NS::TransferPtr(gpu.device()->newSharedEvent());
  if (!o->event_) {
    return Status(Code::kDevice, "cannot create a Metal shared event");
  }
  // The first call of a graph is slow and brings its weights into memory. A new surface may hold
  // anything, also values that overflow.
  std::memset(o->graphs_->input().data, 0, o->graphs_->input().bytes);
  for (uint32_t i = 0; i < spec.graphs.size(); ++i) {
    if (auto st = o->run_graph(i); !st.is_ok()) {
      return st;
    }
  }
  o->reservation_.mark_taken();
  return o;
}

Status FfnOffload::run_graph(uint32_t index) {
  Status st = graphs_->run(index);
  if (st.is_ok() && !all_finite(graphs_->output(), hidden_, tokens_)) {
    st = {Code::kDevice, "a value left the range of the Neural Engine's arithmetic"};
  }
  if (!st.is_ok()) {
    failed_ = true;
  }
  return st;
}

bool FfnOffload::Pass::covers(uint32_t layer) const {
  return layer < o_.graph_of_layer_.size() && o_.graph_of_layer_[layer] != kNoGraph;
}

void FfnOffload::Pass::begin(CommandStream& stream, MetalOps& ops, BufView x, uint32_t layer) {
  ops.to_channel_rows(x, {o_.input_.get()}, o_.tokens_, o_.hidden_, o_.graphs_->input().stride);
  o_.pending_.push_back(o_.graph_of_layer_[layer]);
  if (!stepwise_) {
    stream.signal(o_.event_.get(), ++o_.event_value_);
  }
}

Status FfnOffload::Pass::end(CommandStream& stream, MetalOps& ops, BufView out) {
  if (stepwise_) {
    if (auto st = stream.sync(); !st.is_ok()) {
      return st;
    }
    const uint32_t graph = o_.pending_.back();
    o_.pending_.pop_back();
    if (auto st = o_.run_graph(graph); !st.is_ok()) {
      return st;
    }
  } else {
    stream.wait_for(o_.event_.get(), ++o_.event_value_);
  }
  ops.add_channel_rows(out, {o_.output_.get()}, o_.tokens_, o_.hidden_,
                       o_.graphs_->output().stride);
  return Status::ok();
}

Status FfnOffload::Pass::run() {
  Status st = Status::ok();
  double busy = 0.0;
  uint64_t value = o_.event_value_ - 2 * o_.pending_.size();
  for (const uint32_t graph : o_.pending_) {
    if (st.is_ok()) {
      if (o_.event_->waitUntilSignaledValue(value + 1, kEventTimeoutMs)) {
        const double start = core::monotonic_seconds();
        st = o_.run_graph(graph);
        busy += core::monotonic_seconds() - start;
      } else {
        o_.failed_ = true;
        st = {Code::kDevice, "the GPU did not reach a layer split with the Neural Engine"};
      }
    }
    value += 2;
    if (st.is_ok()) {
      o_.event_->setSignaledValue(value);
    }
  }
  if (!st.is_ok()) {
    o_.event_->setSignaledValue(o_.event_value_);  // releases every wait that is left
  }
  o_.pending_.clear();
  o_.busy_seconds_ = o_.busy_seconds_ + busy;
  return st;
}

}  // namespace sydrix::runtime
