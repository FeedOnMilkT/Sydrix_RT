#include "runtime/ane_offload.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <set>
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

AneOffload::Choice AneOffload::choose(const format::AneManifest& manifest, uint64_t available) {
  Choice choice{.graphs = 0, .bytes = manifest.fixed_bytes};
  for (const auto& g : manifest.graphs) {
    if (choice.graphs != 0 && choice.bytes + g.bytes > available) {
      break;
    }
    choice.bytes += g.bytes;
    ++choice.graphs;
  }
  return choice;
}

Result<std::unique_ptr<AneOffload>> AneOffload::create(backends::metal::MetalDevice& gpu,
                                                       resource::MemoryLedger& ledger,
                                                       const OffloadArtifact& artifact) {
  using resource::MemoryLedger;
  const auto& m = artifact.manifest;
  Choice choice;
  auto granted = ledger.grant(
      "the Neural Engine's copy of weights", MemoryLedger::Room{},
      [&](const resource::AdmissionView& v) -> Result<std::vector<MemoryLedger::Part>> {
        choice = choose(m, v.available);
        return std::vector<MemoryLedger::Part>{
            {resource::MemCategory::kNeuralEngine, choice.bytes}};
      });
  if (!granted.is_ok()) {
    return granted.status();
  }
  std::unique_ptr<AneOffload> o(new AneOffload());
  o->reservation_ = std::move(granted.value().front());
  o->tokens_ = m.tokens;
  o->min_tokens_asleep_ = m.min_tokens_asleep;
  o->hidden_ = m.hidden;
  std::vector<uint32_t> per_share(m.shares.size(), 0);
  std::set<uint32_t> layers;
  for (const auto& g : std::span(m.graphs).first(choice.graphs)) {
    layers.insert(g.layer);
    const uint64_t copies = std::max<size_t>(g.experts.size(), 1);
    o->loaded_.push_back(
        {g.share, g.layer, per_share[g.share]++, m.shares[g.share].flops() * copies * m.tokens});
  }
  o->layers_ = static_cast<uint32_t>(layers.size());
  if (auto st = o->load(gpu, artifact); !st.is_ok()) {
    return st;
  }
  o->reservation_.mark_taken();
  return o;
}

Status AneOffload::load(backends::metal::MetalDevice& gpu, const OffloadArtifact& artifact) {
  const auto& m = artifact.manifest;
  for (uint32_t i = 0; i < m.shares.size(); ++i) {
    Share& s = shares_.emplace_back();
    s.spec = m.shares[i];
    backends::ane::GraphSetSpec spec{
        .channels = s.spec.inputs, .out_channels = s.spec.outputs, .tokens = tokens_};
    for (size_t g = 0; g < loaded_.size(); ++g) {
      if (loaded_[g].share == i) {
        spec.graphs.push_back(artifact.dir / m.graphs[g].file);
      }
    }
    if (spec.graphs.empty()) {
      continue;  // no memory for any of them
    }
    auto graphs = artifact.framework->load(spec);
    if (!graphs.is_ok()) {
      return graphs.status();
    }
    s.graphs = std::move(graphs.value());
    for (uint32_t slot = 0; slot < kSlots; ++slot) {
      const auto input = s.graphs->input(slot);
      const auto output = s.graphs->output(slot);
      for (const auto& [surface, buffer] :
           {std::pair{input, &s.input[slot]}, std::pair{output, &s.output[slot]}}) {
        auto wrapped = gpu.wrap_host_memory(surface.data, surface.bytes);
        if (!wrapped.is_ok()) {
          return wrapped.status();
        }
        *buffer = std::move(wrapped.value());
      }
      // A new surface may hold anything, also values that overflow.
      std::memset(input.data, 0, input.bytes);
    }
  }
  std::vector<uint32_t> all(loaded_.size());
  std::iota(all.begin(), all.end(), 0U);
  share_only(all);
  calls_.reserve(kSlots * loaded_.size());
  ready_ = NS::TransferPtr(gpu.device()->newSharedEvent());
  done_ = NS::TransferPtr(gpu.device()->newSharedEvent());
  if (!ready_ || !done_) {
    return {Code::kDevice, "cannot create a Metal shared event"};
  }
  // An encoder ends at most at every hand-over, there and back, and with every command buffer.
  const uint64_t encoders = 2 * kSlots * loaded_.size() + backends::metal::kMaxPassCbs;
  if (auto samples = gpu.new_timestamp_buffer(static_cast<uint32_t>(2 * encoders));
      samples.is_ok()) {
    encoder_samples_ = std::move(samples.value());
  }
  // The first call of a graph is slow and brings its weights into memory.
  for (const uint32_t i : all) {
    if (auto st = run_graph({i, 0, tokens_}); !st.is_ok()) {
      return st;
    }
  }
  return Status::ok();
}

// Columns past the call's rows hold whatever an earlier pass left there: a token's result depends
// on nothing but the token, and nobody reads theirs.
Status AneOffload::run_graph(const Call& call) {
  const Graph& graph = loaded_[call.graph];
  const Share& s = shares_[graph.share];
  Status st = s.graphs->run(graph.index, call.slot);
  if (st.is_ok() && !all_finite(s.graphs->output(call.slot), s.spec.outputs, call.rows)) {
    st = {Code::kDevice, "a value left the range of the Neural Engine's arithmetic"};
  }
  if (!st.is_ok()) {
    failed_ = true;
  }
  last_used_ = core::monotonic_seconds();
  return st;
}

void AneOffload::share_only(std::span<const uint32_t> graphs) {
  std::lock_guard lock(mutex_);
  for (Share& s : shares_) {
    s.of_layer.clear();
  }
  min_tokens_ = kNothingShared;
  for (const uint32_t g : graphs) {
    if (g < loaded_.size()) {
      Share& s = shares_[loaded_[g].share];
      min_tokens_ = std::min(min_tokens_, s.spec.min_tokens);
      s.of_layer.resize(std::max<size_t>(s.of_layer.size(), loaded_[g].layer + 1), kNoGraph);
      s.of_layer[loaded_[g].layer] = g;
    }
  }
}

const AneOffload::Share* AneOffload::share(format::AnePart part) const {
  const auto it = std::ranges::find_if(shares_, [&](const auto& s) { return s.spec.part == part; });
  return it != shares_.end() ? &*it : nullptr;
}

bool AneOffload::Pass::covers(format::AnePart part, uint32_t layer, uint32_t rows) const {
  const Share* s = o_.share(part);
  return s != nullptr && (stepwise_ || rows_ >= s->spec.min_tokens) && rows <= o_.tokens_ &&
         layer < s->of_layer.size() && s->of_layer[layer] != kNoGraph;
}

AneOffload::Pass::ChannelRows AneOffload::Pass::expert_rows(uint32_t slot) const {
  const Share* s = o_.share(format::AnePart::kExperts);
  if (s == nullptr || s->graphs == nullptr) {
    return {};
  }
  const uint32_t stride = s->graphs->input(slot).stride;
  const uint64_t first = static_cast<uint64_t>(o_.hidden_) * stride * sizeof(uint16_t);
  return {BufView{s->input[slot].get()}.bytes_at(first), stride};
}

void AneOffload::Pass::begin(CommandStream& stream, MetalOps& ops, BufView x, format::AnePart part,
                             uint32_t layer, uint32_t slot, uint32_t rows) {
  const Share& s = *o_.share(part);
  ops.to_channel_rows(x, {s.input[slot].get()}, rows, o_.hidden_, s.graphs->input(slot).stride);
  open_[slot] = o_.calls_.size();
  o_.calls_.push_back({s.of_layer[layer], slot, rows});
  if (!stepwise_) {
    stream.signal(o_.ready_.get(), o_.calls_before_ + o_.calls_.size());
  }
}

Status AneOffload::Pass::end(CommandStream& stream, MetalOps& ops, BufView out, uint32_t slot,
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
  const Share& s = o_.shares_[o_.loaded_[call.graph].share];
  const BufView result{s.output[slot].get()};
  const uint32_t stride = s.graphs->output(slot).stride;
  if (whole) {
    ops.from_channel_rows(out, result, call.rows, s.spec.outputs, stride, s.spec.outputs);
  } else {
    ops.add_channel_rows(out, result, call.rows, s.spec.outputs, stride);
  }
  return Status::ok();
}

Status AneOffload::Pass::run() {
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
      const Graph& g = o_.loaded_[call.graph];
      const std::string part(format::ane_part_name(o_.shares_[g.share].spec.part));
      trace_->add({core::TraceUnit::kAne, part + std::to_string(g.layer), start, end, 0,
                   g.flops * call.rows / o_.tokens_});
    }
  }
  o_.done_->setSignaledValue(o_.calls_before_);  // after an error: releases every wait that is left
  o_.busy_seconds_ = o_.busy_seconds_ + busy;
  return st;
}

}  // namespace sydrix::runtime
