#include "runtime/gpu_forward.hpp"

#include <algorithm>
#include <bit>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sydrix::runtime {

using backends::metal::AutoreleaseScope;
using backends::metal::BufView;
using backends::metal::ChipProfile;
using backends::metal::CommandStream;
using backends::metal::GpuTiming;
using backends::metal::Interleaver;
using backends::metal::Kernels;
using backends::metal::MetalDevice;
using backends::metal::MetalOps;
using backends::metal::NormSpec;
using backends::metal::PendingCbs;

namespace {

constexpr uint32_t kEncoderSamples = 512;

// Ends the command buffer so the tapped buffer is final, then hands it to the tap.
Status tap_point(CommandStream& stream, ForwardTap* tap, const std::string& name, BufView v,
                 uint32_t rows, uint32_t width) {
  if (tap == nullptr) {
    return Status::ok();
  }
  if (auto st = stream.sync(); !st.is_ok()) {
    return st;
  }
  const auto* base = static_cast<const uint8_t*>(v.buf->contents()) + v.offset;
  tap->on_tensor(name, reinterpret_cast<const float*>(base), rows, width);
  return Status::ok();
}

// False if any value is an infinity or a NaN.
bool all_finite(const float* v, size_t n) {
  uint32_t largest = 0;
  for (size_t i = 0; i < n; ++i) {
    largest = std::max(largest, std::bit_cast<uint32_t>(v[i]) & 0x7fffffffU);
  }
  return largest < 0x7f800000U;
}

// Of streams that ran at the same time: the GPU waits when none of them has an encoder running.
GpuTiming combined(std::span<const CommandStream> streams) {
  GpuTiming sum;
  std::vector<std::pair<uint64_t, uint64_t>> busy;
  for (const auto& stream : streams) {
    const GpuTiming& t = stream.timing();
    sum.max_cb_gpu_seconds = std::max(sum.max_cb_gpu_seconds, t.max_cb_gpu_seconds);
    sum.gpu_seconds = std::max(sum.gpu_seconds, t.gpu_seconds + t.cb_gap_seconds);
    sum.cb_count += t.cb_count;
    sum.impacting_interactivity = sum.impacting_interactivity || t.impacting_interactivity;
    stream.busy_intervals(busy);
  }
  if (busy.empty()) {
    return sum;  // unknown: no waiting is claimed
  }
  std::ranges::sort(busy);
  uint64_t working = 0;
  uint64_t longest = 0;
  uint64_t end = busy.front().first;
  for (const auto& [from, to] : busy) {
    working += to > end ? to - std::max(from, end) : 0;
    longest = std::max(longest, to - from);
    end = std::max(end, to);
  }
  // A command buffer that waits for an event blocks nobody; an encoder that runs does.
  sum.max_cb_gpu_seconds = static_cast<double>(longest) * 1e-9;
  sum.gpu_seconds = static_cast<double>(end - busy.front().first) * 1e-9;
  sum.event_wait_seconds = sum.gpu_seconds - static_cast<double>(working) * 1e-9;
  return sum;
}

}  // namespace

Result<std::unique_ptr<GpuForward>> GpuForward::create(MetalDevice& gpu, const ExecutionPlan& plan,
                                                       MTL::Buffer* weights,
                                                       const ChipProfile& profile) {
  auto kernels = Kernels::load(gpu, profile, plan.matrix_shapes, plan.head_shapes);
  if (!kernels.is_ok()) {
    return kernels.status();
  }
  std::unique_ptr<GpuForward> forward(new GpuForward(gpu, plan, weights, kernels.value(), profile));
  if (auto samples = gpu.new_timestamp_buffer(kEncoderSamples); samples.is_ok()) {
    forward->encoder_samples_ = std::move(samples.value());
  }
  return forward;
}

Status GpuForward::run(const GpuState& s, uint32_t rows, uint32_t pos0, const RunOptions& options,
                       GpuTiming& timing) const {
  const uint32_t chunk_rows = options.chunk_rows != 0 ? options.chunk_rows : rows;
  const bool one_chunk = rows <= chunk_rows;
  if (rows == 0 || std::min(rows, chunk_rows) > s.max_rows || rows > kPassChunks * chunk_rows ||
      (options.logits == Logits::kAll && rows > s.max_logit_rows) ||
      (((options.logits == Logits::kAll && options.products == nullptr) ||
        options.tap != nullptr) &&
       !one_chunk) ||
      pos0 + rows > s.max_ctx) {
    return {Code::kInternal, "GpuForward::run: rows/positions exceed the StatePool"};
  }
  if (options.products != nullptr) {
    return run_lanes(s, rows, pos0, options, timing);
  }
  AutoreleaseScope pool;  // outlives `stream`, whose command buffers are autoreleased
  CommandStream stream(gpu_.queue(), options.tap == nullptr ? options.layers_per_cb : 0,
                       options.profiler);
  if (rows > MetalOps::kHalfInputRows && options.offload == nullptr) {
    stream.keep_apart(encoder_samples_.get());
  }
  // A tap reads the matmul inputs, and without a final norm the head's input is the residual.
  const bool half_inputs = rows <= MetalOps::kHalfInputRows && options.tap == nullptr &&
                           options.offload == nullptr && plan_.arch.final_norm;
  MetalOps ops(stream, kernels_, weights_, profile_, half_inputs);
  std::optional<AneOffload::Pass> split;
  if (options.offload != nullptr) {
    split.emplace(*options.offload, rows, /*stepwise=*/options.tap != nullptr,
                  options.profiler != nullptr ? options.profiler->trace() : nullptr);
    if (options.tap == nullptr) {  // a tapped pass never waits on the GPU
      stream.time_waits(split->encoder_samples());
    }
  }
  Status st = encode(stream, ops, s, rows, pos0, options, split ? &*split : nullptr, {s.tokens},
                     {s.logits});
  if (st.is_ok() && split) {
    stream.commit();
    st = split->run();
  }
  if (const Status gpu = stream.sync(); st.is_ok()) {
    st = gpu;
  }
  timing.add(stream.timing());
  return st;
}

// Encodes rows [first, first + rows) of a pass, layer by layer. `side`: with the second set of
// buffers. `last`: the last row is that of the pass.
class GpuForward::Lane {
 public:
  struct Chunk {
    uint32_t first = 0;
    uint32_t rows = 0;
    bool side = false;
    bool last = true;
  };
  Lane(const GpuForward& f, const GpuState& s, const Chunk& c, uint32_t pos0,
       const RunOptions& options, CommandStream& stream, blocks::ProductUnit* unit)
      : plan_(f.plan_),
        s_(s),
        c_(c),
        pos0_(pos0),
        tap_(options.tap),
        out_rows_(options.logits == Logits::kAll              ? c.rows
                  : options.logits == Logits::kLast && c.last ? 1
                                                              : 0),
        stream_(stream),
        ops_(stream, f.kernels_, f.weights_, f.profile_),
        unit_(unit),
        x_(row(BufView{s.x}, c.first)),
        ffn_out_(row(BufView{s.ffn_out}, c.first)),
        xn_{c.side ? s.side_xn : s.xn},
        mix_out_{c.side ? s.side_mix_out : s.mix_out},
        logits_(BufView{s.logits}.f32_at(
            options.logits == Logits::kAll ? uint64_t{c.first} * f.plan_.arch.vocab_size : 0)) {}

  Status embed() {
    ops_.embed(BufView{s_.tokens}.bytes_at(c_.first * sizeof(int32_t)), plan_.tok_embd,
               plan_.arch.vocab_size, x_, c_.rows, H_);
    return tap_point(stream_, tap_, "embd", x_, c_.rows, H_);
  }

  // The state of the chunk's rows is encoded when this returns.
  void mixer(uint32_t li) {
    const auto& L = plan_.layers[li];
    if (std::exchange(ffn_pending_, false)) {
      ops_.add_rmsnorm(x_, ffn_out_, xn_, L.attn_norm, norm_, c_.rows, H_);
    } else {
      ops_.rmsnorm(x_, xn_, L.attn_norm, norm_, c_.rows, H_);
    }
    L.mixer->encode(ops_, io(li));
  }

  Status ffn(uint32_t li) {
    const auto& L = plan_.layers[li];
    // Nothing reads the other rows after the last mixer (see GpuForward::encode()).
    const bool trims = tap_ == nullptr && li + 1 == plan_.layers.size() &&
                       L.ffn->footprint().state_bytes_per_position == 0;
    const uint32_t skip = trims ? c_.rows - out_rows_ : 0;
    ops_.add_rmsnorm(x_, mix_out_, xn_, L.ffn_norm, norm_, c_.rows, H_);
    if (skip == c_.rows) {
      return Status::ok();
    }
    auto io = this->io(li);
    io.in = row(xn_, skip);
    io.rows -= skip;
    io.pos0 += skip;
    io.out = row(ffn_out_, skip);
    io.state = io.state.bytes_at(s_.layer_state[li].ffn_offset);
    io.state_capacity = s_.layer_state[li].ffn_capacity;
    L.ffn->encode(ops_, io);
    if (tap_ == nullptr) {
      ffn_pending_ = true;
      return Status::ok();
    }
    ops_.add(x_, ffn_out_, c_.rows * H_);
    const std::string prefix = "layers." + std::to_string(li) + ".";
    for (const auto& [name, v] :
         {std::pair{"attn_out", mix_out_}, std::pair{"ffn_out", ffn_out_}, std::pair{"out", x_}}) {
      if (auto st = tap_point(stream_, tap_, prefix + name, v, c_.rows, H_); !st.is_ok()) {
        return st;
      }
    }
    return Status::ok();
  }

  Status head() {
    if (out_rows_ == 0) {
      return Status::ok();
    }
    const auto& a = plan_.arch;
    const uint32_t first = c_.rows - out_rows_;
    BufView in = row(x_, first);
    if (ffn_pending_ && a.final_norm) {
      ops_.add_rmsnorm(in, row(ffn_out_, first), xn_, plan_.output_norm, norm_, out_rows_, H_);
      in = xn_;
    } else {
      if (ffn_pending_) {
        ops_.add(in, row(ffn_out_, first), out_rows_ * H_);
      }
      if (a.final_norm) {
        ops_.rmsnorm(in, xn_, plan_.output_norm, norm_, out_rows_, H_);
        in = xn_;
      }
    }
    if (a.final_norm) {
      if (auto st = tap_point(stream_, tap_, "output_norm", xn_, out_rows_, H_); !st.is_ok()) {
        return st;
      }
    }
    ops_.matmul(in, plan_.lm_head, logits_, out_rows_, a.vocab_size, H_);
    return Status::ok();
  }

 private:
  [[nodiscard]] BufView row(BufView v, uint32_t r) const {
    return v.f32_at(static_cast<uint64_t>(r) * H_);
  }
  [[nodiscard]] blocks::BlockIo io(uint32_t li) const {
    return {.in = xn_,
            .out = mix_out_,
            .scratch = BufView{c_.side ? s_.side_scratch : s_.scratch},
            .state = BufView{s_.layer_state[li].buffer},
            .rope_inv_freq = BufView{s_.rope_inv_freq}.f32_at(plan_.layers[li].rope_offset),
            .rows = c_.rows,
            .pos0 = pos0_ + c_.first,
            .state_capacity = s_.layer_state[li].mixer_capacity,
            .unit = unit_};
  }

  const ExecutionPlan& plan_;
  const GpuState& s_;
  const Chunk c_;
  const uint32_t pos0_;
  ForwardTap* const tap_;
  const uint32_t H_ = plan_.arch.hidden;
  const NormSpec norm_{plan_.arch.norm.eps, plan_.arch.norm.offset};
  const uint32_t out_rows_;
  CommandStream& stream_;
  MetalOps ops_;
  blocks::ProductUnit* const unit_;
  const BufView x_, ffn_out_, xn_, mix_out_, logits_;
  bool ffn_pending_ = false;
};

Status GpuForward::run_lanes(const GpuState& s, uint32_t rows, uint32_t pos0,
                             const RunOptions& options, GpuTiming& timing) const {
  static_assert(kLanes == 2);
  const uint32_t first_rows = options.chunk_rows != 0 ? std::min(rows, options.chunk_rows) : rows;
  const uint32_t count = first_rows < rows ? 2 : 1;
  const bool tapped = options.tap != nullptr;
  AutoreleaseScope pool;
  AneProducts::Pass pass(*options.products, options.product_set, count, /*stepwise=*/tapped,
                         options.profiler != nullptr ? options.profiler->trace() : nullptr);
  // Two turns: up to the attention of the first layer, on which the second lane's depends.
  Interleaver order(gpu_.queue(), 2);
  Interleaver* const both = count == 2 ? &order : nullptr;
  CommandStream streams[kLanes] = {CommandStream(gpu_.queue(), both, 0, options.profiler),
                                   CommandStream(gpu_.queue(), both, 1, options.profiler)};
  std::optional<Lane> lanes[kLanes];
  for (uint32_t i = 0; i < count; ++i) {
    if (!tapped) {
      streams[i].time_waits(pass.encoder_samples(i));
    }
    const Lane::Chunk chunk{i == 0 ? 0 : first_rows, i == 0 ? first_rows : rows - first_rows,
                            i != 0, i + 1 == count};
    lanes[i].emplace(*this, s, chunk, pos0, options, streams[i], pass.unit(i, streams[i]));
  }
  const auto encode = [&] {
    const auto layers = static_cast<uint32_t>(plan_.layers.size());
    for (uint32_t i = 0; i < count; ++i) {
      if (auto st = lanes[i]->embed(); !st.is_ok()) {
        return st;
      }
    }
    size_t calls = 0;
    size_t calls_before = 0;
    for (uint32_t li = 0; li < layers; ++li) {
      for (uint32_t i = 0; i < count; ++i) {
        lanes[i]->mixer(li);
        if (auto st = lanes[i]->ffn(li); !st.is_ok()) {
          return st;
        }
      }
      // The GPU stays a layer behind.
      if (auto st = pass.serve(std::exchange(calls_before, calls)); !st.is_ok()) {
        return st;
      }
      calls = pass.calls();
    }
    for (uint32_t i = 0; i < count; ++i) {
      if (auto st = lanes[i]->head(); !st.is_ok()) {
        return st;
      }
    }
    return Status::ok();
  };
  Status st = encode();
  for (uint32_t i = 0; i < count; ++i) {
    streams[i].commit();
    order.close(i);
  }
  if (const Status served = pass.finish(); st.is_ok()) {
    st = served;
  }
  for (auto& stream : streams) {
    if (const Status gpu = stream.sync(); st.is_ok()) {
      st = gpu;
    }
  }
  if (options.profiler != nullptr) {
    options.profiler->resolve();
  }
  if (st.is_ok() && !all_finite(static_cast<const float*>(s.x->contents()),
                                static_cast<size_t>(rows) * plan_.arch.hidden)) {
    // Whatever overflows on the way stays in the residual.
    options.products->note_overflow();
    st = {Code::kDevice, "a value left the range of the Neural Engine's arithmetic"};
  }
  timing.add(combined(streams));
  return st;
}

Status GpuForward::submit_sampled(const GpuState& s, const SampledStep& step, uint32_t pos0,
                                  uint32_t layers_per_cb, PendingCbs& out) const {
  if (pos0 + 1 > s.max_ctx) {
    return {Code::kInternal, "GpuForward::submit_sampled: position exceeds the StatePool"};
  }
  AutoreleaseScope pool;  // the command buffers are autoreleased; `out` retains them
  CommandStream stream(gpu_.queue(), layers_per_cb);
  MetalOps ops(stream, kernels_, weights_, profile_, plan_.arch.final_norm);
  ops.sample(step.logits_in, {s.sample_scratch}, step.token_slot, step.sample);
  const Status st = encode(stream, ops, s, 1, pos0, {}, nullptr, step.token_slot, step.logits_out);
  stream.submit(out);
  return st;
}

Status GpuForward::encode(CommandStream& stream, MetalOps& ops, const GpuState& s, uint32_t rows,
                          uint32_t pos0, const RunOptions& options, AneOffload::Pass* split,
                          BufView tokens, BufView logits) const {
  const auto& a = plan_.arch;
  const uint32_t H = a.hidden;
  const NormSpec norm{a.norm.eps, a.norm.offset};
  const BufView x{s.x};
  const BufView xn{s.xn};
  const BufView mix_out{s.mix_out};
  const BufView ffn_out{s.ffn_out};
  ForwardTap* const tap = options.tap;
  const auto row = [H](BufView v, uint32_t r) { return v.f32_at(static_cast<uint64_t>(r) * H); };

  // Rows [first, first + rows) of the pass.
  struct Chunk {
    uint32_t first = 0;
    uint32_t rows = 0;
    bool ffn_pending = false;  // ffn_out still has to be added to x
    // The layer whose Neural Engine result is still missing in ffn_out.
    const LayerPlan* shared = nullptr;
    // The Neural Engine has the input projection of the next mixer to run.
    bool projecting = false;
  };
  Chunk chunks[kPassChunks];
  uint32_t n_chunks = 0;
  for (uint32_t first = 0; first < rows; first += chunks[n_chunks++].rows) {
    const uint32_t left = rows - first;
    chunks[n_chunks] = {
        .first = first,
        .rows = options.chunk_rows != 0 ? std::min(left, options.chunk_rows) : left};
  }

  ops.embed(tokens, plan_.tok_embd, a.vocab_size, x, rows, H);
  if (auto st = tap_point(stream, tap, "embd", x, rows, H); !st.is_ok()) {
    return st;
  }

  // Rows the output head reads. The last mixer has to see every row (it fills the KV cache), but
  // nothing reads the other rows after it, so the last FFN runs on the output rows alone. A tap
  // reads whole layers.
  const uint32_t out_rows = options.logits == Logits::kAll    ? rows
                            : options.logits == Logits::kLast ? 1
                                                              : 0;
  const uint32_t out_first = rows - out_rows;
  const auto trims_rows = [&](const LayerPlan& l) {
    return tap == nullptr && &l == &plan_.layers.back() &&
           l.ffn->footprint().state_bytes_per_position == 0;
  };
  const auto finish_shared = [&](Chunk& c, uint32_t slot) {
    if (c.shared == nullptr) {
      return Status::ok();
    }
    const bool whole = std::exchange(c.shared, nullptr)->ffn_gpu_share == nullptr;
    return split->end(stream, ops, row(ffn_out, c.first), slot, whole);
  };

  // The input of a layer's mixer. The residual add after the FFN before is merged into the norm
  // (one dispatch less per layer); a tap reads x between layers, so it gets the separate add.
  const auto norm_mixer_input = [&](Chunk& c, const LayerPlan& L) {
    const BufView cx = row(x, c.first);
    if (std::exchange(c.ffn_pending, false)) {
      ops.add_rmsnorm(cx, row(ffn_out, c.first), xn, L.attn_norm, norm, c.rows, H);
    } else {
      ops.rmsnorm(cx, xn, L.attn_norm, norm, c.rows, H);
    }
  };
  const auto start_projection = [&](Chunk& c, uint32_t slot, uint32_t li) {
    if (split == nullptr || c.projecting || li == plan_.layers.size() ||
        !plan_.layers[li].mixer_projected || !split->covers(format::AnePart::kQkv, li, c.rows)) {
      return;
    }
    norm_mixer_input(c, plan_.layers[li]);
    split->begin(stream, ops, xn, format::AnePart::kQkv, li, slot, c.rows);
    c.projecting = true;
  };

  for (uint32_t li = 0; li < plan_.layers.size(); ++li) {
    const auto& L = plan_.layers[li];
    const LayerState& held = s.layer_state[li];
    const BufView state{held.buffer};
    for (uint32_t ci = 0; ci < n_chunks; ++ci) {
      Chunk& c = chunks[ci];
      const BufView cx = row(x, c.first);
      if (auto st = finish_shared(c, ci); !st.is_ok()) {
        return st;
      }
      blocks::BlockIo io{.in = xn,
                         .out = mix_out,
                         .scratch = {s.scratch},
                         .state = state,
                         .rope_inv_freq = BufView{s.rope_inv_freq}.f32_at(L.rope_offset),
                         .rows = c.rows,
                         .pos0 = pos0 + c.first,
                         .state_capacity = held.mixer_capacity};

      start_projection(c, ci, li);  // unless the layer before has done it
      if (std::exchange(c.projecting, false)) {
        if (auto st = split->end(stream, ops, io.scratch, ci, /*whole=*/true); !st.is_ok()) {
          return st;
        }
        io.projected = true;
      } else {
        norm_mixer_input(c, L);
      }
      L.mixer->encode(ops, io);

      // Rows of this chunk that the FFN skips.
      const uint32_t skip =
          trims_rows(L) ? std::min(c.rows, std::max(out_first, c.first) - c.first) : 0;
      if (skip == c.rows) {
        stream.split_point();
        continue;
      }
      io.rows = c.rows - skip;
      io.pos0 += skip;
      io.out = row(ffn_out, c.first + skip);
      io.state = state.bytes_at(held.ffn_offset);
      io.state_capacity = held.ffn_capacity;
      ops.add_rmsnorm(row(cx, skip), row(mix_out, skip), xn, L.ffn_norm, norm, io.rows, H);
      if (split != nullptr && L.ffn_shared && skip == 0 &&
          split->covers(*L.ffn_shared, li, c.rows)) {
        if (*L.ffn_shared == format::AnePart::kExperts) {
          const auto [probs, stride] = split->expert_rows(ci);
          L.ffn_gpu_share->route(ops, io, probs, stride);
        }
        split->begin(stream, ops, xn, *L.ffn_shared, li, ci, c.rows);
        c.shared = &L;
        if (L.ffn_gpu_share != nullptr) {
          L.ffn_gpu_share->encode(ops, io);
        }
      } else {
        L.ffn->encode(ops, io);
      }

      if (tap == nullptr) {
        c.ffn_pending = true;
        // Now rather than when the next mixer needs it: the GPU has the other chunk to do first.
        if (c.shared == nullptr) {
          start_projection(c, ci, li + 1);
        }
        stream.split_point();
        continue;
      }
      if (auto st = finish_shared(c, ci); !st.is_ok()) {
        return st;
      }
      ops.add(x, ffn_out, rows * H);  // the first tap point waits for the layer, the others read
      const std::string prefix = "layers." + std::to_string(li) + ".";
      for (const auto& [name, v] :
           {std::pair{"attn_out", mix_out}, std::pair{"ffn_out", ffn_out}, std::pair{"out", x}}) {
        if (auto st = tap_point(stream, tap, prefix + name, v, rows, H); !st.is_ok()) {
          return st;
        }
      }
    }
  }
  for (uint32_t ci = 0; ci < n_chunks; ++ci) {
    if (auto st = finish_shared(chunks[ci], ci); !st.is_ok()) {
      return st;
    }
  }
  if (out_rows == 0) {
    return Status::ok();
  }

  BufView head_in = row(x, out_first);
  const BufView head_ffn = row(ffn_out, out_first);
  const bool ffn_pending = chunks[n_chunks - 1].ffn_pending;
  if (ffn_pending && !a.final_norm) {
    ops.add(head_in, head_ffn, out_rows * H);
  }
  if (a.final_norm) {
    if (ffn_pending) {
      ops.add_rmsnorm(head_in, head_ffn, xn, plan_.output_norm, norm, out_rows, H);
    } else {
      ops.rmsnorm(head_in, xn, plan_.output_norm, norm, out_rows, H);
    }
    head_in = xn;
    if (auto st = tap_point(stream, tap, "output_norm", xn, out_rows, H); !st.is_ok()) {
      return st;
    }
  }
  ops.matmul(head_in, plan_.lm_head, logits, out_rows, a.vocab_size, H);
  return Status::ok();
}

}  // namespace sydrix::runtime
