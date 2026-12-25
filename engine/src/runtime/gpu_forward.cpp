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
using backends::metal::CommandStream;
using backends::metal::Encoding;
using backends::metal::GpuTiming;
using backends::metal::Interleaver;
using backends::metal::Kernels;
using backends::metal::MetalDevice;
using backends::metal::MetalOps;
using backends::metal::NormSpec;
using backends::metal::PendingCbs;
using backends::metal::StreamOptions;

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
                                                       backends::metal::WeightSource weights,
                                                       const format::Schedule& schedule) {
  format::ScheduleReader reader(schedule);
  auto kernels = Kernels::load(gpu, plan.kernels, reader);
  // Measured on the M2 Pro for a token: the parts of its matrices side by side make Qwen3.5-4B
  // 1.5% faster. Models with few such matrices lose 0.5 to 1% to the barriers.
  uint32_t side_by_side = 0;
  std::vector<format::PassTime> prefill_times;
  reader.read("passes", [&](format::Params& tuning) {
    tuning.number("side_by_side", side_by_side, 0, 1);
    tuning.try_each({"side_by_side"}, {{0}, {1}}, format::Params::kNoContext);
    tuning.times("prefill_ms", prefill_times);
    std::vector<uint32_t> tokens = {64, 128, 256, 512};
    std::erase_if(tokens, [&](uint32_t n) { return n > plan.prefill_rows; });
    tuning.time_passes("prefill_ms", tokens);
  });
  if (auto st = reader.status(); !st.is_ok()) {
    return st;
  }
  if (!kernels.is_ok()) {
    return kernels.status();
  }
  std::unique_ptr<GpuForward> forward(new GpuForward(gpu, plan, weights, kernels.value()));
  forward->side_by_side_ = side_by_side;
  forward->prefill_times_ = std::move(prefill_times);
  forward->schedule_ = reader.used();
  forward->trials_ = reader.trials();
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
  std::optional<AneOffload::Pass> split;
  StreamOptions how{.side_by_side = side_by_side_ != 0,
                    .layers_per_cb = options.tap == nullptr ? options.layers_per_cb : 0,
                    .profiler = options.profiler,
                    .log = gpu_.command_log()};
  if (options.offload != nullptr) {
    split.emplace(*options.offload, rows, /*stepwise=*/options.tap != nullptr,
                  options.profiler != nullptr ? options.profiler->trace() : nullptr);
    // A tapped pass never waits on the GPU.
    how.samples = options.tap == nullptr ? split->encoder_samples() : nullptr;
  } else if (rows > MetalOps::kHalfInputRows) {
    how.encoding = Encoding::kApart;
    how.samples = encoder_samples_.get();
  }
  CommandStream stream(gpu_.queue(), how);
  // A tap reads the matmul inputs, and without a final norm the head's input is the residual.
  const bool half_inputs = rows <= MetalOps::kHalfInputRows && options.tap == nullptr &&
                           options.offload == nullptr && plan_.arch.final_norm;
  MetalOps ops(stream, kernels_, weights_, half_inputs);
  Status st = encode(stream, ops, s, rows, {pos0, options.carry, {s.tokens}, {s.logits}}, options,
                     split ? &*split : nullptr);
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

// Encodes one chunk of a pass, layer by layer: the only place that knows the order of a layer's
// parts. Chunks that share buffers take turns with layer().
//
// A layer is a sequence of steps, one for each sub-block it has: "x += pending; xn = norm(x);
// block(xn) -> out". `pending_` says whether `out` still has to be added to x, which the norm of
// the next step (of the next layer, or of the output head) does in the same dispatch. A step
// reads `out` in its norm and writes it only after, in the Block, and nothing but the Block
// writes it: so a mixer can follow a mixer, or an FFN an FFN, without a second buffer.
class GpuForward::Lane {
 public:
  // Rows [first, first + rows) of the pass, its `index`-th chunk.
  struct Chunk {
    uint32_t index = 0;
    uint32_t first = 0;
    uint32_t rows = 0;
    const SideBuffers* side = nullptr;  // instead of those of the GpuState
    bool last = true;                   // the last row is that of the pass
  };
  // Who helps the GPU, one at most: a unit for matrix products, or one for whole parts of layers.
  struct Helper {
    blocks::ProductUnit* unit = nullptr;
    AneOffload::Pass* split = nullptr;
  };
  Lane(const ExecutionPlan& plan, const GpuState& s, const Chunk& c, const PassIo& pass,
       const RunOptions& options, CommandStream& stream, MetalOps& ops, const Helper& helper)
      : plan_(plan),
        s_(s),
        c_(c),
        pass_(pass),
        tap_(options.tap),
        out_rows_(options.logits == Logits::kAll              ? c.rows
                  : options.logits == Logits::kLast && c.last ? 1
                                                              : 0),
        stream_(stream),
        ops_(ops),
        helper_(helper),
        x_(row(BufView{s.x}, c.first)),
        out_(row(BufView{s.block_out}, c.first)),
        xn_{c.side != nullptr ? c.side->xn.get() : s.xn},
        scratch_{c.side != nullptr ? c.side->scratch.get() : s.scratch},
        logits_(pass.logits.f32_at(
            options.logits == Logits::kAll ? uint64_t{c.first} * plan.arch.vocab_size : 0)) {}

  Status embed() {
    ops_.embed(pass_.tokens.bytes_at(c_.first * sizeof(int32_t)), plan_.tok_embd,
               plan_.arch.vocab_size, x_, c_.rows, H_);
    return tap("embd", x_, c_.rows);
  }

  // The chunk's rows are encoded through the sub-blocks of the layer when this returns.
  Status layer(uint32_t li) {
    const auto& L = plan_.layers[li];
    if (L.mixer != nullptr) {
      if (auto st = mixer(li); !st.is_ok()) {
        return st;
      }
    }
    if (L.ffn != nullptr) {
      if (auto st = ffn(li); !st.is_ok()) {
        return st;
      }
    }
    if (tap_ != nullptr) {
      // A tap reads x between layers, so it gets the separate add.
      ops_.add(x_, out_, c_.rows * H_);  // the tap point waits for it
      pending_ = false;
      return tap("layers." + std::to_string(li) + ".out", x_, c_.rows);
    }
    // Now rather than when the next mixer needs it: the GPU has the other chunk to do first.
    if (shared_ == nullptr) {
      start_projection(li + 1);
    }
    return Status::ok();
  }

  Status head() {
    if (auto st = finish_shared(); !st.is_ok() || out_rows_ == 0) {
      return st;
    }
    const auto& a = plan_.arch;
    const uint32_t first = c_.rows - out_rows_;
    BufView in = row(x_, first);
    if (!a.final_norm) {
      if (std::exchange(pending_, false)) {
        ops_.add(in, row(out_, first), out_rows_ * H_);
      }
    } else {
      norm_input(plan_.output_norm, first);
      in = xn_;
      if (auto st = tap("output_norm", xn_, out_rows_); !st.is_ok()) {
        return st;
      }
    }
    ops_.matmul(in, plan_.lm_head, logits_, out_rows_, a.vocab_size, H_);
    return Status::ok();
  }

 private:
  Status mixer(uint32_t li) {
    if (auto st = finish_shared(); !st.is_ok()) {
      return st;
    }
    const auto& L = plan_.layers[li];
    auto io = this->io(li, s_.layer_state[li].layout.mixer);
    start_projection(li);  // unless the layer before has done it
    if (std::exchange(projecting_, false)) {
      if (auto st = helper_.split->end(stream_, ops_, io.scratch, c_.index, /*whole=*/true);
          !st.is_ok()) {
        return st;
      }
      io.projected = true;
    } else {
      norm_input(L.attn_norm, 0);
    }
    L.mixer->encode(ops_, io);
    pending_ = true;
    return tap_ == nullptr ? Status::ok()
                           : tap("layers." + std::to_string(li) + ".attn_out", out_, c_.rows);
  }

  Status ffn(uint32_t li) {
    const auto& L = plan_.layers[li];
    // Rows that the FFN skips. The last mixer has to see every row, for its state, but nothing
    // reads the other rows after it. A tap reads whole layers.
    const bool trims =
        tap_ == nullptr && li + 1 == plan_.layers.size() && !L.ffn->footprint().stateful();
    const uint32_t skip = trims ? c_.rows - out_rows_ : 0;
    if (skip == c_.rows) {
      return Status::ok();
    }
    auto io = this->io(li, s_.layer_state[li].layout.ffn);
    io.in = xn_;
    io.rows -= skip;
    io.pos0 += skip;
    io.out = row(out_, skip);
    norm_input(L.ffn_norm, skip);
    auto* const split = helper_.split;
    if (split != nullptr && L.ffn_shared && skip == 0 &&
        split->covers(*L.ffn_shared, li, c_.rows)) {
      if (*L.ffn_shared == format::AnePart::kExperts) {
        const auto [probs, stride] = split->expert_rows(c_.index);
        L.ffn_gpu_share->route(ops_, io, probs, stride);
      }
      split->begin(stream_, ops_, xn_, *L.ffn_shared, li, c_.index, c_.rows);
      shared_ = &L;
      if (L.ffn_gpu_share != nullptr) {
        L.ffn_gpu_share->encode(ops_, io);
      }
    } else {
      L.ffn->encode(ops_, io);
    }
    pending_ = true;
    if (tap_ == nullptr) {
      return Status::ok();
    }
    if (auto st = finish_shared(); !st.is_ok()) {
      return st;
    }
    const std::string name = "layers." + std::to_string(li) + ".ffn_out";
    if (auto st = tap(name, out_, c_.rows); !st.is_ok()) {
      return st;
    }
    if (const auto r = L.ffn->routes(io); r.per_token != 0) {
      const auto* at = static_cast<const uint8_t*>(r.chosen.buf->contents()) + r.chosen.offset;
      tap_->on_routes({reinterpret_cast<const uint32_t*>(at), size_t{c_.rows} * r.per_token},
                      r.per_token, r.experts);
    }
    return Status::ok();
  }

  [[nodiscard]] BufView row(BufView v, uint32_t r) const {
    return v.f32_at(static_cast<uint64_t>(r) * H_);
  }
  Status tap(const std::string& name, BufView v, uint32_t rows) {
    return tap_point(stream_, tap_, name, v, rows, H_);
  }

  // Of one of the layer's Blocks, `block` being its place in the layer's state.
  [[nodiscard]] blocks::BlockIo io(uint32_t li, const BlockState& block) const {
    const LayerState& held = s_.layer_state[li];
    // The first chunk leaves the recurrent state in the slot that the others go on with.
    const auto carry = [&](uint32_t slot) {
      return BufView{held.buffer}.bytes_at(held.layout.carry_offset +
                                           slot * held.layout.carry_stride + block.carry_offset);
    };
    return {.in = xn_,
            .out = out_,
            .scratch = scratch_,
            .state = BufView{held.buffer}.bytes_at(block.offset),
            .carry_in = carry(c_.index == 0 ? pass_.carry.in : pass_.carry.out),
            .carry_out = carry(pass_.carry.out),
            .rope_inv_freq = BufView{s_.rope_inv_freq}.f32_at(plan_.layers[li].rope_offset),
            .rows = c_.rows,
            .pos0 = pass_.pos0 + c_.first,
            .state_capacity = block.capacity,
            .unit = helper_.unit};
  }

  // xn = norm(x) for the rows from `skip` on, after the add of what the step before left in `out`
  // (merged into the norm: one dispatch less than a separate add). Whatever it read is free to be
  // written again once this is encoded.
  void norm_input(const format::WeightRef& norm, uint32_t skip) {
    const uint32_t rows = c_.rows - skip;
    if (std::exchange(pending_, false)) {
      ops_.add_rmsnorm(row(x_, skip), row(out_, skip), xn_, norm, norm_, rows, H_);
    } else {
      ops_.rmsnorm(row(x_, skip), xn_, norm, norm_, rows, H_);
    }
  }

  // Has the Neural Engine run the input projection of a layer's mixer, if it can.
  void start_projection(uint32_t li) {
    auto* const split = helper_.split;
    if (split == nullptr || projecting_ || li == plan_.layers.size() ||
        !plan_.layers[li].mixer_projected || !split->covers(format::AnePart::kQkv, li, c_.rows)) {
      return;
    }
    norm_input(plan_.layers[li].attn_norm, 0);
    split->begin(stream_, ops_, xn_, format::AnePart::kQkv, li, c_.index, c_.rows);
    projecting_ = true;
  }

  // Collects the Neural Engine's part of `out`.
  Status finish_shared() {
    if (shared_ == nullptr) {
      return Status::ok();
    }
    const bool whole = std::exchange(shared_, nullptr)->ffn_gpu_share == nullptr;
    return helper_.split->end(stream_, ops_, out_, c_.index, whole);
  }

  const ExecutionPlan& plan_;
  const GpuState& s_;
  const Chunk c_;
  const PassIo pass_;
  ForwardTap* const tap_;
  const uint32_t H_ = plan_.arch.hidden;
  const NormSpec norm_{plan_.arch.norm.eps, plan_.arch.norm.offset};
  const uint32_t out_rows_;  // that the output head reads
  CommandStream& stream_;
  MetalOps& ops_;
  const Helper helper_;
  const BufView x_, out_, xn_, scratch_, logits_;
  bool pending_ = false;               // out still has to be added to x
  const LayerPlan* shared_ = nullptr;  // whose Neural Engine result is still missing in out
  bool projecting_ = false;  // the Neural Engine has the input projection of the next mixer to run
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
  const auto stream = [&](uint32_t lane) {
    return CommandStream(gpu_.queue(), {.encoding = Encoding::kShared,
                                        // A tapped pass never waits on the GPU.
                                        .samples = tapped ? nullptr : pass.encoder_samples(lane),
                                        .profiler = options.profiler,
                                        .order = both,
                                        .index = lane,
                                        .log = gpu_.command_log()});
  };
  CommandStream streams[kLanes] = {stream(0), stream(1)};
  std::optional<MetalOps> ops[kLanes];
  std::optional<Lane> lanes[kLanes];
  for (uint32_t i = 0; i < count; ++i) {
    const Lane::Chunk chunk{.index = i,
                            .first = i == 0 ? 0 : first_rows,
                            .rows = i == 0 ? first_rows : rows - first_rows,
                            .side = i == 0 ? nullptr : &options.products->side(),
                            .last = i + 1 == count};
    ops[i].emplace(streams[i], kernels_, weights_);
    lanes[i].emplace(plan_, s, chunk, PassIo{pos0, options.carry, {s.tokens}, {s.logits}}, options,
                     streams[i], *ops[i], Lane::Helper{.unit = pass.unit(i, streams[i])});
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
        if (auto st = lanes[i]->layer(li); !st.is_ok()) {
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
  CommandStream stream(gpu_.queue(), {.side_by_side = side_by_side_ != 0,
                                      .layers_per_cb = layers_per_cb,
                                      .log = gpu_.command_log()});
  MetalOps ops(stream, kernels_, weights_, plan_.arch.final_norm);
  ops.sample(step.logits_in, {s.sample_scratch}, step.token_slot, step.sample);
  const Status st =
      encode(stream, ops, s, 1, {pos0, step.carry, step.token_slot, step.logits_out}, {}, nullptr);
  stream.submit(out);
  return st;
}

Status GpuForward::encode(CommandStream& stream, MetalOps& ops, const GpuState& s, uint32_t rows,
                          const PassIo& pass, const RunOptions& options,
                          AneOffload::Pass* split) const {
  std::optional<Lane> chunks[kPassChunks];
  uint32_t count = 0;
  for (uint32_t first = 0; first < rows; ++count) {
    const uint32_t left = rows - first;
    const uint32_t n = options.chunk_rows != 0 ? std::min(left, options.chunk_rows) : left;
    chunks[count].emplace(plan_, s,
                          Lane::Chunk{.index = count, .first = first, .rows = n, .last = n == left},
                          pass, options, stream, ops, Lane::Helper{.split = split});
    first += n;
  }
  const std::span lanes(chunks, count);
  for (auto& lane : lanes) {
    if (auto st = lane->embed(); !st.is_ok()) {
      return st;
    }
  }
  for (uint32_t li = 0; li < plan_.layers.size(); ++li) {
    for (auto& lane : lanes) {
      if (auto st = lane->layer(li); !st.is_ok()) {
        return st;
      }
      stream.split_point();
    }
  }
  for (auto& lane : lanes) {
    if (auto st = lane->head(); !st.is_ok()) {
      return st;
    }
  }
  return Status::ok();
}

}  // namespace sydrix::runtime
