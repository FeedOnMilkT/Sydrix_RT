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
  const uint32_t chunk_rows =
      options.products != nullptr && options.chunk_rows != 0 ? options.chunk_rows : rows;
  if (rows == 0 || std::min(rows, chunk_rows) > s.max_rows || rows > kPassChunks * chunk_rows ||
      (options.logits == Logits::kAll && rows > s.max_logit_rows) ||
      (options.tap != nullptr && rows > chunk_rows) || pos0 + rows > s.max_ctx) {
    return {Code::kInternal, "GpuForward::run: rows/positions exceed the StatePool"};
  }
  if (options.products != nullptr) {
    return run_lanes(s, rows, pos0, options, timing);
  }
  AutoreleaseScope pool;  // outlives `stream`, whose command buffers are autoreleased
  StreamOptions how{.side_by_side = side_by_side_ != 0,
                    .layers_per_cb = options.tap == nullptr ? options.layers_per_cb : 0,
                    .profiler = options.profiler,
                    .log = gpu_.command_log()};
  if (rows > plan_.half_input_rows) {
    how.encoding = Encoding::kApart;
    how.samples = encoder_samples_.get();
  }
  CommandStream stream(gpu_.queue(), how);
  // A tap reads the matmul inputs, and without a final norm the head's input is the residual.
  const bool half_inputs =
      rows <= plan_.half_input_rows && options.tap == nullptr && plan_.arch.final_norm;
  MetalOps ops(stream, kernels_, weights_, half_inputs);
  Status st = encode(stream, ops, s, rows, {pos0, options.carry, {s.tokens}, {s.logits}}, options);
  if (const Status gpu = stream.sync(); st.is_ok()) {
    st = gpu;
  }
  timing.add(stream.timing());
  return st;
}

// Encodes one chunk of a pass, layer by layer: the only place that knows the order of a layer's
// parts.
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
  Lane(const ExecutionPlan& plan, const GpuState& s, const Chunk& c, const PassIo& pass,
       const RunOptions& options, CommandStream& stream, MetalOps& ops, blocks::ProductUnit* unit)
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
        unit_(unit),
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
    return Status::ok();
  }

  // Brings the recurrent state of the layer to where it was after the chunk's rows, from what an
  // earlier pass kept of them.
  void replay(uint32_t li) {
    const auto& L = plan_.layers[li];
    const auto& layout = s_.layer_state[li].layout;
    if (layout.mixer.carry_bytes != 0) {
      L.mixer->replay(ops_, io(li, layout.mixer));
    }
    if (layout.ffn.carry_bytes != 0) {
      L.ffn->replay(ops_, io(li, layout.ffn));
    }
  }

  Status head() {
    if (out_rows_ == 0) {
      return Status::ok();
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
    const auto& L = plan_.layers[li];
    norm_input(L.attn_norm, 0);
    L.mixer->encode(ops_, io(li, s_.layer_state[li].layout.mixer));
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
    io.rows -= skip;
    io.pos0 += skip;
    io.out = row(out_, skip);
    norm_input(L.ffn_norm, skip);
    L.ffn->encode(ops_, io);
    pending_ = true;
    if (tap_ == nullptr) {
      return Status::ok();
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
            .kept = kept(li, &block == &held.layout.ffn),
            .rope_inv_freq = BufView{s_.rope_inv_freq}.f32_at(plan_.layers[li].rope_offset),
            .rows = c_.rows,
            .pos0 = pass_.pos0 + c_.first,
            .state_capacity = block.capacity,
            .unit = unit_};
  }

  // Where the mixer or the FFN of a layer keeps its rows for replay(), if it does.
  [[nodiscard]] BufView kept(uint32_t li, bool ffn) const {
    const auto& L = plan_.layers[li];
    const auto bytes = [](const std::unique_ptr<blocks::Block>& b) {
      return b != nullptr ? b->footprint().kept_bytes_per_token : 0;
    };
    if (!pass_.keeps || bytes(ffn ? L.ffn : L.mixer) == 0) {
      return {};
    }
    return BufView{s_.kept}.bytes_at(s_.draft_rows * (L.kept_offset + (ffn ? bytes(L.mixer) : 0)));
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
  blocks::ProductUnit* const unit_;  // helps the GPU
  const BufView x_, out_, xn_, scratch_, logits_;
  bool pending_ = false;  // out still has to be added to x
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
                     streams[i], *ops[i], pass.unit(i, streams[i]));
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
      if (options.go_on != nullptr && !options.go_on->ask()) {
        return Status(Code::kInternal, "the pass was given up");
      }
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
      encode(stream, ops, s, 1, {pos0, step.carry, step.token_slot, step.logits_out}, {});
  stream.submit(out);
  return st;
}

Status GpuForward::submit(const GpuState& s, const DraftPass& pass, uint32_t layers_per_cb,
                          PendingCbs& out) const {
  if (pass.rows > s.draft_rows || pass.rewind.rows > s.draft_rows ||
      pass.pos0 + pass.rows > s.max_ctx || (pass.rows != 0 && pass.draws.size() > pass.rows) ||
      (pass.head.rows != 0 && (!plan_.draft_head || pass.head.rows > s.draft_rows))) {
    return {Code::kInternal, "GpuForward::submit: rows/positions exceed the StatePool"};
  }
  AutoreleaseScope pool;  // the command buffers are autoreleased; `out` retains them
  CommandStream stream(gpu_.queue(), {.side_by_side = side_by_side_ != 0,
                                      .layers_per_cb = layers_per_cb,
                                      .log = gpu_.command_log()});
  MetalOps ops(stream, kernels_, weights_, plan_.arch.final_norm);
  if (const auto& back = pass.rewind; back.rows != 0) {
    Lane lane(plan_, s, {.rows = back.rows},
              {.pos0 = back.pos0, .carry = back.carry, .keeps = true}, {}, stream, ops, nullptr);
    for (uint32_t li = 0; li < plan_.layers.size(); ++li) {
      lane.replay(li);
    }
  }
  if (pass.head.rows != 0) {
    encode_guesses(stream, ops, s, pass);
  }
  Status st = Status::ok();
  if (pass.rows != 0) {
    st = encode(stream, ops, s, pass.rows,
                {pass.pos0, pass.carry, pass.tokens, pass.logits, /*keeps=*/pass.rows > 1},
                {.logits = Logits::kAll});
  }
  for (size_t i = 0; i < pass.draws.size() && st.is_ok(); ++i) {
    ops.sample(pass.logits.f32_at(i * plan_.arch.vocab_size), {s.sample_scratch},
               pass.drawn.bytes_at(i * sizeof(int32_t)), pass.draws[i]);
  }
  stream.submit(out);
  return st;
}

// arch-descriptor.md §4.1, for a few rows and then for one after another.
void GpuForward::encode_guesses(CommandStream& stream, MetalOps& ops, const GpuState& s,
                                const DraftPass& pass) const {
  const DraftHead& head = *plan_.draft_head;
  const LayerPlan& layer = head.layer;
  const DraftHeadState& own = s.draft_head;
  const uint32_t H = plan_.arch.hidden;
  const NormSpec norm{plan_.arch.norm.eps, plan_.arch.norm.offset};
  const BufView x{own.x};
  const BufView hidden{own.hidden};
  const BufView xn{s.xn};
  MetalOps f32(stream, kernels_, weights_);  // for what is not a matmul input
  const auto io = [&](const BlockState& block, uint32_t rows, uint32_t pos0, BufView out) {
    return blocks::BlockIo{.in = xn,
                           .out = out,
                           .scratch = {s.scratch},
                           .state = BufView{own.layer.buffer}.bytes_at(block.offset),
                           .rope_inv_freq = BufView{s.rope_inv_freq}.f32_at(layer.rope_offset),
                           .rows = rows,
                           .pos0 = pos0,
                           .state_capacity = block.capacity};
  };

  f32.rmsnorm({s.x}, hidden, plan_.output_norm, norm, pass.head.rows, H);
  BufView tokens{own.tokens};
  uint32_t rows = pass.head.rows;
  uint32_t pos0 = pass.head.pos0;
  for (uint32_t guess = 1; guess < pass.rows; ++guess) {
    ops.embed(tokens, plan_.tok_embd, plan_.arch.vocab_size, x, rows, H);
    for (uint64_t r = 0; r < rows; ++r) {
      ops.rmsnorm(x.f32_at(r * H), ops.input_at({own.in}, 2 * r * H), head.embd_norm, norm, 1, H);
      ops.rmsnorm(hidden.f32_at(r * H), ops.input_at({own.in}, (2 * r + 1) * H), head.hidden_norm,
                  norm, 1, H);
    }
    ops.matmul({own.in}, head.proj, x, rows, H, 2 * H);
    ops.rmsnorm(x, xn, layer.attn_norm, norm, rows, H);
    layer.mixer->encode(ops, io(own.layer.layout.mixer, rows, pos0, {s.block_out}));

    // Nobody asks what follows the rows before the last.
    const uint64_t last = uint64_t{rows - 1} * H;
    const BufView x1 = x.f32_at(last);
    const BufView out1 = BufView{s.block_out}.f32_at(last);
    ops.add_rmsnorm(x1, out1, xn, layer.ffn_norm, norm, 1, H);
    layer.ffn->encode(ops, io(own.layer.layout.ffn, 1, pos0 + rows - 1, out1));
    ops.add_rmsnorm(x1, out1, xn, head.norm, norm, 1, H);
    if (guess + 1 < pass.rows) {
      f32.rmsnorm(x1, hidden, head.norm, norm, 1, H);
    }
    ops.matmul(xn, head.lm_head, {own.logits}, 1, head.vocab, H);
    const BufView guessed = pass.tokens.bytes_at(guess * sizeof(int32_t));
    ops.sample({own.logits}, {s.sample_scratch}, guessed, {.vocab = head.vocab, .k = 1});
    tokens = guessed;
    pos0 += rows;
    rows = 1;
  }
}

Status GpuForward::encode(CommandStream& stream, MetalOps& ops, const GpuState& s, uint32_t rows,
                          const PassIo& pass, const RunOptions& options) const {
  Lane lane(plan_, s, {.rows = rows}, pass, options, stream, ops, nullptr);
  if (auto st = lane.embed(); !st.is_ok()) {
    return st;
  }
  for (uint32_t li = 0; li < plan_.layers.size(); ++li) {
    if (auto st = lane.layer(li); !st.is_ok()) {
      return st;
    }
    stream.split_point();
  }
  return lane.head();
}

}  // namespace sydrix::runtime
