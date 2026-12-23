#include "runtime/gpu_forward.hpp"

#include <algorithm>
#include <optional>
#include <string>
#include <utility>

namespace sydrix::runtime {

using backends::metal::AutoreleaseScope;
using backends::metal::BufView;
using backends::metal::ChipProfile;
using backends::metal::CommandStream;
using backends::metal::GpuTiming;
using backends::metal::Kernels;
using backends::metal::MetalDevice;
using backends::metal::MetalOps;
using backends::metal::NormSpec;
using backends::metal::PendingCbs;

namespace {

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

}  // namespace

Result<std::unique_ptr<GpuForward>> GpuForward::create(MetalDevice& gpu, const ExecutionPlan& plan,
                                                       MTL::Buffer* weights,
                                                       const ChipProfile& profile) {
  auto kernels = Kernels::load(gpu, profile, plan.matrix_shapes, plan.head_shapes);
  if (!kernels.is_ok()) {
    return kernels.status();
  }
  return std::unique_ptr<GpuForward>(new GpuForward(gpu, plan, weights, kernels.value(), profile));
}

Status GpuForward::run(const GpuState& s, uint32_t rows, uint32_t pos0, const RunOptions& options,
                       GpuTiming& timing) const {
  const uint32_t chunk_rows = options.chunk_rows != 0 ? options.chunk_rows : rows;
  const bool one_chunk = rows <= chunk_rows;
  if (rows == 0 || std::min(rows, chunk_rows) > s.max_rows || rows > kPassChunks * chunk_rows ||
      (options.logits == Logits::kAll && rows > s.max_logit_rows) ||
      ((options.logits == Logits::kAll || options.tap != nullptr) && !one_chunk) ||
      pos0 + rows > s.max_ctx) {
    return {Code::kInternal, "GpuForward::run: rows/positions exceed the StatePool"};
  }
  AutoreleaseScope pool;  // outlives `stream`, whose command buffers are autoreleased
  CommandStream stream(gpu_.queue(), options.tap == nullptr ? options.layers_per_cb : 0,
                       options.profiler);
  MetalOps ops(stream, kernels_, weights_, profile_);
  std::optional<FfnOffload::Pass> split;
  if (options.offload != nullptr) {
    split.emplace(*options.offload, /*stepwise=*/options.tap != nullptr,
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

Status GpuForward::submit_sampled(const GpuState& s, const SampledStep& step, uint32_t pos0,
                                  uint32_t layers_per_cb, PendingCbs& out) const {
  if (pos0 + 1 > s.max_ctx) {
    return {Code::kInternal, "GpuForward::submit_sampled: position exceeds the StatePool"};
  }
  AutoreleaseScope pool;  // the command buffers are autoreleased; `out` retains them
  CommandStream stream(gpu_.queue(), layers_per_cb);
  MetalOps ops(stream, kernels_, weights_, profile_);
  ops.sample(step.logits_in, {s.sample_scratch}, step.token_slot, step.sample);
  const Status st =
      encode(stream, ops, s, 1, pos0, {}, nullptr, step.token_slot, step.logits_out);
  stream.submit(out);
  return st;
}

Status GpuForward::encode(CommandStream& stream, MetalOps& ops, const GpuState& s, uint32_t rows,
                          uint32_t pos0, const RunOptions& options, FfnOffload::Pass* split,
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

  for (uint32_t li = 0; li < plan_.layers.size(); ++li) {
    const auto& L = plan_.layers[li];
    const BufView state{s.layer_state[li]};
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
                         .rope_inv_freq = {s.rope_inv_freq},
                         .rows = c.rows,
                         .pos0 = pos0 + c.first,
                         .max_ctx = s.max_ctx};

      // The residual add after a layer's FFN is merged into the next norm (one dispatch less per
      // layer); a tap reads x between layers, so it gets the separate add.
      if (c.ffn_pending) {
        ops.add_rmsnorm(cx, row(ffn_out, c.first), xn, L.attn_norm, norm, c.rows, H);
        c.ffn_pending = false;
      } else {
        ops.rmsnorm(cx, xn, L.attn_norm, norm, c.rows, H);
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
      io.state = state.bytes_at(L.mixer->footprint().state_bytes_per_position * s.max_ctx);
      ops.add_rmsnorm(row(cx, skip), row(mix_out, skip), xn, L.ffn_norm, norm, io.rows, H);
      if (split != nullptr && L.ffn_shared && skip == 0 && split->covers(li, c.rows)) {
        split->begin(stream, ops, xn, li, ci, c.rows);
        c.shared = &L;
        if (L.ffn_gpu_share != nullptr) {
          L.ffn_gpu_share->encode(ops, io);
        }
      } else {
        L.ffn->encode(ops, io);
      }

      if (tap == nullptr) {
        c.ffn_pending = true;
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
