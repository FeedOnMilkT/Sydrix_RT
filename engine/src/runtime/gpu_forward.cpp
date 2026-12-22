#include "runtime/gpu_forward.hpp"

#include <algorithm>
#include <optional>
#include <string>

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
  if (rows == 0 || rows > s.max_rows || (options.all_logits && rows > s.max_logit_rows) ||
      pos0 + rows > s.max_ctx) {
    return {Code::kInternal, "GpuForward::run: rows/positions exceed the StatePool"};
  }
  AutoreleaseScope pool;  // outlives `stream`, whose command buffers are autoreleased
  CommandStream stream(gpu_.queue(), options.tap == nullptr ? options.layers_per_cb : 0,
                       options.profiler);
  MetalOps ops(stream, kernels_, weights_, profile_);
  std::optional<FfnOffload::Pass> split;
  if (options.offload != nullptr) {
    if (rows != options.offload->tokens()) {
      return {Code::kInternal, "GpuForward::run: wrong row count for the Neural Engine"};
    }
    split.emplace(*options.offload, /*stepwise=*/options.tap != nullptr);
  }
  Status st = encode(stream, ops, s, rows, pos0, options.all_logits, options.tap,
                     split ? &*split : nullptr, {s.tokens}, {s.logits});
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
      encode(stream, ops, s, 1, pos0, false, nullptr, nullptr, step.token_slot, step.logits_out);
  stream.submit(out);
  return st;
}

Status GpuForward::encode(CommandStream& stream, MetalOps& ops, const GpuState& s, uint32_t rows,
                          uint32_t pos0, bool all_logits, ForwardTap* tap, FfnOffload::Pass* split,
                          BufView tokens, BufView logits) const {
  const auto& a = plan_.arch;
  const uint32_t H = a.hidden;
  const NormSpec norm{a.norm.eps, a.norm.offset};
  const BufView x{s.x};
  const BufView xn{s.xn};
  const BufView mix_out{s.mix_out};
  const BufView ffn_out{s.ffn_out};

  ops.embed(tokens, plan_.tok_embd, a.vocab_size, x, rows, H);
  if (auto st = tap_point(stream, tap, "embd", x, rows, H); !st.is_ok()) {
    return st;
  }

  // Output head: last row only, or every row for teacher-forced evaluation. The last mixer has to
  // see every row (it fills the KV cache), but nothing reads the other rows after it, so the last
  // FFN runs on the output rows alone; its result then starts at row 0 of ffn_out. A tap reads
  // whole layers.
  const uint32_t out_rows = all_logits ? rows : 1;
  const uint64_t head_row = static_cast<uint64_t>(rows - out_rows) * H;
  const BufView head_x = x.f32_at(head_row);
  const auto trims_rows = [&](const LayerPlan& l) {
    return tap == nullptr && &l == &plan_.layers.back() &&
           l.ffn->footprint().state_bytes_per_position == 0;
  };
  BufView head_ffn = ffn_out.f32_at(head_row);

  // The residual add after a layer's FFN is merged into the next norm (one dispatch less per
  // layer); a tap reads x between layers, so it gets the separate add.
  bool ffn_pending = false;
  for (uint32_t li = 0; li < plan_.layers.size(); ++li) {
    const auto& L = plan_.layers[li];
    const BufView state{s.layer_state[li]};
    blocks::BlockIo io{.in = xn,
                       .out = mix_out,
                       .scratch = {s.scratch},
                       .state = state,
                       .rope_inv_freq = {s.rope_inv_freq},
                       .rows = rows,
                       .pos0 = pos0,
                       .max_ctx = s.max_ctx};

    if (ffn_pending) {
      ops.add_rmsnorm(x, ffn_out, xn, L.attn_norm, norm, rows, H);
      ffn_pending = false;
    } else {
      ops.rmsnorm(x, xn, L.attn_norm, norm, rows, H);
    }
    L.mixer->encode(ops, io);

    io.out = ffn_out;
    io.state = state.bytes_at(L.mixer->footprint().state_bytes_per_position * s.max_ctx);
    if (trims_rows(L)) {
      io.rows = out_rows;
      io.pos0 = pos0 + rows - out_rows;
      ops.add_rmsnorm(head_x, mix_out.f32_at(head_row), xn, L.ffn_norm, norm, out_rows, H);
      head_ffn = ffn_out;
    } else {
      ops.add_rmsnorm(x, mix_out, xn, L.ffn_norm, norm, rows, H);
    }
    if (split != nullptr && L.ffn_gpu_share != nullptr && split->covers(li) && !trims_rows(L)) {
      split->begin(stream, ops, xn, li);
      L.ffn_gpu_share->encode(ops, io);
      if (auto st = split->end(stream, ops, ffn_out); !st.is_ok()) {
        return st;
      }
    } else {
      L.ffn->encode(ops, io);
    }

    if (tap == nullptr) {
      ffn_pending = true;
      stream.split_point();
    } else {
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

  BufView head_in = head_x;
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
