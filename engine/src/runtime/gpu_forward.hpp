#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

#include "backends/metal/chip_profile.hpp"
#include "backends/metal/command_stream.hpp"
#include "backends/metal/kernels.hpp"
#include "backends/metal/metal_device.hpp"
#include "backends/metal/ops.hpp"
#include "core/status.hpp"
#include "runtime/execution_plan.hpp"
#include "runtime/ffn_offload.hpp"

namespace sydrix::runtime {

// Debug/test hook: receives intermediate activations (f32, row-major) after the GPU has finished
// them. Names follow the golden dumps: "embd", "layers.{i}.attn_out", "layers.{i}.ffn_out",
// "layers.{i}.out", "output_norm". Every tap point ends the command buffer and waits for it.
class ForwardTap {
 public:
  virtual ~ForwardTap() = default;
  virtual void on_tensor(std::string_view name, const float* data, uint32_t rows,
                         uint32_t width) = 0;
};

// Token slots of a pipelined generate(): step i samples into slot i % kGenSlots and its forward
// embeds from there, so the two steps in flight never share a slot. A slot is kGenSlotWords int32
// wide: word 0 is the token (room for the several tokens a speculative step may accept).
inline constexpr uint32_t kGenSlots = 2;
inline constexpr uint32_t kGenSlotWords = 4;

// Chunks one pass can take through the layers side by side (RunOptions::chunk_rows).
inline constexpr uint32_t kPassChunks = backends::ane::kSlots;

// Per-session GPU buffers, all allocated once by StatePool. What outlives the work on one chunk in
// a layer holds the rows of a whole pass (pass_rows = kPassChunks * max_rows), the other
// activations those of one chunk; logits hold max_logit_rows rows of vocab_size.
struct GpuState {
  MTL::Buffer* tokens = nullptr;          // int32 [pass_rows]
  MTL::Buffer* x = nullptr;               // residual [pass_rows, hidden]
  MTL::Buffer* xn = nullptr;              // normed [max_rows, hidden]
  MTL::Buffer* mix_out = nullptr;         // mixer output [max_rows, hidden]
  MTL::Buffer* ffn_out = nullptr;         // ffn output [pass_rows, hidden]
  MTL::Buffer* scratch = nullptr;         // Block scratch, max_rows * plan.scratch_bytes_per_row
  MTL::Buffer* logits = nullptr;          // [max_logit_rows, vocab]
  MTL::Buffer* logits_alt = nullptr;      // [vocab]: generate() alternates with logits row 0
  MTL::Buffer* gen_tokens = nullptr;      // int32 [kGenSlots * kGenSlotWords]: sampled tokens
  MTL::Buffer* sample_scratch = nullptr;  // SdxCand [SDX_SAMPLE_GROUPS * SDX_SAMPLE_MAX_K]
  MTL::Buffer* rope_inv_freq = nullptr;   // f32 [plan.rotary_dim / 2]
  std::span<MTL::Buffer* const> layer_state;  // per layer; null when its Blocks keep no state
  uint32_t max_ctx = 0;   // allocated positions, at least the context of the session
  uint32_t max_rows = 0;  // of one chunk
  uint32_t max_logit_rows = 0;
};

enum class Logits : uint8_t { kNone, kLast, kAll };

// How one GpuForward::run() call executes; only `offload` changes the results.
struct RunOptions {
  Logits logits = Logits::kLast;
  // Rows per chunk, 0 = all in one. The chunks of a pass take turns in every layer, which gives the
  // Neural Engine work for one of them while the GPU computes the attention of the other. A tap or
  // Logits::kAll needs a single chunk.
  uint32_t chunk_rows = 0;
  ForwardTap* tap = nullptr;   // disables command buffer splitting
  uint32_t layers_per_cb = 0;  // commit every N layers (0 = one command buffer)
  backends::metal::OpProfiler* profiler = nullptr;
  // Shares the FFNs of the chunks it takes with the Neural Engine. The results differ slightly
  // (f16 and re-quantized weights).
  FfnOffload* offload = nullptr;
};

// One step of generate(): draw a token from `logits_in` on the GPU, then run that token.
struct SampledStep {
  backends::metal::BufView logits_in;   // the row the token is drawn from
  backends::metal::BufView token_slot;  // the draw is written here (word 0) and embedded from here
  backends::metal::BufView logits_out;  // receives the logits of the drawn token (row 0)
  SdxSampleParams sample;
};

// Runs the ExecutionPlan on the GPU: embedding, then per layer
// { norm; mixer; add; norm; ffn; add }, then the output head. Model structure lives in the Blocks,
// kernels and launch geometry in MetalOps. Immutable after creation, so sessions share it.
class GpuForward {
 public:
  static Result<std::unique_ptr<GpuForward>> create(backends::metal::MetalDevice& gpu,
                                                    const ExecutionPlan& plan, MTL::Buffer* weights,
                                                    const backends::metal::ChipProfile& profile);

  // Runs `rows` tokens (already written to state.tokens) at positions pos0 ... and writes the
  // wanted logits to state.logits: of the last token to row 0, or of every token (rows must then
  // be <= max_logit_rows). Blocks until the GPU is done; adds the pass to `timing`.
  Status run(const GpuState& state, uint32_t rows, uint32_t pos0, const RunOptions& options,
             backends::metal::GpuTiming& timing) const;

  // One single-token step with GPU sampling in front, committed without waiting: `out` takes the
  // command buffers. The step reads its token from the GPU, so it may be submitted while the step
  // that produced `step.logits_in` is still running (command buffers of a queue run in order).
  // layers_per_cb as in RunOptions. Pair with CommandStream::wait() in an AutoreleaseScope.
  Status submit_sampled(const GpuState& state, const SampledStep& step, uint32_t pos0,
                        uint32_t layers_per_cb, backends::metal::PendingCbs& out) const;

 private:
  GpuForward(backends::metal::MetalDevice& gpu, const ExecutionPlan& plan, MTL::Buffer* weights,
             const backends::metal::Kernels& kernels, const backends::metal::ChipProfile& profile)
      : gpu_(gpu), plan_(plan), weights_(weights), kernels_(kernels), profile_(profile) {}

  // Encodes the whole pass reading its tokens from `tokens` and writing logits to `logits`. The
  // caller ends the stream; only a tap syncs it in between.
  Status encode(backends::metal::CommandStream& stream, backends::metal::MetalOps& ops,
                const GpuState& s, uint32_t rows, uint32_t pos0, const RunOptions& options,
                FfnOffload::Pass* split, backends::metal::BufView tokens,
                backends::metal::BufView logits) const;

  backends::metal::MetalDevice& gpu_;
  const ExecutionPlan& plan_;
  MTL::Buffer* weights_;
  backends::metal::Kernels kernels_;
  backends::metal::ChipProfile profile_;
};

}  // namespace sydrix::runtime
