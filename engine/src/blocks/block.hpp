#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "backends/metal/ops.hpp"
#include "core/status.hpp"
#include "format/weight_ref.hpp"

namespace sydrix::blocks {

// Every Block kind the engine implements; the registry (registry.cpp) maps descriptor kinds to
// them. A test-side CPU reference may switch on this to reach a Block's parameters.
enum class BlockKind : uint8_t { kGqa, kDenseSwiglu };

// What a Block needs from the rest of the engine, declared once at load (ADR-006 decision 7 ①).
// StatePool allocates from the sum / max over all Blocks; the Block lays out its own regions.
struct BlockFootprint {
  // Persistent state per context position (a KV cache). Fixed-size recurrent state (SSM, P6)
  // becomes another field.
  uint64_t state_bytes_per_position = 0;
  // Its layout: state_bytes_per_position / state_run_bytes arrays, one after another, each
  // [max_ctx, state_run_bytes]. Lets the engine copy the state of a range of positions (ADR-009).
  uint64_t state_run_bytes = 0;
  // Temporaries per token of a forward chunk (MoE routing buffers in P5 go here too). One scratch
  // region is shared by every Block, since Blocks run one after another.
  uint64_t scratch_bytes_per_row = 0;
  // Rotary table the Block reads (0 = none); every Block of a model must agree.
  uint32_t rotary_dim = 0;
};

// Binds the tensors a Block needs (canonical names, arch-descriptor.md §5) to their place in the
// mapped file; fails with kFormat for missing or mis-shaped tensors.
class WeightBinder {
 public:
  virtual Status vector(const std::string& name, uint64_t length, format::WeightRef& out) = 0;
  virtual Status matrix(const std::string& name, uint64_t rows, uint64_t cols,
                        format::MatrixRef& out) = 0;
  // Files the shapes of the parts of `m`, a [rows, cols] window of matrices bound before.
  virtual void window(uint64_t rows, uint64_t cols, format::MatrixRef& m) = 0;
  // Files an attention head geometry under its index, so that kernels are compiled for it.
  virtual void heads(format::HeadShape& h) = 0;

 protected:
  ~WeightBinder() = default;
};

// Buffers of one Block invocation; rows tokens at positions pos0 ...
struct BlockIo {
  backends::metal::BufView in;             // [rows, hidden] f32, normed by the layer loop
  backends::metal::BufView out;            // [rows, hidden] f32, added to the residual after
  backends::metal::BufView scratch;        // footprint().scratch_bytes_per_row * rows bytes
  backends::metal::BufView state;          // footprint().state_bytes_per_position * max_ctx
  backends::metal::BufView rope_inv_freq;  // f32 [rotary_dim / 2]
  uint32_t rows = 0;
  uint32_t pos0 = 0;
  uint32_t max_ctx = 0;
};

// One mixer or FFN of a layer (ADR-005 B). The layer loop owns the pre-norm and the residual add;
// a Block maps its normed input to its output with MetalOps. Mixer and FFN Blocks share this one
// interface: the role only decides which registry table a kind is looked up in.
class Block {
 public:
  virtual ~Block() = default;
  [[nodiscard]] virtual BlockKind kind() const = 0;
  [[nodiscard]] virtual BlockFootprint footprint() const = 0;
  // Binds the Block's weights for layer `layer` (called once at load).
  virtual Status bind(WeightBinder& binder, uint32_t layer) = 0;
  virtual void encode(backends::metal::MetalOps& ops, const BlockIo& io) const = 0;
  // For an FFN whose output is a sum over intermediate units: a Block over all but the last
  // `units` of them, on the same weights (called after bind()). Another compute unit adds the rest
  // (ADR-010). Null when nothing is left to compute. Its footprint is at most this Block's.
  virtual Result<std::unique_ptr<Block>> without_last_units(uint32_t /*units*/,
                                                            WeightBinder& /*binder*/) const {
    return Status(Code::kUnsupported, "this Block cannot be split by units");
  }
};

}  // namespace sydrix::blocks
