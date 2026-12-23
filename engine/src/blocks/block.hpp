#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "backends/metal/ops.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"
#include "format/weight_ref.hpp"

namespace sydrix::blocks {

// Every Block kind the engine implements; the registry (registry.cpp) maps descriptor kinds to
// them. A test-side CPU reference may switch on this to reach a Block's parameters.
enum class BlockKind : uint8_t { kGqa, kDenseSwiglu, kMoe };

// What a Block needs from the rest of the engine, declared once at load (ADR-006 decision 7 ①).
// StatePool allocates from the sum / max over all Blocks; the Block lays out its own regions.
struct BlockFootprint {
  // Persistent state per context position (a KV cache). Fixed-size recurrent state (SSM, P6)
  // becomes another field.
  uint64_t state_bytes_per_position = 0;
  // Its layout: state_bytes_per_position / state_run_bytes arrays, one after another, each
  // [BlockIo::state_capacity, state_run_bytes], with position p at p % state_capacity. Lets the
  // engine copy the state of a range of positions (ADR-009).
  uint64_t state_run_bytes = 0;
  // How many of the latest positions the Block reads, the current one included; 0 = all of them.
  // The engine decides how many more it keeps (ADR-016).
  uint32_t state_window = 0;
  // Temporaries: per token of a forward chunk, and whatever its length. One scratch region is
  // shared by every Block, since Blocks run one after another.
  uint64_t scratch_bytes_per_row = 0;
  uint64_t scratch_bytes_fixed = 0;
  // Rotary table the Block reads (rotary_dim 0 = none).
  core::RopeDesc rope;
};

// Binds the tensors a Block needs (canonical names, arch-descriptor.md §5) to their place in the
// mapped file; fails with kFormat for missing or mis-shaped tensors.
class WeightBinder {
 public:
  virtual Status vector(const std::string& name, uint64_t length, format::WeightRef& out) = 0;
  virtual Status matrix(const std::string& name, uint64_t rows, uint64_t cols,
                        format::MatrixRef& out) = 0;
  // A matrix that is kept in f32.
  virtual Status f32_matrix(const std::string& name, uint64_t rows, uint64_t cols,
                            format::WeightRef& out) = 0;
  // `n_experts` matrices [rows, cols] stacked in one tensor.
  virtual Status experts(const std::string& name, uint32_t n_experts, uint32_t rows, uint32_t cols,
                         format::MatrixUse use, format::MatrixPart& out) = 0;
  // Files the shapes of the parts of `m`, a [rows, cols] window of matrices bound before.
  virtual void window(uint64_t rows, uint64_t cols, format::MatrixRef& m) = 0;
  // Files an attention head geometry under its index, so that kernels are compiled for it.
  virtual void heads(format::HeadShape& h) = 0;

 protected:
  ~WeightBinder() = default;
};

// Another compute unit that takes matrix products off the GPU while a pass runs (ADR-015). A Block
// offers its products in the order in which it needs them; what the unit declines runs on the GPU.
class ProductUnit {
 public:
  // out[rows, n] = in[rows, k] . W^T, unless it returns false.
  virtual bool product(backends::metal::MetalOps& ops, backends::metal::BufView in,
                       const format::MatrixRef& w, backends::metal::BufView out, uint32_t rows,
                       uint32_t n, uint32_t k) = 0;
  // Around the commands that use the Block's state: another chunk of the same prompt may be encoded
  // next to this one.
  virtual void begin_state() = 0;
  virtual void end_state() = 0;
  // Whether it takes entries of the busiest experts of a chunk, and then how many (spec.picks,
  // spec.pick_tokens). moe_sort(), begin_experts(), the GPU's own part, end_experts().
  virtual bool pick_experts(backends::metal::MoeSpec& spec) = 0;
  virtual void begin_experts(backends::metal::MetalOps& ops, backends::metal::BufView in,
                             const format::MatrixPart& gate_up, const format::MatrixPart& down,
                             const backends::metal::MoeRouting& r,
                             const backends::metal::MoeSpec& spec, uint32_t rows) = 0;
  // Adds the unit's part to `out`.
  virtual void end_experts(backends::metal::MetalOps& ops, const backends::metal::MoeRouting& r,
                           backends::metal::BufView out, const backends::metal::MoeSpec& spec,
                           uint32_t rows) = 0;

 protected:
  ~ProductUnit() = default;
};

// Buffers of one Block invocation; rows tokens at positions pos0 ...
struct BlockIo {
  backends::metal::BufView in;             // [rows, hidden] f32, normed by the layer loop
  backends::metal::BufView out;            // [rows, hidden] f32, added to the residual after
  backends::metal::BufView scratch;        // what footprint() asks for
  backends::metal::BufView state;          // see BlockFootprint::state_run_bytes
  backends::metal::BufView rope_inv_freq;  // f32 [rotary_dim / 2]
  uint32_t rows = 0;
  uint32_t pos0 = 0;
  uint32_t state_capacity = 0;  // positions `state` holds
  // `scratch` starts with the product of `in` and the Block's input_projection() already.
  bool projected = false;
  ProductUnit* unit = nullptr;  // helps the GPU
};

// One mixer or FFN of a layer (ADR-005 B). The layer loop owns the pre-norm and the residual add;
// a Block maps its normed input to its output with MetalOps. Mixer and FFN Blocks share this one
// interface: the role only decides which registry table a kind is looked up in.
class Block {
 public:
  virtual ~Block() = default;
  [[nodiscard]] virtual BlockKind kind() const = 0;
  [[nodiscard]] virtual BlockFootprint footprint() const = 0;
  // Binds the Block's weights (called once at load). `layer`: what the names of the layer's tensors
  // start with, "layers.3." for example.
  virtual Status bind(WeightBinder& binder, const std::string& layer) = 0;
  virtual void encode(backends::metal::MetalOps& ops, const BlockIo& io) const = 0;
  // Outputs of the matrix that the Block multiplies its input with before anything else, for a
  // Block that takes this product from another compute unit (BlockIo::projected); 0 = it does not.
  [[nodiscard]] virtual uint32_t input_projection() const { return 0; }
  // For an FFN whose output is a sum over intermediate units: a Block over all but the last
  // `units` of them, on the same weights (called after bind()). Another compute unit adds the rest
  // (ADR-010). Null when nothing is left to compute. Its footprint is at most this Block's.
  virtual Result<std::unique_ptr<Block>> without_last_units(uint32_t /*units*/,
                                                            WeightBinder& /*binder*/) const {
    return Status(Code::kUnsupported, "this Block cannot be split by units");
  }
  // For an FFN of experts: a Block without the shares of `experts`, on the same weights (called
  // after bind()), which another compute unit adds. route() goes before every encode(), with the
  // same `io`. Its footprint is at most this Block's.
  virtual Result<std::unique_ptr<Block>> without_experts(
      std::span<const uint32_t> /*experts*/) const {
    return Status(Code::kUnsupported, "this Block has no experts");
  }
  // Of a Block made by without_experts(): chooses the experts of every token, and writes how likely
  // each of the missing ones is (0 if it is not chosen) to `rows`, f16 with one row of `stride`
  // elements per missing expert, for the unit that computes them.
  virtual void route(backends::metal::MetalOps& /*ops*/, const BlockIo& /*io*/,
                     backends::metal::BufView /*rows*/, uint32_t /*stride*/) const {}
};

}  // namespace sydrix::blocks
