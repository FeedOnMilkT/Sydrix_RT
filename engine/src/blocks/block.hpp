#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "backends/metal/ops.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"
#include "format/weight_ref.hpp"

namespace sydrix::backends::metal {
struct MoeRouting;
struct MoeSpec;
}  // namespace sydrix::backends::metal

namespace sydrix::blocks {

// What a Block needs from the rest of the engine, declared once at load (ADR-006 decision 7 ①).
// StatePool allocates from the sum / max over all Blocks; the Block lays out its own regions.
struct BlockFootprint {
  // Persistent state per context position (a KV cache).
  uint64_t state_bytes_per_position = 0;
  // Its layout: state_bytes_per_position / state_run_bytes arrays, one after another, each
  // [BlockIo::state_capacity, state_run_bytes], with position p at p % state_capacity. Lets the
  // engine copy the state of a range of positions (ADR-009).
  uint64_t state_run_bytes = 0;
  // How many of the latest positions the Block reads, the current one included; 0 = all of them.
  // The engine decides how many more it keeps (ADR-016).
  uint32_t state_window = 0;
  // Recurrent state: of a fixed size, and that of all tokens so far. The Block reads it from
  // BlockIo::carry_in and writes the new one to carry_out, so that the engine can keep the old one
  // to go back to (ADR-018).
  uint64_t carry_bytes = 0;
  // What the Block can keep of every token of a pass (BlockIo::kept) to compute the recurrent state
  // after fewer of them with replay(), without its weights. 0: it cannot, so a model with this
  // Block takes no drafts (ADR-025).
  uint64_t kept_bytes_per_token = 0;
  // Tokens of a forward chunk from which on more of them make the Block no faster per token; 0 = as
  // many as suit any matrix. The engine may choose fewer.
  uint32_t full_speed_rows = 0;
  // Most tokens of a pass for which the Block takes its inputs as half (sdx_half_input.h), 2 to
  // MetalOps::kHalfInputRowsMax: the matmuls of such a pass read their weights once. A pass is
  // half only up to the least of all its Blocks.
  uint32_t half_input_rows = backends::metal::MetalOps::kHalfInputRows;
  // Rotary table the Block reads (rotary_dim 0 = none).
  core::RopeDesc rope;

  // Whether later tokens depend on what the Block computes for these.
  [[nodiscard]] bool stateful() const { return state_bytes_per_position != 0 || carry_bytes != 0; }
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
  // Matrices of one tensor that each multiply their part of a row (MetalOps::grouped_matmul()).
  virtual Status grouped(const std::string& name, const format::GroupedShape& shape,
                         format::MatrixPart& out) = 0;
  // Files an attention head geometry under its index, so that kernels are compiled for it.
  virtual void heads(format::HeadShape& h) = 0;
  // The Block calls these ops, so their kernels have to be loaded.
  virtual void uses(const backends::metal::OpFamily& ops) = 0;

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
  backends::metal::BufView in;       // [rows, hidden] f32, normed by the layer loop
  backends::metal::BufView out;      // [rows, hidden] f32, added to the residual after
  backends::metal::BufView scratch;  // at least Block::scratch_bytes(rows)
  backends::metal::BufView state;    // see BlockFootprint::state_run_bytes
  // BlockFootprint::carry_bytes each; at pos0 = 0 carry_in holds anything and stands for zeros. The
  // two may be the same.
  backends::metal::BufView carry_in;
  backends::metal::BufView carry_out;
  // BlockFootprint::kept_bytes_per_token for each of the rows; null if nobody will replay() them.
  backends::metal::BufView kept;
  backends::metal::BufView rope_inv_freq;  // f32 [rotary_dim / 2]
  uint32_t rows = 0;
  uint32_t pos0 = 0;
  uint32_t state_capacity = 0;  // positions `state` holds
  ProductUnit* unit = nullptr;  // helps the GPU
};

// The experts that a mixture sent every token to, those that take every token last.
struct Routes {
  backends::metal::BufView chosen;  // u32 [rows, per_token]
  uint32_t per_token = 0;           // 0 = the Block has no experts
  uint32_t experts = 0;             // that there are
};

// One mixer or FFN of a layer (ADR-005 B). The layer loop owns the pre-norm and the residual add;
// a Block maps its normed input to its output with MetalOps. Mixer and FFN Blocks share this one
// interface: the role only decides which registry table a kind is looked up in.
class Block {
 public:
  virtual ~Block() = default;
  // Its name, one for each class (kKind): part of what identifies a saved state, and how a
  // test-side CPU reference tells which Block it has.
  [[nodiscard]] virtual std::string_view kind() const = 0;
  [[nodiscard]] virtual BlockFootprint footprint() const = 0;
  // Binds the Block's weights (called once at load). `layer`: what the names of the layer's tensors
  // start with, "layers.3." for example.
  virtual Status bind(WeightBinder& binder, const std::string& layer) = 0;
  virtual void encode(backends::metal::MetalOps& ops, const BlockIo& io) const = 0;
  // Writes to carry_out the recurrent state after the first io.rows tokens of an earlier pass that
  // started at io.pos0 from the state in carry_in and left io.kept. in and out are not used. Only of
  // Blocks with kept_bytes_per_token.
  virtual void replay(backends::metal::MetalOps& /*ops*/, const BlockIo& /*io*/) const {}
  // Bytes of BlockIo::scratch that encode() of any chunk of 1 ... `rows` tokens, at any position,
  // may use. One scratch is shared by every Block, since Blocks run one after another. Comes from
  // the same layout function as the regions that encode() cuts.
  [[nodiscard]] virtual uint64_t scratch_bytes(uint32_t rows) const = 0;
  // Where encode() with the same `io` leaves its choice of experts, in the scratch. For tools.
  [[nodiscard]] virtual Routes routes(const BlockIo& /*io*/) const { return {}; }

 protected:
  // y[io.rows, n] = x[io.rows, k] . W^T, by the unit that helps the GPU if it takes it.
  static void product(backends::metal::MetalOps& ops, const BlockIo& io, backends::metal::BufView x,
                      const format::MatrixRef& w, backends::metal::BufView y, uint32_t n,
                      uint32_t k, backends::metal::Input input = backends::metal::Input::kMatmul) {
    if (io.unit == nullptr || !io.unit->product(ops, x, w, y, io.rows, n, k)) {
      ops.matmul(x, w, y, io.rows, n, k, input);
    }
  }
};

}  // namespace sydrix::blocks
