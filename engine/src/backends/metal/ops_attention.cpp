#include "backends/metal/ops_attention.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <string>
#include <vector>

#include "backends/metal/encode.hpp"
#include "common/sdx_shared.h"

namespace sydrix::backends::metal {

namespace {

// The defaults are measured on the M2 Pro with 16 GPU cores
// (docs/kb/decisions/bench-p2-gpu-m2pro.md).
struct AttentionTuning {
  // k_attention_decode: used up to this many query tokens. One simdgroup per this many keys scans
  // a query head, between the two bounds (wide heads lower the upper one, SDX_ATTN_MERGE_FLOATS).
  uint32_t decode_max_rows = 8;
  uint32_t decode_keys_per_sg = 16;
  uint32_t decode_min_sgs = 8;
  uint32_t decode_max_sgs = 32;
  // A single token takes k_attention_token_matrix instead of k_attention_token from this many keys
  // on, with about this many simdgroups on the whole GPU. Its second dispatch costs 20 us, so a
  // layer that only attends a short window is better off without it.
  uint32_t matrix_min_keys = 2048;
  uint32_t matrix_sgs = 128;
  // k_attention_prefill (simdgroup_matrix) from this many query tokens on; k_attention below it and
  // for head widths it does not support. Under 48 tokens k_attention is 2-3% faster on an empty
  // context, but its cost per key is several times higher, so short turns on a long one lose.
  uint32_t prefill_min_rows = 9;
};

// Simdgroups per threadgroup that scan the keys of a query head.
struct ScanWidth {
  uint32_t keys_per_sg = 1;
  uint32_t least = 1;
  uint32_t most = 1;
  [[nodiscard]] uint32_t of(uint32_t keys) const {
    return std::min(std::max(least, ceil_div(keys, keys_per_sg)), most);
  }
};

// `limit`: what the kernel itself can take, besides its pipeline.
ScanWidth scan_width(const AttentionTuning& t, const MTL::ComputePipelineState* pso,
                     uint32_t limit) {
  const auto pso_sgs =
      pso == nullptr ? 1 : static_cast<uint32_t>(pso->maxTotalThreadsPerThreadgroup()) / kSimdWidth;
  return {t.decode_keys_per_sg, t.decode_min_sgs, std::min({t.decode_max_sgs, pso_sgs, limit})};
}

// Blocks of query heads that k_attention_token_matrix serves, those of all KV heads together.
uint32_t query_blocks(const format::HeadShape& h) {
  return h.n_kv_heads * ceil_div(h.n_heads / h.n_kv_heads, SDX_ATTN_MATRIX_ROWS);
}

// The attention of a single token for one shape of heads; all null if there are no kernels for it.
struct TokenAttention {
  MTL::ComputePipelineState* direct = nullptr;  // k_attention_token
  ScanWidth direct_width;
  MTL::ComputePipelineState* matrix = nullptr;  // k_attention_token_matrix, then _merge
  MTL::ComputePipelineState* merge = nullptr;
  uint32_t scanners = 1;  // of `matrix` for each block of query heads, if there are keys enough
};
constexpr bool has_token_attention(uint32_t head_dim) { return head_dim == 128 || head_dim == 256; }

// The attention of up to `decode_max_rows` tokens for one shape of heads.
struct DecodeAttention {
  InputKernel kernel;
  ScanWidth width;       // of kernel.f32
  ScanWidth half_width;  // of kernel.half
};

struct AttentionKernels {
  MTL::ComputePipelineState* qk_prep = nullptr;
  MTL::ComputePipelineState* any = nullptr;  // for every number of rows and width of heads
  std::array<MTL::ComputePipelineState*, 2> prefill{};  // for heads of 128, 256 dims
  // By HeadShape::shape.
  std::vector<DecodeAttention> decode;
  std::vector<TokenAttention> token;
  // See AttentionTuning.
  uint32_t decode_max_rows = 0;
  uint32_t matrix_min_keys = 0;
  uint32_t prefill_min_rows = 0;

  [[nodiscard]] MTL::ComputePipelineState* prefill_for(uint32_t head_dim) const {
    return head_dim == 128 ? prefill[0] : head_dim == 256 ? prefill[1] : nullptr;
  }
};

void load(KernelLoader& l, format::Params& tuning, AttentionKernels& k) {
  AttentionTuning t;
  tuning.number("decode_max_rows", t.decode_max_rows, 0);
  tuning.number("decode_keys_per_sg", t.decode_keys_per_sg);
  tuning.number("decode_min_sgs", t.decode_min_sgs);
  tuning.number("decode_max_sgs", t.decode_max_sgs);
  tuning.number("matrix_min_keys", t.matrix_min_keys);
  tuning.number("matrix_sgs", t.matrix_sgs);
  tuning.number("prefill_min_rows", t.prefill_min_rows);
  tuning.require(t.decode_min_sgs <= t.decode_max_sgs, "decode_min_sgs is above decode_max_sgs");
  tuning.try_each({"decode_keys_per_sg"}, {{8}, {16}, {32}}, 1024);
  if (std::ranges::any_of(l.heads(),
                          [](const auto& h) { return has_token_attention(h.head_dim); })) {
    tuning.try_each({"matrix_sgs"}, {{64}, {128}, {256}}, 4096);
    tuning.try_from("matrix_min_keys", {512, 1024, 1536, 2048, 4096},
                    format::Params::Size::kContext);
  }
  k.decode_max_rows = t.decode_max_rows;
  k.matrix_min_keys = t.matrix_min_keys;
  k.prefill_min_rows = t.prefill_min_rows;
  l.get("k_qk_prep", kSimdWidth, k.qk_prep);
  l.get("k_attention", kSimdWidth, k.any);
  for (const auto& h : l.heads()) {
    const KernelLoader::Constants heads = {{SDX_FC_ATTN_HEADS, h.n_heads},
                                           {SDX_FC_ATTN_KV_HEADS, h.n_kv_heads},
                                           {SDX_FC_ATTN_HEAD_DIM, h.head_dim}};
    // Its width is capped by the pipeline's limit at dispatch, so one simdgroup is enough here.
    auto& decode = k.decode.emplace_back();
    l.get("k_attention_decode", kSimdWidth, decode.kernel, heads);
    decode.width = scan_width(t, decode.kernel.f32, SDX_ATTN_MERGE_FLOATS / h.head_dim);
    decode.half_width = scan_width(t, decode.kernel.half, SDX_ATTN_MERGE_FLOATS / h.head_dim);
    auto& token = k.token.emplace_back();
    if (!has_token_attention(h.head_dim)) {
      continue;
    }
    const std::string dim = std::to_string(h.head_dim);
    l.get("k_attention_prefill_" + dim, SDX_ATTN_MMA_THREADS, k.prefill[h.head_dim == 128 ? 0 : 1]);
    auto half = heads;
    half.push_back({SDX_FC_HALF_INPUT, 1});
    l.get("k_attention_token", kSimdWidth, token.direct, half);
    l.get("k_attention_token_matrix_" + dim, kSimdWidth, token.matrix, half);
    l.get("k_attention_token_merge", kSimdWidth, token.merge, half);
    token.direct_width = scan_width(t, token.direct, SDX_ATTN_TOKEN_SGS(h.head_dim));
    token.scanners =
        std::clamp(ceil_div(t.matrix_sgs, query_blocks(h)), 1U, uint32_t{SDX_ATTN_MATRIX_SCANNERS});
  }
}

const AttentionKernels& of(const MetalOps& ops) {
  return ops.kernels<AttentionKernels>(kAttentionOps);
}

}  // namespace

const OpFamily kAttentionOps = {"attention", &load_family<AttentionKernels, &load>};

void qk_prep(MetalOps& ops, BufView qkv, const format::HeadShape& h, const QkSpec& spec,
             BufView inv_freq, const KvView& kv, uint32_t rows, uint32_t pos0) {
  auto* e = ops.begin("qk_prep");
  set(e, qkv, 0);
  // Without QK norm the offsets are 0: bound, never read.
  set(e, ops.weight(spec.q_norm), 1);
  set(e, ops.weight(spec.k_norm), 2);
  set(e, inv_freq, 3);
  set(e, kv.k, 4);
  set(e, kv.v, 5);
  const SdxQkPrepParams p{rows,
                          pos0,
                          h.n_heads,
                          h.n_kv_heads,
                          h.head_dim,
                          spec.rotary_dim,
                          spec.neox ? 1U : 0U,
                          spec.q_norm.present ? 1U : 0U,
                          kv.capacity,
                          h.row_width(),
                          spec.norm.eps,
                          spec.norm.offset};
  set_params(e, p, 6);
  e->setComputePipelineState(of(ops).qk_prep);
  e->dispatchThreadgroups(MTL::Size(h.n_heads + h.n_kv_heads, rows, 1),
                          MTL::Size(kSimdWidth, 1, 1));
}

uint64_t attention_partial_bytes(const format::HeadShape& h) {
  return has_token_attention(h.head_dim)
             ? uint64_t{query_blocks(h)} * SDX_ATTN_MATRIX_ROWS * (SDX_ATTN_MATRIX_SCANNERS + 1) *
                   (h.head_dim + 4) * sizeof(float)
             : 0;
}

// The matrix kernels read keys in groups of 8, which must not run past the cache, and those of a
// ring in blocks of 32.
static bool in_whole_groups(const KvView& kv, uint32_t end) {
  return kv.capacity % SDX_ATTN_MMA_KEY_BLOCK == 0 || ceil_div(end, 8) * 8 <= kv.capacity;
}

bool attention_token(MetalOps& ops, BufView qkv, const format::HeadShape& h, const QkSpec& spec,
                     BufView inv_freq, const KvView& kv, BufView partials, BufView out,
                     uint32_t pos, float scale, uint32_t window) {
  const auto& kernels = of(ops).token[h.shape];
  if (!ops.half_inputs() || kernels.direct == nullptr || spec.rotary_dim > SDX_ATTN_TOKEN_ROTARY ||
      (spec.rotary_dim != 0 && !std::has_single_bit(spec.rotary_dim))) {
    return false;
  }
  const uint32_t keys = std::min(pos + 1, window);
  const bool matrix = keys >= of(ops).matrix_min_keys && in_whole_groups(kv, pos);
  const uint32_t scanners =
      matrix ? std::min(kernels.scanners, ceil_div(keys, SDX_ATTN_MMA_KEY_BLOCK)) : 0;
  auto* e = ops.begin(matrix ? "k_attention_token_matrix" : "k_attention_token",
                      2ULL * h.kv_width() * sizeof(uint16_t) * keys,
                      4ULL * h.n_heads * h.head_dim * keys);
  set(e, qkv, 0);
  // Without QK norm the offsets are 0: bound, never read.
  set(e, ops.weight(spec.q_norm), 1);
  set(e, ops.weight(spec.k_norm), 2);
  set_params(e, spec.rotary_dim != 0 ? ops.rotation(inv_freq, spec.rotary_dim, pos) : SdxRotation{},
             3);
  set(e, kv.k, 4);
  set(e, kv.v, 5);
  set(e, matrix ? partials : out, 6);
  set_params(e,
             SdxAttentionTokenParams{pos, kv.capacity, window, spec.rotary_dim, spec.neox ? 1U : 0U,
                                     spec.q_norm.present ? 1U : 0U, spec.norm.eps, spec.norm.offset,
                                     scale, scanners},
             7);
  if (matrix) {
    e->setComputePipelineState(kernels.matrix);
    e->dispatchThreadgroups(MTL::Size(uint64_t{query_blocks(h)} * scanners, 1, 1),
                            MTL::Size(kSimdWidth, 1, 1));
    e = ops.begin("k_attention_token_merge");
    set(e, partials, 0);
    set(e, out, 1);
    set_params(e, scanners, 2);
    e->setComputePipelineState(kernels.merge);
    e->dispatchThreadgroups(MTL::Size(h.n_heads, 1, 1), MTL::Size(kSimdWidth, 1, 1));
    return true;
  }
  e->setComputePipelineState(kernels.direct);
  e->dispatchThreadgroups(
      MTL::Size(h.n_heads / SDX_ATTN_TOKEN_SHARE(h.n_heads, h.n_kv_heads), 1, 1),
      MTL::Size(kernels.direct_width.of(keys) * kSimdWidth, 1, 1));
  return true;
}

void attention(MetalOps& ops, BufView qkv, const format::HeadShape& h, const KvView& kv,
               BufView out, uint32_t rows, uint32_t pos0, float scale, uint32_t window) {
  const bool few = ops.half_inputs() || rows <= of(ops).decode_max_rows;
  auto* prefill = of(ops).prefill_for(h.head_dim);
  const bool many = !few && rows >= of(ops).prefill_min_rows && prefill != nullptr &&
                    in_whole_groups(kv, pos0 + rows);
  // Keys that all queries together attend: the query at position t has min(t + 1, window). Each
  // costs q.k and p.v, 2 * head_dim flops per head.
  const uint64_t growing = std::min<uint64_t>(rows, window - std::min(window, pos0));
  const uint64_t keys =
      growing * pos0 + growing * (growing + 1) / 2 + (rows - growing) * uint64_t{window};
  auto* e = ops.begin(few ? "k_attention_decode" : (many ? "k_attention_prefill" : "k_attention"),
                      2ULL * h.kv_width() * sizeof(uint16_t) *
                          std::min<uint64_t>(pos0 + rows, uint64_t{window} + rows - 1),
                      4ULL * h.n_heads * h.head_dim * keys);
  set(e, qkv, 0);
  set(e, kv.k, 1);
  set(e, kv.v, 2);
  set(e, out, 3);
  const SdxAttentionParams p{rows,        pos0,          h.n_heads,   h.n_kv_heads, h.head_dim,
                             kv.capacity, h.row_width(), h.q_width(), scale,        window};
  set_params(e, p, 4);
  if (few) {
    const auto& decode = of(ops).decode[h.shape];
    e->setComputePipelineState(decode.kernel.get(ops.half_inputs()));
    const auto& width = ops.half_inputs() ? decode.half_width : decode.width;
    const uint32_t sgs = width.of(std::min(pos0 + rows, window));
    e->dispatchThreadgroups(MTL::Size(h.n_heads, rows, 1), MTL::Size(sgs * kSimdWidth, 1, 1));
    return;
  }
  if (many) {
    e->setComputePipelineState(prefill);
    e->dispatchThreadgroups(MTL::Size(h.n_heads, ceil_div(rows, SDX_ATTN_MMA_ROWS(h.head_dim)), 1),
                            MTL::Size(SDX_ATTN_MMA_THREADS, 1, 1));
    return;
  }
  e->setComputePipelineState(of(ops).any);
  // One simdgroup per (head, query token).
  e->dispatchThreadgroups(MTL::Size(h.n_heads, rows, 1), MTL::Size(kSimdWidth, 1, 1));
}

}  // namespace sydrix::backends::metal
