#include "backends/metal/ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "common/sdx_shared.h"
#include "format/sdx_file.hpp"

namespace sydrix::backends::metal {

namespace {

constexpr uint32_t kSimdWidth = 32;

uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

void set(MTL::ComputeCommandEncoder* enc, BufView v, NS::UInteger index) {
  enc->setBuffer(v.buf, v.offset, index);
}

template <typename P>
void set_params(MTL::ComputeCommandEncoder* enc, const P& params, NS::UInteger index) {
  enc->setBytes(&params, sizeof(P), index);
}

// Threadgroup of k_rmsnorm: one thread per float4 of the row, in whole simdgroups.
MTL::Size norm_group(uint32_t width) {
  const uint32_t threads = ceil_div(width / 4, kSimdWidth) * kSimdWidth;
  return {std::min<uint32_t>(threads, SDX_NORM_THREADS), 1, 1};
}

// The matmul kernels of one dtype, compiled for `shape` when given.
Result<MatmulKernels> load_matmul(MetalDevice& gpu, const runtime::ChipProfile& profile,
                                  format::SdxDtype dtype, const runtime::MatrixShape* shape) {
  const auto i = format::index_of(dtype);
  const std::string name(format::kDtypes[i].name);
  const auto& g = profile.gemv[i];
  if (g.rows_per_sg == 0 || g.rows_per_sg > SDX_GEMV_MAX_ROWS || g.sgs_per_tg == 0) {
    return Status(Code::kInternal, "ChipProfile: invalid gemv shape for " + name);
  }
  MatmulKernels k;
  k.gemm_min_rows = profile.gemm_min_rows[i];
  k.gemv = {nullptr, "k_gemv_" + name, g.rows_per_sg * g.sgs_per_tg, 1, g.sgs_per_tg * kSimdWidth};
  k.matmul = {nullptr, "k_matmul_" + name, SDX_MATMUL_ROWS_PER_TG, SDX_MATMUL_TOKENS,
              SDX_MATMUL_ROWS_PER_TG * kSimdWidth};
  k.gemm = {nullptr,          "k_gemm_" + name,     SDX_GEMM_ROWS, SDX_GEMM_TOKENS,
            SDX_GEMM_THREADS, SDX_GEMM_SHMEM_BYTES, true};
  std::vector<MetalDevice::Constant> constants;
  if (shape != nullptr) {
    constants = {{SDX_FC_MATMUL_N, shape->rows},
                 {SDX_FC_MATMUL_K, shape->cols},
                 {SDX_FC_MATMUL_Y_STRIDE, shape->out_width}};
  }
  for (auto* kernel : {&k.matmul, &k.gemm, &k.gemv}) {
    if (kernel == &k.gemv) {
      constants.push_back({SDX_FC_GEMV_ROWS, g.rows_per_sg});
    }
    auto pso = gpu.pipeline(kernel->name, constants);
    if (!pso.is_ok()) {
      return pso.status();
    }
    kernel->pso = pso.value();
  }
  return k;
}

}  // namespace

Result<Kernels> Kernels::load(MetalDevice& gpu, const runtime::ChipProfile& profile,
                              std::span<const runtime::MatrixShape> shapes,
                              std::span<const HeadShape> head_shapes) {
  Kernels k;
  std::vector<std::pair<std::string, MTL::ComputePipelineState**>> wanted = {
      {"k_rmsnorm", &k.rmsnorm},         {"k_add_rmsnorm", &k.add_rmsnorm},
      {"k_add_bias_f32", &k.bias},       {"k_qk_prep", &k.qk_prep},
      {"k_attention", &k.attention},     {"k_attention_prefill", &k.attention_prefill},
      {"k_add_inplace_f32", &k.add},     {"k_swiglu_f32", &k.swiglu},
      {"k_sample_topk", &k.sample_topk}, {"k_sample_merge", &k.sample_merge}};
  for (const auto& t : format::kDtypes) {  // matrix kernels per dtype (ADR-005 A)
    if (t.matrix_kernels) {
      wanted.emplace_back("k_embed_" + std::string(t.name), &k.embed[format::index_of(t.id)]);
    }
  }
  for (const auto& [name, slot] : wanted) {
    auto pso = gpu.pipeline(name);
    if (!pso.is_ok()) {
      return pso.status();
    }
    *slot = pso.value();
  }
  for (const auto& t : format::kDtypes) {
    if (t.matrix_kernels) {
      auto set = load_matmul(gpu, profile, t.id, nullptr);
      if (!set.is_ok()) {
        return set.status();
      }
      k.generic[format::index_of(t.id)] = std::move(set.value());
    }
  }
  for (const auto& shape : shapes) {
    auto set = load_matmul(gpu, profile, shape.dtype, &shape);
    if (!set.is_ok()) {
      return set.status();
    }
    k.shaped.push_back(std::move(set.value()));
  }
  for (const auto& h : head_shapes) {
    const MetalDevice::Constant constants[] = {{SDX_FC_ATTN_HEADS, h.n_heads},
                                               {SDX_FC_ATTN_KV_HEADS, h.n_kv_heads},
                                               {SDX_FC_ATTN_HEAD_DIM, h.head_dim}};
    auto pso = gpu.pipeline("k_attention_decode", constants);
    if (!pso.is_ok()) {
      return pso.status();
    }
    k.attention_decode.push_back(pso.value());
  }
  return k;
}

MetalOps::~MetalOps() {
  if (enc_ != nullptr) {  // abandoned by an error path: end it so Metal can release it
    enc_->endEncoding();
  }
}

MTL::ComputeCommandEncoder* MetalOps::enc() {
  if (enc_ == nullptr) {
    cmd_ = queue_->commandBuffer();
    enc_ = cmd_->computeCommandEncoder();
  }
  return enc_;
}

MTL::ComputeCommandEncoder* MetalOps::begin(const char* op, uint64_t bytes) {
  if (profiler_ == nullptr) {
    return enc();
  }
  if (enc_ != nullptr) {
    enc_->endEncoding();
  }
  if (cmd_ == nullptr) {
    cmd_ = queue_->commandBuffer();
  }
  auto* pass = profiler_->begin(op, bytes);
  enc_ = pass != nullptr ? cmd_->computeCommandEncoder(pass) : cmd_->computeCommandEncoder();
  return enc_;
}

void MetalOps::commit_current() {
  if (enc_ == nullptr) {
    return;
  }
  enc_->endEncoding();
  enc_ = nullptr;
  cmd_->commit();
  if (committed_count_ == kMaxCommitted) {
    // Drain earlier CBs if a model ever exceeds 128 split CBs in one pass (avoids heap alloc).
    (void)sync();
  }
  committed_[committed_count_++] = cmd_;
  cmd_ = nullptr;
  layers_in_cb_ = 0;
}

void MetalOps::split_point() {
  if (layers_per_cb_ == 0 || enc_ == nullptr) {
    return;
  }
  ++layers_in_cb_;
  if (layers_in_cb_ >= layers_per_cb_) {
    commit_current();
  }
}

namespace {

// Checks the command buffers (all waited for, in commit order) and adds their GPU timing.
Status reap(std::span<MTL::CommandBuffer* const> cbs, CbTotals& totals) {
  Status err_status = Status::ok();
  double prev_end = 0.0;
  for (size_t i = 0; i < cbs.size(); ++i) {
    auto* cb = cbs[i];
    ++totals.cb_count;
    if (cb->status() != MTL::CommandBufferStatusCompleted) {
      std::string detail = "forward command buffer failed";
      if (auto* err = cb->error(); err != nullptr) {
        if (err->code() == MTL::CommandBufferErrorTimeout) {
          totals.impacting_interactivity = true;
        }
        if (auto* desc = err->localizedDescription(); desc != nullptr && desc->utf8String()) {
          const char* text = desc->utf8String();
          if (std::strstr(text, "Impacting Interactivity") != nullptr ||
              std::strstr(text, "ImpactingInteractivity") != nullptr) {
            totals.impacting_interactivity = true;
          }
          detail += ": ";
          detail += text;
        }
      }
      if (err_status.is_ok()) {
        err_status = Status(Code::kDevice, std::move(detail));
      }
      continue;
    }
    const double start = cb->GPUStartTime();
    const double end = cb->GPUEndTime();
    const double dur = end >= start ? (end - start) : 0.0;
    totals.gpu_seconds += dur;
    totals.max_cb_gpu_seconds = std::max(totals.max_cb_gpu_seconds, dur);
    if (i > 0 && prev_end > 0.0 && start > prev_end) {
      totals.cb_gap_seconds += (start - prev_end);
    }
    prev_end = end;
  }
  return err_status;
}

}  // namespace

Status MetalOps::sync() {
  if (enc_ != nullptr) {
    commit_current();
  }
  if (committed_count_ == 0) {
    return Status::ok();
  }
  // Command buffers in a single MTLCommandQueue execute in FIFO order: waiting on the last one
  // guarantees all prior split CBs have finished.
  committed_[committed_count_ - 1]->waitUntilCompleted();

  CbTotals totals;
  const Status err_status = reap({committed_, committed_count_}, totals);
  gpu_seconds_ += totals.gpu_seconds;
  max_cb_gpu_seconds_ = std::max(max_cb_gpu_seconds_, totals.max_cb_gpu_seconds);
  cb_gap_seconds_ += totals.cb_gap_seconds;
  cb_count_ += totals.cb_count;
  impacting_interactivity_ = impacting_interactivity_ || totals.impacting_interactivity;
  committed_count_ = 0;
  layers_in_cb_ = 0;
  if (profiler_ != nullptr) {
    profiler_->resolve();
  }
  return err_status;
}

void MetalOps::submit(PendingCbs& out) {
  if (enc_ != nullptr) {
    commit_current();
  }
  for (uint32_t i = 0; i < committed_count_; ++i) {
    out.owned[i] = NS::RetainPtr(committed_[i]);  // the caller's autorelease pool will drain
    out.raw[i] = committed_[i];
  }
  out.count = committed_count_;
  out.drained = {gpu_seconds_, max_cb_gpu_seconds_, cb_gap_seconds_, cb_count_,
                 impacting_interactivity_};
  committed_count_ = 0;
  layers_in_cb_ = 0;
}

Status MetalOps::wait(PendingCbs& pending, CbTotals& totals) {
  if (pending.count == 0) {
    return Status::ok();
  }
  pending.raw[pending.count - 1]->waitUntilCompleted();  // FIFO queue: the last one is enough
  CbTotals mine = pending.drained;
  const Status err = reap({pending.raw, pending.count}, mine);
  totals.gpu_seconds += mine.gpu_seconds;
  totals.max_cb_gpu_seconds = std::max(totals.max_cb_gpu_seconds, mine.max_cb_gpu_seconds);
  totals.cb_gap_seconds += mine.cb_gap_seconds;
  totals.cb_count += mine.cb_count;
  totals.impacting_interactivity = totals.impacting_interactivity || mine.impacting_interactivity;
  for (uint32_t i = 0; i < pending.count; ++i) {
    pending.owned[i].reset();
    pending.raw[i] = nullptr;
  }
  pending.count = 0;
  pending.drained = {};
  return err;
}

MTL::Size MetalOps::line(uint32_t width) const {
  return {std::min(width, profile_.elementwise_threads), 1, 1};
}

// Plane 0 (or the f16 data) at buffer(1), further planes of a quantized dtype at buffer(4), (5),
// (6) — the convention of every embed / matmul kernel.
void MetalOps::bind_weight(const runtime::WeightRef& w, uint64_t elements) {
  auto* e = enc();
  e->setBuffer(weights_, w.offset, 1);
  const auto planes = format::planes_of(w.dtype);
  for (uint32_t i = 1; i < planes.count; ++i) {
    e->setBuffer(weights_, w.offset + format::plane_offset(w.dtype, elements, i), 3 + i);
  }
}

void MetalOps::embed(BufView tokens, const runtime::WeightRef& table, uint32_t vocab, BufView y,
                     uint32_t rows, uint32_t width) {
  auto* e = begin("embed");
  set(e, tokens, 0);
  bind_weight(table, static_cast<uint64_t>(vocab) * width);
  set(e, y, 2);
  set_params(e, SdxEmbedParams{rows, width}, 3);
  e->setComputePipelineState(k_.embed[format::index_of(table.dtype)]);
  e->dispatchThreads(MTL::Size(width, rows, 1), line(width));
}

// One dispatch per row part of W, each writing its own output columns.
void MetalOps::matmul(BufView x, const runtime::MatrixRef& w, BufView y, uint32_t rows, uint32_t n,
                      uint32_t k) {
  for (const auto& part : w.parts) {
    const auto& kernels = part.shape < k_.shaped.size()
                              ? k_.shaped[part.shape]
                              : k_.generic[format::index_of(part.w.dtype)];
    const auto& kernel = kernels.select(rows);
    auto* e = begin(kernel.name.c_str(), part.w.bytes);
    set(e, x, 0);
    bind_weight(part.w, static_cast<uint64_t>(part.rows) * k);
    set(e, y.f32_at(part.row0), 2);
    set_params(e, SdxMatmulParams{rows, part.rows, k, k, n}, 3);
    e->setComputePipelineState(kernel.pso);
    if (kernel.threadgroup_bytes != 0) {
      e->setThreadgroupMemoryLength(kernel.threadgroup_bytes, 0);
    }
    const uint32_t row_tiles = ceil_div(part.rows, kernel.rows_per_tg);
    const uint32_t token_tiles = ceil_div(rows, kernel.tokens_per_tg);
    e->dispatchThreadgroups(kernel.tokens_on_x ? MTL::Size(token_tiles, row_tiles, 1)
                                               : MTL::Size(row_tiles, token_tiles, 1),
                            MTL::Size(kernel.threads_per_tg, 1, 1));
  }
}

void MetalOps::rmsnorm(BufView x, BufView y, const runtime::WeightRef& w, NormSpec norm,
                       uint32_t rows, uint32_t width) {
  auto* e = begin("rmsnorm");
  set(e, x, 0);
  e->setBuffer(weights_, w.offset, 1);
  set(e, y, 2);
  set_params(e, SdxRmsNormParams{rows, width, norm.eps, norm.offset}, 3);
  e->setComputePipelineState(k_.rmsnorm);
  e->dispatchThreadgroups(MTL::Size(rows, 1, 1), norm_group(width));
}

void MetalOps::add_rmsnorm(BufView x, BufView delta, BufView y, const runtime::WeightRef& w,
                           NormSpec norm, uint32_t rows, uint32_t width) {
  auto* e = begin("add_rmsnorm");
  set(e, x, 0);
  e->setBuffer(weights_, w.offset, 1);
  set(e, y, 2);
  set_params(e, SdxRmsNormParams{rows, width, norm.eps, norm.offset}, 3);
  set(e, delta, 4);
  e->setComputePipelineState(k_.add_rmsnorm);
  e->dispatchThreadgroups(MTL::Size(rows, 1, 1), norm_group(width));
}

void MetalOps::add_bias(BufView x, const runtime::WeightRef& b, uint32_t rows, uint32_t width) {
  auto* e = begin("add_bias");
  set(e, x, 0);
  e->setBuffer(weights_, b.offset, 1);
  set_params(e, SdxBiasParams{rows, width, width}, 2);
  e->setComputePipelineState(k_.bias);
  e->dispatchThreads(MTL::Size(width, rows, 1), line(width));
}

void MetalOps::qk_prep(BufView qkv, const HeadShape& h, const QkSpec& spec, BufView inv_freq,
                       const KvView& kv, uint32_t rows, uint32_t pos0) {
  auto* e = begin("qk_prep");
  set(e, qkv, 0);
  // Without QK norm the offsets are 0: bound, never read.
  e->setBuffer(weights_, spec.q_norm.offset, 1);
  e->setBuffer(weights_, spec.k_norm.offset, 2);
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
                          kv.max_ctx,
                          h.qkv_width(),
                          spec.norm.eps,
                          spec.norm.offset};
  set_params(e, p, 6);
  e->setComputePipelineState(k_.qk_prep);
  e->dispatchThreadgroups(MTL::Size(h.n_heads + h.n_kv_heads, rows, 1),
                          MTL::Size(kSimdWidth, 1, 1));
}

void MetalOps::attention(BufView qkv, const HeadShape& h, const KvView& kv, BufView out,
                         uint32_t rows, uint32_t pos0) {
  const bool few = rows <= profile_.attention_decode_max_rows;
  // The matrix kernel reads keys in groups of 8, which must not run past the cache.
  const bool many = !few && rows >= profile_.attention_prefill_min_rows &&
                    h.head_dim == SDX_ATTN_MMA_HEAD_DIM &&
                    ceil_div(pos0 + rows, 8) * 8 <= kv.max_ctx;
  auto* e = begin(few ? "k_attention_decode" : (many ? "k_attention_prefill" : "k_attention"),
                  2ULL * h.kv_width() * sizeof(uint16_t) * (pos0 + rows));
  set(e, qkv, 0);
  set(e, kv.k, 1);
  set(e, kv.v, 2);
  set(e, out, 3);
  const SdxAttentionParams p{rows,
                             pos0,
                             h.n_heads,
                             h.n_kv_heads,
                             h.head_dim,
                             kv.max_ctx,
                             h.qkv_width(),
                             h.q_width(),
                             1.0F / std::sqrt(static_cast<float>(h.head_dim)),
                             0};
  set_params(e, p, 4);
  if (few) {
    auto* pso = k_.attention_decode[h.shape];
    e->setComputePipelineState(pso);
    const auto pso_sgs = static_cast<uint32_t>(pso->maxTotalThreadsPerThreadgroup()) / kSimdWidth;
    const uint32_t wanted = std::max(profile_.attention_decode_min_sgs,
                                     ceil_div(pos0 + rows, profile_.attention_decode_keys_per_sg));
    const uint32_t sgs = std::min({wanted, profile_.attention_decode_max_sgs, pso_sgs,
                                   uint32_t{SDX_ATTN_MERGE_FLOATS} / h.head_dim});
    e->dispatchThreadgroups(MTL::Size(h.n_heads, rows, 1), MTL::Size(sgs * kSimdWidth, 1, 1));
    return;
  }
  if (many) {
    e->setComputePipelineState(k_.attention_prefill);
    e->dispatchThreadgroups(MTL::Size(h.n_heads, ceil_div(rows, SDX_ATTN_MMA_ROWS), 1),
                            MTL::Size(4 * kSimdWidth, 1, 1));
    return;
  }
  e->setComputePipelineState(k_.attention);
  // One simdgroup per (head, query token).
  e->dispatchThreadgroups(MTL::Size(h.n_heads, rows, 1), MTL::Size(kSimdWidth, 1, 1));
}

void MetalOps::swiglu(BufView gate_up, BufView out, uint32_t rows, uint32_t width) {
  auto* e = begin("swiglu");
  set(e, gate_up, 0);
  set(e, out, 1);
  set_params(e, SdxSwigluParams{rows, width, 2 * width, width}, 2);
  e->setComputePipelineState(k_.swiglu);
  e->dispatchThreads(MTL::Size(width, rows, 1), line(width));
}

void MetalOps::sample(BufView logits, BufView scratch, BufView out_token,
                      const SdxSampleParams& params) {
  auto* e = begin("sample_topk");
  set(e, logits, 0);
  set(e, scratch, 1);
  set_params(e, params, 2);
  e->setComputePipelineState(k_.sample_topk);
  e->dispatchThreadgroups(MTL::Size(SDX_SAMPLE_GROUPS, 1, 1), MTL::Size(SDX_SAMPLE_THREADS, 1, 1));
  e = begin("sample_merge");
  set(e, scratch, 0);
  set(e, out_token, 1);
  set_params(e, params, 2);
  e->setComputePipelineState(k_.sample_merge);
  e->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(SDX_SAMPLE_THREADS, 1, 1));
}

void MetalOps::add(BufView x, BufView y, uint32_t n) {
  auto* e = begin("add");
  set(e, x, 0);
  set(e, y, 1);
  set_params(e, SdxAddParams{n}, 2);
  e->setComputePipelineState(k_.add);
  e->dispatchThreads(MTL::Size(n, 1, 1), line(n));
}

}  // namespace sydrix::backends::metal
