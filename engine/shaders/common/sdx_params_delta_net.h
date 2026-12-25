// Linear attention with the delta rule (engine/shaders/linear_attn/k_delta_net.metal): what the
// host and the kernels share.
#ifndef SYDRIX_SDX_PARAMS_DELTA_NET_H
#define SYDRIX_SDX_PARAMS_DELTA_NET_H

#include "sdx_shared.h"

#define SDX_FC_DELTA_GATED 13  // k_delta_*: the kind of layer, default 0

// Linear attention with the delta rule (k_delta_net.metal). SDX_FC_DELTA_GATED tells the two kinds
// apart: "kda" (0, arch-descriptor.md §4.2) and "gated_delta_net" (1, §4.5).
#define SDX_DELTA_HEAD_DIM 128
#define SDX_DELTA_COLUMNS 8  // value dims per simdgroup
#define SDX_DELTA_MAX_TAPS 8
#define SDX_DELTA_BLOCK 8  // tokens that go through S together
#define SDX_DELTA_WIDE 2   // k_delta_recur: times 8 value dims per simdgroup
struct SdxDeltaParams {
  uint32_t rows;
  uint32_t n_heads;
  uint32_t n_qk_heads;  // head h of the values uses number h % n_qk_heads of these
  uint32_t taps;        // of the convolution
  uint32_t fresh;       // 1: no token came before, whatever the carry holds
  float decay_floor;    // "kda" only
  float eps;            // of the output norm
  float offset;
};

// What SDX_DELTA_BLOCK tokens do to S, for one head. Token t (counted from 0) scales S by D_t, a
// factor per key dim, and adds k_t e_t^T. With P_t = D_0 ... D_t:
//   e_t = beta_t (v_t - (P_t k_t)^T S - sum over i < t of k_t^T (P_t / P_i) k_i e_i)
//       = sum over i <= t of solve[i][t] (v_i - (P_i k_i)^T S)
//   q_t^T S_t = (P_t q_t)^T S + sum over i <= t of now[i][t] e_i,  now[i][t] = q_t^T (P_t / P_i)
//   k_i S after the block = kept S + sum over i of faded_i e_i^T,  kept = P_7, faded_i = (P_7 /
//   P_i) k_i
struct SdxDeltaBlock {
  float carried_k[SDX_DELTA_HEAD_DIM][SDX_DELTA_BLOCK];  // P_t k_t
  float carried_q[SDX_DELTA_HEAD_DIM][SDX_DELTA_BLOCK];
  float faded[SDX_DELTA_BLOCK][SDX_DELTA_HEAD_DIM];
  float v[SDX_DELTA_BLOCK][SDX_DELTA_HEAD_DIM];
  float kept[SDX_DELTA_HEAD_DIM];
  float solve[SDX_DELTA_BLOCK][SDX_DELTA_BLOCK];
  float now[SDX_DELTA_BLOCK][SDX_DELTA_BLOCK];
};

#ifndef __METAL_VERSION__
static_assert(sizeof(SdxDeltaParams) == 32, "SdxDeltaParams layout changed");
#endif

#endif  // SYDRIX_SDX_PARAMS_DELTA_NET_H
