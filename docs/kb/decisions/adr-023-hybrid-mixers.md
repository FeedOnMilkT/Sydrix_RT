---
title: "ADR-023: 混合架构——一层一个子块，循环 mixer 按 8 个 token 一块算"
slug: "adr-023-hybrid-mixers"
source: "local"
status: "draft"
updated: "2026-12-25"
tags: [adr, p7, linear-attention, delta-net, mamba2, ssm, block, qwen3.5, nemotron]
summary: "P7 的两个模型怎样进引擎：层可以只有 mixer 或只有 FFN；delta 规则的两个变体共用一个 Block 和一份内核源码；Mamba-2 和它们一样，少于 8 个 token 逐个算，多了就一块 8 个用矩阵乘；所有大矩阵都经 product() 交出去，稠密模型因此不再需要第二份权重就能用 ANE。"
---

# ADR-023：混合架构

> 起因是 P7 的 Qwen3.5-4B 和 Nemotron-3-Nano-4B。公式在 [arch-descriptor](../../specs/arch-descriptor.md) §4.1、§4.5、§4.6；循环状态怎样保存和回退见 [ADR-018](adr-018-recurrent-state.md)，这里不改。

## 问题

引擎原来假设每层都是「mixer + FFN」。Nemotron 的 42 层每层只有其中一个。两个模型又各带一种新的循环 mixer：Qwen3.5 的 gated delta net 和 Ling 的 KDA 只差三处；Mamba-2 是另一套公式，但执行起来是同一类问题——每个 token 都要改一份几 MB 的状态，逐个 token 算时 prefill 会被内存拖住。

## 决策

### ① 层是一串步骤，不是固定的两步

`LayerPlan` 的 mixer 和 FFN 都可以没有。前向里每个子块是同一个步骤：加上一步的输出、归一化、跑 Block。所有 Block 的输出写进同一个缓冲（`GpuState::block_out`），原来 mixer 单独的那个去掉了。

描述符里缺少的子块写 `null` 或不写。两个都没有是格式错误。

### ② delta 规则只有一份实现

`kda` 和 `gated_delta_net` 共用 `DeltaNetBlock` 和 `k_delta_net.metal`，用函数常量 `SDX_FC_DELTA_GATED` 区分，和 `gqa` / `swa` 共用 `GqaBlock` 是同一个做法。差别只有：一行里各部分的位置、遗忘系数怎样算、输出门用 sigmoid 还是 silu、几个值头可以共用一个查询头和键头。

共用的键头在状态里仍然每个值头存一份卷积历史。多占的不到状态的 3%，换来的是每个头只写自己的数据，原地更新时没有竞争。

### ③ Mamba-2 按块算

少于 8 个 token 时逐个更新状态。8 个及以上时，每 8 个 token 只读写一次状态。设 `P_t` 是块内到第 t 个 token 为止各步遗忘系数的乘积，`X` 是 `dt·x`：

```
S_t·C_t = P_t · (S·C_t) + Σ_{i≤t} (P_t / P_i) · X_i · (B_i·C_t)
S_新    = P_7 · S       + Σ_i     (P_7 / P_i) · X_i ⊗ B_i
```

右边全是 8×8 的矩阵乘，`B_i·C_t` 由同组的头共用，每块每组只算一次。每个 simdgroup 拿一个头的 16 个 x 维，状态在寄存器里走完所有块，进出内存各一次。这和 delta net 的做法相同（那里是 `k_delta_blocks` + `k_delta_recur`）。

三个输入的卷积在投影结果上原地做，从最后一个 token 往前走，所以不需要第二份缓冲。

### ④ 限制写在一处，违反时加载就报错

两种 mixer 的内核要求固定的头宽或状态宽（`sdx_shared.h` 里的 `SDX_DELTA_*`、`SDX_MAMBA_*`）。`parse_*()` 在加载时检查，报 `kUnsupported` 并说明限制，不会悄悄算错。

### ⑤ 所有大矩阵都经 `product()`

稠密 FFN 原来直接调 `ops.matmul()`，要用 ANE 只能走 [ADR-010](adr-010-p3-ane-prefill-split.md) 那条路，把权重烤进图里，内存里多一份。现在它和 MoE、MLA 一样把乘法交给 `ProductUnit`（[ADR-015](adr-015-run-time-weights.md)），图里只有形状，权重只有一份。

### ⑥ 注意力内核支持 256 维的头

`k_attention_prefill` 的线程组内存装得下「头宽 × 查询数 = 4096」，头宽 256 时每组 16 个查询。`k_attention_token` 每条 lane 拿一个或两个 float4。两者都允许只旋转前 64 或 128 维。

### ⑦ 一个矩阵的几个部分同时算

转换器把几个输入相同的矩阵拼成一个（`MatrixRef` 的 `parts`，例如 Qwen3.5 的 Q、K、V、门），各部分的精度可以不同，因此是几次派发。它们写不同的行，本来就不必互相等。命令流改用并发编码器：每个算子之前照旧有一道屏障，只有声明了 `beside` 的那次派发没有。

decode 因此快 0.6%（Nemotron，56.57 → 56.90 tok/s）和 3.5%（Qwen，54.55 → 56.47 tok/s）。

### ⑧ 窄矩阵有自己的派发形状

GEMV 一个线程组里放几个 simdgroup、每个算几行，原来只按数据类型定。实测 q5_0 的 1024 列以内的矩阵要更多行才跑得满，宽的不需要。`GemvShape` 因此多了 `narrow_rows_per_sg`，`tune-gpu` 两种宽度分别量。Nemotron 的 decode 从 56.90 到 59.86 tok/s。其他数据类型两种宽度的最优形状相同。

> 2026-12-25：这条共用的规则已删除。派发形状改由每个模型的调度描述符按矩阵形状记（[ADR-024](adr-024-schedule-descriptor.md)）。

### ⑨ 临时缓冲按组分配

delta net 按块算时要存每块的中间矩阵，原来按整个分块的大小分配。现在最多 16 MiB 一组，算完一组再算下一组（`DeltaNetSpec::kGroupBytes`）。Qwen3.5 的激活缓冲从 93.1 降到 80.9 MiB，2048 token 的 prefill 没有变慢（535.9 与 533.7 tok/s，在波动之内）。

### ⑩ 描述符写明一切，多余的键报错

同一种 mixer 在不同模型里头的排列、输出归一化的加数会不同。它们是描述符的参数（`qk_layout`、`o_norm_offset`），不由引擎猜。每个 Block 会拒绝不认识的参数（`check_keys`）：拼错的键以前会被悄悄忽略，模型照样能说话，只是算错。

## 没有做的

- **共用键头的状态只存一份**：能省不到 3% 的状态，但要让几个头的线程组协调谁来写。
- **Mamba-2 的状态延迟写回**：解码时每步把 83 MB 读一遍、写一遍。可以攒几步再写，但会话只能回到写过的位置，提前结束的生成就要重算。
