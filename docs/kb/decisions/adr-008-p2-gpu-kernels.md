---
title: "ADR-008: P2.4 GPU 性能设计（逐核计时、按 M 选核、decode / prefill 注意力、generate 流水线、融合）"
slug: "adr-008-p2-gpu-kernels"
source: "local"
status: "accepted"
updated: "2026-12-25"
tags: [adr, p2, performance, metal, gemv, gemm, attention, sampling, c-abi]
summary: "P2.4 的落地设计：先用 encoder 级时间戳逐核计时；matmul 按行数 M 选 GEMV 或 GEMM，线程组形状进 ChipProfile；decode 注意力在线程组内沿 KV 加宽；prefill 用 simdgroup_matrix GEMM 与分块注意力；sdx_session_generate 用 GPU 采样做两级流水线；融合最后做。含工作拆分、文件归属和验收。"
---

# ADR-008：P2.4 GPU 性能设计

## 背景

范围、验收门槛和 6 个接缝见 [ADR-006](adr-006-p2-scope-and-decisions.md)。本文只写怎么做。先建了逐核计时（①），再按数据定顺序。

P1 内核在 4B q4_k_m 上 decode 14.5 tok/s。只加单 token GEMV 之后（2026-12-22，Release，`scripts/dev profile-ops`）：

| 模型（q4_k_m，深度 0） | P1 | 单 token GEMV 后 | llama.cpp b13151 | 门槛 |
| :--- | ---: | ---: | ---: | ---: |
| 0.6B | 65.8 | 167.9 | 209.2 | 230 |
| 1.7B | 31.0 | 104.5 | 108.0 | 119 |
| 4B | 14.5 | 51.7 | 50.1 | 57.7（75% 带宽） |

0.6B 剩下的时间：深度 0 时 GEMV 54%、注意力 26%、其余小算子 20%；深度 1024 时注意力占 90%（44 ms / 步，有效带宽只有 2.7 GB/s）。

## 决策

### ① 逐核计时

`OpProfiler`（`engine/src/backends/metal/op_profiler.hpp`）挂上后，每个算子单独一个 encoder，用 GPU 计数器在 encoder 边界打时间戳（M2 不支持逐 dispatch 采样）。它只拆分时间，绝对速度一律以不挂计时器的运行为准。入口是 `scripts/dev profile-ops <model.sdx> [--depth D] [--prefill P] [--gemv q4_k=2x2]`，不进 C ABI。每个性能改动都附前后对照。

### ② matmul 按 M 选核

`MetalOps::matmul` 是唯一的选核处，内核与形状放在 `Kernels` 的表里（`MatmulKernel`）：

| M（本次前向的行数） | 内核 | 状态 |
| :--- | :--- | :--- |
| 1 … `gemm_min_rows` − 1 | `k_gemv_<dtype>`：每个 SIMD 组算 `rows_per_sg` 行，x 只读一次；M > 1 时每行各 dispatch 一次 | 完成 |
| ≥ `gemm_min_rows` | `k_gemm_<dtype>`：simdgroup_matrix，64 行 × 32 token × K 步长 32 的瓦片，权重在 threadgroup 内反量化成 half（舍入误差 ≤ 3e-4，golden 不变；4B pp512 比 f32 瓦片快 11%） | 完成 |

- 形状与阈值在 `ChipProfile`，经 function constant 或 dispatch 传入。M2 Pro 实测：q4_k、q6_k 用 2 行 × 2 个 SIMD 组，q8_0 用 4 × 2；一次 8 行会慢约 20%。
- 反量化函数按 dtype 写在共享头文件 `common/sdx_dequant.h`，GEMM 与 embedding 只是外壳，P5 的 MoE GEMM 复用（接缝 ②）。GEMV 为了让多行共享 x，把反量化和点积写在一起，不走这套函数。
- **2026-12-22：删除 P1 的小 M 内核 `k_matmul_*`。** 它只用到 20–55 GB/s，4B 上比「逐行跑 GEMV」和 GEMM 都慢。4B q4_k_m 整次前向：

  | M | 2 | 3 | 4 | 5 | 6 | 8 |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | `k_matmul`（旧） | 62.7 ms | 65.6 ms | 71.2 ms | — | 86.7 ms | 106.2 ms |
  | 现在 | 29.5 ms | 41.9 ms | 54.5 ms | 67.1 ms | 79.4 ms | 82.5 ms |

  阈值 `gemm_min_rows`：q8_0 为 4，q4_k / q6_k 为 7（f16 未调，取 3）。0.6B 的 M = 6 慢约 0.3 ms，其余测过的点持平或更快。
- **GEMM 瓦片改为三种形状（2026-12-23，P5）**：原来只有 64 列 × 32 token。每个权重在一个瓦片里只反量化一次，所以瓦片里 token 越多越快；但不足的 token 照样要乘。现在是 64 × 64、64 × 32，专家另有 128 × 16。每种形状单独编译（`SDX_FC_GEMM_SHAPE`）：两种编进同一个管线时，每一种都会变慢。
  - 稠密矩阵一次只用一种形状（`dense_tile_shape()`）。为零头再派发一次，等待的时间比省下的多：80 token 时慢 12%。
  - 专家按剩余 token 数切瓦片（`sdx_moe_tile_shape()`）。真实文本上每块 512 token，只用 64 × 32 时乘法多算 26%。
  - 往 threadgroup 内存写数据的地址在 K 循环外算好，循环里只剩常量偏移；收尾写回不再用除法。这两处让专家的 GEMM 再快 5%。
  - 交替对照（tok/s，旧 → 新）：4B q4_k_m 512 token 480 → 535；1.7B 40 / 80 / 300 token 735 / 1016 / 1151 → 720 / 997 / 1226（300 token 是改地址之前测的）；Mellum 1024 token 722 → 786。
  - 试过但没用：让没有 token 的 SIMD 组跳过乘法（整组跳过不变，按 8 行细分慢 9%）；每块 1024 token（Mellum 一层约 50 ms，超过命令缓冲上限）。2026-12-24 起块的大小由模型决定（`BlockFootprint::full_speed_rows`）：专家越多，每个专家分到的 token 越少，填满矩阵瓦片要的块越大。Mellum 算出来仍是 512，Ling 是 1024。
- **一两个 token 的 matmul 输入用 half（2026-12-23，P5）**：范数、注意力、swiglu 的输出除以 32 存成 half（`sdx_half_input.h`），GEMV 少读一半激活。0.6B 单 token 从约 235 提到 247 tok/s，4B 从 57.4 提到 59.7。代价是 0.6B q4_k_m 的 1024 token 对照里，与参考不同的从 1 个增加到 4 个，都是前两名几乎相等的位置。更长的 pass 不受影响。
- **两个 token 共享一次权重读取（P5）**：GEMV 编译成一次算两个 token（`SDX_FC_GEMV_TOKENS`）。稠密矩阵两个 token 只要一个的 1.3 倍时间，专家要 1.7–2.1 倍，因为相邻 token 选中的专家大多不同。完整 Mellum 一步 11.80 → 19.47 ms，MTP 因此搁置（见[开发计划](../../dev/development-plan.md) P5）。

### ③ decode 注意力（M = 1）

- 新内核 `k_attention_decode`：一个线程组算一个 query head，组内多个 SIMD 组交错分担 key（第 s 个 SIMD 组处理 key s, s + S, …），每个 lane 持有 head_dim / 32 个维度，K、V 都连续读取；各自做在线 softmax，最后在 threadgroup 内存里合并。SIMD 组数进 ChipProfile。
- 同一个 KV head 的多个 query head 共享读取（GQA）和跨线程组 split-K 都先不做，单线程组方案实测不够再加。
- 参数预留 `kv_begin`（滑动窗口起点，接缝 ⑥），本阶段恒为 0。
- **长上下文换用矩阵内核（2026-12-25，P7）**：`k_attention_token`（[ADR-017](adr-017-less-waiting.md) ④）每个 key 要做一次 `simd_sum` 和两次 `exp`，32 个 lane 算的是同一个数，所以慢在 softmax，不在读缓存。`k_attention_token_matrix` 把一个 KV 头的最多 8 个 query 头当成矩阵的 8 行，一次给 32 个 key 打分、加权、求和，每个 lane 管一个 key。一个 SIMD 组就是一个线程组，各扫一部分 key 块，部分和写进 scratch，再由 `k_attention_token_merge` 合并。

  | 深度 | 模型（query 头 / KV 头 × 头宽） | 注意力，每个 token | decode |
  | ---: | :--- | ---: | ---: |
  | 8000 | Nemotron（40 / 8 × 128） | 2.06 → 0.91 ms | 52.5 → 55.8 tok/s |
  | 30000 | Nemotron | 7.71 → 2.91 ms | 40.5 → 50.2 tok/s |
  | 8000 | Qwen3.5（16 / 4 × 256） | 2.84 → 1.95 ms | — |
  | 20000 | Qwen3.5 | 6.89 → 4.08 ms | 40.2 → 45.1 tok/s |
  | 16000 | Mellum 的全局层（32 / 4 × 128） | 3.63 → 2.52 ms | 72.0 → 77.1 tok/s |

  - 读缓存从 64 提到约 150 GB/s（上限 192.9）。从 `attention_matrix_min_keys` = 2048 个 key 起使用：第二次派发每层约 20 µs，短上下文和只看 1024 个 key 的窗口层用它反而慢。约 128 个 SIMD 组最快，再多时合并变慢。两个数都在 `ChipProfile`，`tune-gpu` 会扫。
  - 试过但没用：沿用逐 key 的循环，只让所有 query 头共用一次读取、再把 key 分给多个线程组。深度 8000 时从 2.01 变成 3.18 ms：重复读的部分原本就由 GPU 缓存供给，不是瓶颈。

### ④ prefill 注意力（M 较大）

`k_attention_prefill`（已完成）：一个线程组（4 个 SIMD 组）处理一个头的 32 个 query，key 每步 128 个；每个 SIMD 组先算 32 个 key 的 QKᵀ，再算 32 个输出维度的 PV，都用 simdgroup_matrix。在线 softmax 在 threadgroup 内存里做，块之后的 key 整块跳过。

- 只支持 head_dim 128（全部 Qwen3）；其他头宽用 `k_attention`，它慢约 8 倍。
- key 按 8 个一组读，最后一组不能越过缓存末尾。所以会话的 KV 容量总是向上取整到 8 的倍数（`StatePool::capacity`，2026-12-23）；之前容量不是 8 的倍数时，写到末尾的那一块会退回慢内核（0.6B 224 token：648 ms，应为 106 ms）。
- 9 个 query 起使用。浅上下文下 48 行以内比 `k_attention` 慢 2–3%，但每个 key 的开销低数倍，「长上下文 + 短追加」更划算。
- pp512 注意力耗时：0.6B 148 → 24 ms，4B 364 → 62 ms。
- **softmax 改为一个 lane 管一行（2026-12-23，P4）**：原来 32 个 lane 横着扫一行的 32 个 key，每行要做一次 `simd_max` 和一次 `simd_sum`；现在每个 lane 用 `float4` 处理自己那一行，不再跨 lane 归约。再给「32 个 key 都有效」单独一条没有判断的路径。单个 dispatch（16 头、256 行）：深度 2048 从 2.67 降到 1.63 ms，深度 0 从 0.29 降到 0.20 ms，结果最多差 3e-7。

### ⑤ `sdx_session_generate` 与 GPU 采样

- 语义：最多生成 `max_tokens` 个 token，遇到停止 token、上下文满、回调要求停止或内存压力时结束，返回结束原因。回调按已接受的 token 逐个触发，将来投机解码一步可以接受多个（接缝 ④）。
- GPU 采样：贪心，以及 temperature + top-k（1…64）+ top-p + min-p。其他组合（不限 top-k 的采样、重复惩罚）在 `generate` 内部退回 CPU 采样，逐步同步，结果规则不变。
- 流水线：采样写进 token buffer，下一步前向直接读它，所以第 t + 1 步可以在第 t 步完成前提交，最多两步在飞。停止时丢弃多算的一步：KV 按位置覆盖，只需回退 `history`。
- 停止时的状态与逐个 `decode` 完全一致：已接受的 token（含停止 token）都在上下文里。
- 随机数：每个位置的种子是 `step_seed(seed, position)`，CPU 和 GPU 路径共用。
- C ABI 版本升到 3；`sdx_session_decode` 保留，约束解码继续用它。接口见 [c-abi.md](../../specs/c-abi.md) §4.3.1。
- 实现要点（与上面“只需回退 history”相比多做了两处）：
  - 待用 logits 在两个缓冲之间按步交替（`GpuState::logits` 与 `logits_alt`），所以结束时已在跑的那一步只会写另一个缓冲，最后一个被接受的 token 的 logits 原样保留，之后的 `decode` 不必重算最后一步。
  - 采样内核分两个 dispatch：`k_sample_topk`（64 个线程组各取自己词表切片的 top-k，按“上一轮的赢家之后的最佳”做 k 轮选择，每轮一次 barrier）与 `k_sample_merge`（一个线程组合并候选，再由一个线程按 CPU 采样器的顺序做窗口 / top-p / min-p / 抽样）。贪心是 k = 1 的同一条路径。均匀随机数由 CPU 在编码时用 `step_uniform(seed, 位置)` 算好，作为参数传入。
  - token 槽、候选暂存和第二份 logits 都在 StatePool 里（`fixed_bytes()` 计入）；同一队列里的命令缓冲按顺序执行，所以第 t + 1 步无需等待第 t 步的 token 回到 CPU。

### ⑥ 融合与编码

最后做，且每一步都要实测有收益才保留（arXiv:2610.31479 测得单纯减少 dispatch 收益很小）。候选：并发 encoder 加显式 barrier、GEMV 尾部直接加残差、RMSNorm 与残差加合并。

### ⑦ 按模型形状特化（2026-12-22 追加）

引擎只跑加载时已知的模型，所以能在加载时定下的就不留到每次 dispatch：

- `ExecutionPlan::matrix_shapes` 列出模型里不同的（dtype, 行, 列, 输出宽度），后端给每种形状编译一套 gemv / matmul / gemm，几何参数是函数常量（`common/sdx_specialize.h`）。`MatrixPart::shape` 是编号，decode 时查表取内核。计划之外的矩阵（内核测试）用通用版本。
- `ExecutionPlan::head_shapes` 同理：`k_attention_decode` 按（头数、KV 头数、head_dim）编译，步长折进寻址。`k_attention_prefill` 特化后没有收益，保持读参数。
- 整数转 `half` 用位拼接代替转换指令（`sdx_dequant.h` 的 `sdx_u10_to_half`），结果精确。

### ⑧ 最后一层只算要输出的行（2026-12-22 追加）

prefill 只需要最后一个 token 的 logits。最后一层的 mixer 仍处理全部行（要写满 KV），之后的 FFN 只算需要输出的行；llama.cpp 也这样裁剪。需要全部 logits 或挂了 tap 时不裁剪。FFN 如果以后有自己的状态，也不裁剪。

### 实测结果（2026-12-22，M2 Pro，q4_k_m，3 次）

| 步骤 | 0.6B tg128@d0 / pp512 | 1.7B | 4B |
| :--- | ---: | ---: | ---: |
| 合并 generate 之后 | 251.4 / 3143 | 120.2 / 1138 | 56.5 / 447 |
| 按形状特化 | 254.9 / 3251 | 122.1 / 1181 | 56.7 / 464 |
| 融合（add + norm；QK norm + RoPE + 写 KV） | 261.8 / 3278 | 122.0 / 1185 | 57.0 / 465 |
| 位拼接转换（q4_k、q6_k GEMV） | 261.3 / 3273 | 124.6 / 1186 | 58.7 / 465 |
| decode 注意力特化 + 最后一层裁剪 | 259.8 / 3330 | 125.0 / 1215 | 58.9 / 474 |
| llama.cpp b13151（与上一行同一次运行） | 213.0 / 3599 | 113.0 / 1314 | 53.4 / 517 |
| 比值（门槛 1.1 / 0.9） | 1.220 / 0.925 | 1.107 / 0.925 | 1.103 / 0.917 |

六项门槛全部通过，4B 有效带宽 147.3 GB/s（门槛 144）。4B 和 1.7B 的 decode 余量不到 1%。0.6B 的 llama.cpp decode 在不同运行之间有约 8% 的波动（213–231），按最快的 231 算比值仍有 1.12。

试过但没有收益，不要重复试：

| 尝试 | 结果 |
| :--- | :--- |
| 并发 encoder 加显式 barrier | 无收益，算子基本是一条依赖链 |
| q4_k GEMV 按字节读取 | 150 → 123 GB/s |
| q4_k 高字节半字节用 f32 位拼接 / 移位 | 129 / 120 GB/s |
| q8_0 GEMV、`k_gemm_*` 用位拼接 | 无收益（分别受带宽和矩阵乘限制） |
| swiglu 按 float4 计算 | 无收益，受带宽和 dispatch 开销限制 |
| prefill 注意力写死头形状 | 无收益（61.6 → 61.4 ms / 512 token） |
| 改 GEMV 线程组形状（q4_k 7 种、q6_k 5 种） | 现值 2×2 最好或持平 |
| `k_gemm_q4_k` 两次迭代共用一次读取 | 慢 5%；再展开循环则慢约 40% |
| `k_gemm_q6_k` 每 256 个权重读一次缩放系数，和 `k_gemm_q4_k` 一样 | 无收益（2026-12-25，Qwen3.5-4B 1024 token，A/B/B/A：193.3 / 194.3 / 194.9 / 194.9 ms；58 token 也相同） |
| `k_channel_rows` 每线程搬 4×4 个值（ANE 与 GPU 之间的交接），不再逐值搬 | 整段对话无收益（2026-12-26，长对话，A/B/B/A）：Qwen3.5-4B 20.51 / 20.42 / 20.48 / 20.39 s，Nemotron 18.74 / 18.69 / 18.72 / 18.76 s。逐算子计时时 `from_channel_rows` 快了约三成（580 → 423 ms、634 → 435 ms），但 Nemotron 紧跟其后的 `relu2` 从 356 升到 454 ms |
| `k_attention_prefill` 让共用 KV 的几个头一起算，KV 只读一遍 | 没有写，上限太低（2026-12-26，Qwen3.5-4B，从空对话读入 8192 token，A/B/B/A）：把 KV 的地址固定在 128 个 key 之内、计算量不变，注意力只从 1604 / 1608 ms 降到 1551 / 1555 ms，占整个 prefill 的 0.3%；瓶颈是矩阵乘，不是带宽 |

减少 dispatch 的收益低于估计：融合后的一次 dispatch 要 9–14 µs，而不是原来单个小算子的约 5 µs。

## 工作拆分

| 工作 | 文件 | 谁做 |
| :--- | :--- | :--- |
| ① ② GEMV、③、④、⑥、全部实测与调参 | `gemv/`、`attention/`、`ops.*` | 主会话 |
| ② GEMM | `gemm/`、`common/sdx_dequant.h`、`tests/test_gemm.cpp` | subagent |
| ⑤ generate + GPU 采样 | `sampling/`、`session.*`、C ABI、Rust 三个 crate、`tests/test_generate.cpp` | subagent |
| ADR-007 验收缺口、`smoke_models` 跳过 | `tools/bench/stress/`、`smoke_models.rs` | subagent |

subagent 各自在独立 worktree 里工作，只跑合成小模型的测试；真实模型和所有计时由主会话串行执行（16 GB 机器曾因并行跑模型卡死，见 ADR-007）。

## 验收

- 数值：全部合成模型对拍、0.6B golden（q8_0、q4_k_m）、smoke 通过；decode 路径零堆分配。
- 性能：ADR-006 第 3 条的门槛；报告写入 `bench-p2-gpu-m2pro.md`。
- 交互：`scripts/dev stress` 重跑，单个命令缓冲不超过上限的 2 倍。

## 备选方案

- **逐算子一个命令缓冲来计时**：实现更简单，但每次提交都让 GPU 空转并降频，小算子的数字会偏大。不采用。
- **小 M 直接用 simdgroup MMA 寄存器内反量化**（llama.cpp `mul_mv_mma`、MLX `qmv_mma`）：对 MTP 和 MoE 有价值，P2 没有使用者。P5 搁置 MTP 之后仍没有使用者。
- **照搬 llama.cpp 的跨线程组 split-K**：每层多一次归约 dispatch，先看单线程组方案够不够。

## 关联

- [ADR-006](adr-006-p2-scope-and-decisions.md)、[ADR-007](adr-007-memory-ledger-and-awareness.md)
- 笔记：[llama-cpp-metal-kernels](../thesis/notes/llama-cpp-metal-kernels.md)、[mlx-metal-kernels](../thesis/notes/mlx-metal-kernels.md)、[flash-attention-and-flash-decoding](../thesis/notes/flash-attention-and-flash-decoding.md)
