---
title: "ADR-010: P3 先只切 prefill 的 FFN，放置只选一个比例"
slug: "adr-010-p3-ane-prefill-split"
source: "local"
status: "proposed"
updated: "2026-12-22"
tags: [adr, p3, ane, core-ml, core-ai, heterogeneous, prefill, planner, calibration]
summary: "草案。P3 分四步：先用一天量级的实验判断能不能做（go/no-go）；再把每层 FFN 沿中间维切给 GPU 和 ANE 并行算；再做 sydrix calibrate；最后从实测候选里选一个切分比例。DP Planner 推迟到 P5/P6，CPU AMX 推迟。运行时没有动态调度；ANE 框架（Core ML 或 Core AI）在 P3.0 之后定。含 1.3 倍目标的估算、内存代价、待定问题和验收表。"
---

# ADR-010：P3 先只切 prefill 的 FFN，放置只选一个比例

> **草案，引擎代码未开始。P3.0 已完成，结论是继续**：按实测推算三个模型约 1.4 倍，见 [`bench-p3-ane-feasibility-m2pro.md`](bench-p3-ane-feasibility-m2pro.md)。下面标「估算」的数字是测量之前写的，以报告为准。

## 背景

原计划（development-plan.md §5.2、§7 P3）是一次做齐：代价表、RooflineModel、层内算子 DAG 上的 DP Planner、因果流水、ANE 和 CPU 两个新后端。roofline 实测（[`bench-roofline-m2pro.md`](bench-roofline-m2pro.md)）之后，稠密模型上可选的放置已经很少：

- **Decode 不切。** GPU 单独就能读到 180–192 GB/s，三个单元合计上限约 187 GB/s，切了不会更快。
- **ANE 只在 M ≥ 128 时有效率**（M=256 时 8.7 TFLOPS，M=16 时 0.57）。能切的只有 prefill。
- **Prefill 的算力大头是矩阵乘。** 注意力依赖 KV，搬到 ANE 要来回同步；FFN 没有状态，最好切。

剩下的问题基本是「每层 FFN 切多少给 ANE」。为一个数写 DP 搜索不划算。

### 1.3 倍要求什么（估算）

以 P2 基线的 pp512 为准（3336 / 1215 / 474.5 tok/s），256 token 一块，假设小算子占 7%、GPU 与 ANE 互不争抢。ANE 的输入要等本层注意力算完，所以它**只能在 FFN 这一段里并行**，时限是切分后的 FFN 段，不是整层：

| 模型 | 现在每层 / 其中 FFN | 切给 ANE 的 FFN 比例 | **ANE 时限（含往返和转换）** | ANE 需要达到 | 额外权重 fp16 / int8 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0.6B | 2.74 / 1.53 ms | 41% | **0.90 ms** | 2.2 TFLOPS | 0.20 / 0.10 GiB |
| 1.7B | 7.52 / 5.25 ms | 33% | **3.5 ms** | 1.8 TFLOPS | 0.65 / 0.33 GiB |
| 4B | 15.0 / 10.3 ms | 34% | **6.9 ms** | 1.9 TFLOPS | 1.68 / 0.84 GiB |

- ANE 需要的算力约为实测峰值的 1/4，算力不是瓶颈。
- **最危险的是 0.6B**：0.90 ms 里要放下一次 Core ML 往返、格式转换和权重读取。
- 现有数据里，67 MB 权重的模型在 M=1 到 256 之间耗时几乎不变（1.6–2.0 ms），M=512 时 4.7 ms。推测小 M 时受读权重限制，即耗时 ≈ max(读权重, 计算)。待 P3.0 确认。

## 决策

### ① P3.0：先测，再决定做不做

用独立的小程序测，不改引擎主干。五个问题：

1. 真实 FFN 形状（三个模型，几种切分比例，M = 128 / 256 / 512）在 ANE 上的耗时。
2. fp16 与 int8 权重的速度、常驻内存和数值误差。
3. GPU 跑 GEMM 的同时 ANE 跑 FFN，两边各慢多少。
4. 从 Objective-C++ 调 Core ML 的往返耗时（现有的 50 µs 是从 Python 测的）。
5. Core ML 编译和加载的耗时，以及常驻内存是否等于权重大小。

**继续的条件**：按实测数推算，至少 1.7B 和 4B 的 pp512 能到 1.3 倍，且 4B 的额外内存在 dedicated 预算内。0.6B 达不到时，单独记录并修改退出标准，不为它加复杂度。都达不到就停下来重新讨论 P3，不往下写框架。

### ② P3.1：每层 FFN 沿中间维切开

```
          ┌─ GPU：中间维 [0, k)    ─┐
FFN 输入 ─┤                         ├─ 两份部分结果相加 → 残差
          └─ ANE：中间维 [k, d_ff) ─┘
```

- `down(silu(gate(x)) * up(x))` 按中间维分块后，结果正好是各块之和。切分本身不引入近似，只有加法顺序和 ANE 的 fp16 带来误差。
- 每层一次 ANE 调用，注意力和 KV 完全不动。28 层共约 1.4 ms 调用开销，约占 0.6B 一块目标耗时（59 ms）的 2.4%（估算）。roofline 报告建议一次调用包含多层，但那要把注意力也搬过去，先不做。
- 切分点取 256 的倍数，与 `q4_k` / `q6_k` 的超块对齐。`gate` / `up` 按行切，`down` 按列切，GPU 侧的 GEMM 需要支持只读一段列。
- ANE 的输入输出是 `[1, C, 1, M]` 的 fp16，引擎的激活是 f32 按行存，需要一个转置加转换的 GPU 内核。
- 最后一层的 FFN 只算输出行（通常 1 行），始终走 GPU。

**运行时没有动态调度**，只有固定的同步：

- **ANE 只做 256 一档**（P3.0：512 的加速比与它几乎相同，多一档要多一份模型）。现在的 `GpuPacer` 从 64 token 起按实测耗时调整分块，结果可以是任意数，而 ANE 只接受固定形状。启用 ANE 时，分块取 256；为防卡死需要更小时，那一块走纯 GPU。
- **每块只判断一次。** 大小正好是 256，就整块走 GPU + ANE；否则（包括尾块）整块走纯 GPU。
- **不做运行时调优。** 不按负载改比例，不做任务窃取；一边慢了，另一边就等。只有 ANE 出错或内存紧张时，才整体退回纯 GPU。

### ③ P3.2：`sydrix calibrate`

- 先写格式规格（`docs/specs/`），再写代码。位置 `$SYDRIX_HOME/calib/<chip-id>/<model>/`，芯片 ID 只取自 `sdx_chip_id()`。
- 内容：每个候选切分的实测耗时、Core ML 子图、模型文件标识。标识不符就视为没有校准。
- 没有校准文件时行为与现在完全相同，即纯 GPU。

### ④ P3.3：从实测候选里选一个比例

- 候选是有限的几个 k。每个都实测整层耗时，选最快的；没有一个比纯 GPU 快就用纯 GPU。
- 全模型用同一个 k，加载期定下，运行期不变。
- `hetero/` 只依赖 `core` 和 `format`：输入是测量数据，输出是切分方案，不碰硬件，所以不用 GPU 就能测。有代码时才在 `check_layers.py` 里登记。

### ⑤ 推迟的部分

| 内容 | 推迟到 | 理由 |
| :--- | :--- | :--- |
| 算子 DAG 上的 DP 搜索 | P5 / P6 | 专家和循环状态带来真正的组合选择时才用得上 |
| CPU AMX 参与 prefill | P3 验收之后再看 | AMX 与 GPU 争总线，且占用前台应用的 P 核 |
| 分块之间的因果流水 | P3.1 不达标时再考虑 | 要同时持有两块的激活和 KV 写入顺序，复杂得多 |

## 待定

**ANE 用哪个框架。P3.0 之后建议用 Core ML**：往返开销已经够小，没有必要为此升级系统。 苹果在 macOS 27 推出了 Core AI，也支持 ANE。本机是 macOS 26.5.1，目前只能用 Core ML。

| | Core ML | Core AI |
| :--- | :--- | :--- |
| 系统要求 | 现在就能用 | macOS 27 起 |
| 与 GPU 衔接 | 每层由一个 CPU 线程中转 | [`ComputeStream`](https://developer.apple.com/documentation/coreai/computestream) 可绑定 `MTLCommandQueue`，也许能省掉中转（未验证） |
| 接口语言 | Objective-C，能直接接 C++ | Swift，要多一层桥接，并修改 D8 |

- P3.0 用 Core ML 测。算力和读权重速度主要取决于硬件，换框架后大体仍可参考；同步开销要重测。
- 如果瓶颈是每层的同步，且用户愿意升级系统，就优先试 Core AI。
- 不论选哪个，框架类型都不出 `backends/ane/`。

**int8 权重与 ADR-002 冲突。** ADR-002 要求无损保留源量化。fp16 副本不需要再量化一次，但 4B 要多占约 1.7 GiB；int8 减半，却是对 `q4_k` / `q6_k` 解码值的二次量化。P3.0 实测：两者大体同速，int8 内存减半（4B 切 42% 时约 1.05 对 2.1 GiB），加回残差后的最差余弦为 0.99994 对 0.99996。更低位数也能在 ANE 上跑，但只省内存、不提速：6 bit 再省四分之一，误差约为 int8 的两倍；4 bit 再省一半，误差约为 int8 的 8 倍以上，要先过 logits 对拍才能考虑。由用户决定。

**数值验收看哪个量。** ANE 的 FFN 输出在第一个 token 上余弦会低于 0.999（该行范数约 0.1，绝对误差约 0.001），加回残差后没有影响。建议启用 ANE 时逐层余弦改看层输出 `layers.N.out`，logits 和 top-1 的标准不变。这会放宽 ADR-003 的用法，由用户决定。

## 备选方案

1. **按原计划一次做齐**：在不知道 ANE 能否按时返回之前就写搜索框架，风险最大的部分最晚才验证。不选。
2. **整层（含注意力）放 ANE**：调用次数少，但 KV 要在两边同步，prefill 之后 GPU 才能 decode。不选。
3. **沿 token 维切**：两边都要完整权重，内存加倍。不选。
4. **私有接口 `_ANEClient`**：系统升级就可能失效，计划里已排除。不选。
5. **按层切，前几层给 ANE、后几层给 GPU**：同一块内两边仍是串行，只有加上因果流水才有收益。不选。

## 后果

- P3 的新代码集中在 `backends/ane/`、`hetero/` 和 FFN Block 的一条分支；decode 路径不变。
- 额外内存计入 `MemoryLedger`，准入时一并计算。它是系统级 wired 内存，不出现在进程占用里，必须主动登记；内存不够就退回纯 GPU，不缩短上下文。
- ANE 前向的数值与 GPU 不再逐位相同，验收按余弦和 top-1，不按逐位一致。

## 验收（P3.4）

| 项 | 标准 |
| :--- | :--- |
| 速度 | pp512 ≥ 1.3 倍 P2 基线（P3.0 之后按实测修正） |
| 数值 | 逐层余弦 ≥ 0.999，top-1 ≥ 99%，与 ADR-003 相同 |
| Decode | tg128 退化 < 1% |
| 内存 | 不超预算；看门狗到 L3 时 1 秒内释放，含 ANE 侧 |
| 退回 | 无校准文件、标识不符、Core ML 加载失败时自动用纯 GPU，结果与现在一致 |
| 稳定 | `scripts/dev stress` 通过 |

## 关联

- 修改 development-plan.md §5.2 第 3 条、§7 P3 和 D7 的实施顺序；目标不变。
- 依据：[`bench-p3-ane-feasibility-m2pro.md`](bench-p3-ane-feasibility-m2pro.md)、[`bench-roofline-m2pro.md`](bench-roofline-m2pro.md)、[`bench-p2-gpu-m2pro.md`](bench-p2-gpu-m2pro.md)。
- 约束：[ADR-002](adr-002-gguf-input-lossless-quant.md)（无损）、[ADR-003](adr-003-validation-tiers.md)（验证分档）、[ADR-007](adr-007-memory-ledger-and-awareness.md)（内存准入）。
