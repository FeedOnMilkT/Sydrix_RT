---
title: "ADR-010: P3 先只切 prefill 的 FFN，放置只选一个比例"
slug: "adr-010-p3-ane-prefill-split"
source: "local"
status: "accepted"
updated: "2026-12-22"
tags: [adr, p3, ane, core-ml, core-ai, heterogeneous, prefill, roofline, calibration]
summary: "prefill 时把每层 FFN 沿中间维切给 GPU 和 ANE 并行算；切分比例在校准阶段由扩展 roofline 模型预测、引擎实测修正后选定，运行时没有动态调度。ANE 副本默认 int8、可选 int4；Core ML 与 Core AI 在同一接口后，Core AI 待 macOS 27 SDK。DP Planner 与 CPU AMX 推迟。实测 pp512 1.17 / 1.49 / 1.59 倍。ANE 路径按 99% 的 token 逐层余弦 ≥ 0.999 且 top-1 ≥ 99% 验收。"
---

# ADR-010：P3 先只切 prefill 的 FFN，放置只选一个比例

> **已实现（Core ML）。** 实测 pp512 为纯 GPU 的 1.17 / 1.49 / 1.59 倍（0.6B / 1.7B / 4B），见 [`bench-p3-split-calibration-m2pro.md`](bench-p3-split-calibration-m2pro.md)；动手前的可行性测量见 [`bench-p3-ane-feasibility-m2pro.md`](bench-p3-ane-feasibility-m2pro.md)。下面标「估算」的数字是测量之前写的，以报告为准。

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
- 前 `n_layers // 9` 层也始终走 GPU（2026-12-22 补充）：它们在 ANE 上误差最大，又会被后面逐层放大。

**运行时没有动态调度**，只有固定的同步：

- **ANE 只做 256 一档**（P3.0：512 的加速比与它几乎相同，多一档要多一份模型）。现在的 `GpuPacer` 从 64 token 起按实测耗时调整分块，结果可以是任意数，而 ANE 只接受固定形状。启用 ANE 时，分块取 256；为防卡死需要更小时，那一块走纯 GPU。
- **每块只判断一次。** 大小正好是 256，就整块走 GPU + ANE；否则（包括尾块）整块走纯 GPU。
- **不做运行时调优。** 不按负载改比例，不做任务窃取；一边慢了，另一边就等。只有 ANE 出错或内存紧张时，才整体退回纯 GPU。

### ③ P3.2 / P3.3：校准阶段用 roofline 模型找切分比例

原来分成「实测候选」和「选一个」两步，现在合成一个离线模块，入口是 `scripts/dev ane-calibrate <model>`。做法取自 HeteroMosaic（[笔记](../thesis/notes/heterogeneous-papers.md) §2）：扩展 roofline 给出预测，实测决定取舍。它的 GEMM 沿 M / K / N 切分，这里 `gate` / `up` 是 N 切、`down` 是 K 切，只用在 FFN 上。

一块的耗时模型，`n` 是给 ANE 的单元数：

```
T(n) = 固定部分 + 层数 × [ max( GPU(d_ff − n), ANE(n), 读取字节 / 共享带宽 ) + 交接 ]
单元耗时 = 调用开销 + max( 浮点数 / (效率 × 峰值), 字节 / 带宽 )
```

- **硬件参数全部来自 `roofline.json`**：两边的峰值和带宽、共享带宽、ANE 调用开销、GPU 提交往返。代码里没有芯片名，也没有按模型写死的比例。
- **三个量由实测拟合**：GPU 效率、ANE 效率（起始值 0.7 / 0.4，取自论文）和固定部分。引擎通过 `unit_busy_fraction` 报告 ANE 每次调用的耗时。
- **循环**：预测最优 → 建图 → 在引擎里实测 pp512 → 重新拟合，直到模型给不出更快的点；再试最快点两侧的邻居，两侧都不更快才停。最多建 6 次图。
- **只信实测**：取距最快 2% 以内、`n` 最小的那个（省内存）；不比纯 GPU 快 3% 以上就不切。
- 候选图建在临时校准目录里，胜出的才换到正式位置。中途失败不影响原有的图。
- 位数只影响内存，不影响速度，所以 int4 用 int8 的图搜索，再按结果建 int4。

代码在 `tools/ane/`：`split_model.py`（纯算法，有单元测试）、`build_ffn.py`（建图）、`calibrate.py`（循环和安装）。引擎只读结果，加载后不再变，所以不需要 C++ 的 `hetero/` 模块；P5 / P6 有真正的组合搜索时再加。磁盘格式见 [`ane-artifacts.md`](../../specs/ane-artifacts.md)。没有图、或图与权重不匹配时，行为与纯 GPU 完全相同。

### ④ 权重位数与框架

- **ANE 副本默认 int8，可选 int4**（用户决定）。这是 ADR-002 无损要求的例外，只限 ANE 的这份副本；GPU 用的权重不变。前端选项是 `--ane int8|int4|off`，C ABI 是 `sdx_load_options.ane_weights`。
- **两种位数都是查找表**（2026-12-22 改，int8 原为线性对称）：每 16 行一张表，同样的内存和速度，误差更小。
- **图不会溢出，溢出也到不了用户**：乘积的上界由权重推出并据此缩放；引擎检查每次输出，有非有限值就丢弃并改用 GPU。
- **Core ML 和 Core AI 都接在同一个接口后面**（用户决定）：`backends/ane/graph_set.hpp` 的 `GraphSet` 只有输入面、输出面和 `run(i)`；`frameworks.cpp` 里每个框架一行，按顺序取第一个可用的。框架名只出现在 `backends/ane/`、磁盘目录名和建图工具里，运行时、C ABI、Rust 都看不到。
- **Core AI 目前只有占位的一行，没有实现**：它要 macOS 27 的 SDK，本机没有，写了也无法编译和测试。

### ⑤ ANE 路径的数值标准（用户 2026-12-22 确认）

**≥ 99% 的 token 每层输出 `layers.N.out` 与纯 GPU 的余弦 ≥ 0.999，且 top-1 一致率 ≥ 99%。** 只用于 ANE 路径的 int8；int4 只报告；纯 GPU 仍按 [ADR-003](adr-003-validation-tiers.md)，每个 token 都要 ≥ 0.999。

- **按六段文本合计判**（用户 2026-12-22 晚确认）：开发计划、英文、中文、代码、中英文对话各 1024 token，定义在 `tests/golden/qwen3-cases.toml`。单独一段会因为一两个 token 翻转。top-1 的参照：0.6B 是 HF，1.7B 和 4B 是纯 GPU。
- **4B 就在线上。** 用户接受过 98.96%（1520 / 1536）；那次的英文段是第三方手册，不能入库，换成 `AGENTS.md` 后是 1522 / 1536，图没有变。所以测试里不设例外，但图或文本再变，它可能重新掉到 99% 以下；另一个办法是多留几层在 GPU，会损失加速。
- 看层输出而不是 FFN 输出：第一个 token 的 FFN 输出范数只有约 0.1，绝对误差约 0.001 就会让余弦低于 0.999，加回残差后没有影响。
- 按 token 比例而不是最差值：个别 token 会把小误差逐层放大。0.6B int8 的 256 个 token 里有 1 个最差到 0.972，之后收敛，其余都 ≥ 0.999。

### ⑥ 推迟的部分

| 内容 | 推迟到 | 理由 |
| :--- | :--- | :--- |
| 算子 DAG 上的 DP 搜索 | P5 / P6 | 专家和循环状态带来真正的组合选择时才用得上 |
| CPU AMX 参与 prefill | P3 验收之后再看 | AMX 与 GPU 争总线，且占用前台应用的 P 核 |
| 分块之间的因果流水 | P3.1 不达标时再考虑 | 要同时持有两块的激活和 KV 写入顺序，复杂得多 |

## 待定

**Core AI 何时实现。** 要先有 macOS 27 和对应的 Xcode。它的 [`ComputeStream`](https://developer.apple.com/documentation/coreai/computestream) 可绑定 `MTLCommandQueue`，也许能省掉每层的 CPU 中转（未验证）；接口是 Swift，要加一层桥接并修改 D8。

## 备选方案

1. **按原计划一次做齐**：在不知道 ANE 能否按时返回之前就写搜索框架，风险最大的部分最晚才验证。不选。
2. **整层（含注意力）放 ANE**：调用次数少，但 KV 要在两边同步，prefill 之后 GPU 才能 decode。不选。
3. **沿 token 维切**：两边都要完整权重，内存加倍。不选。
4. **私有接口 `_ANEClient`**：系统升级就可能失效，计划里已排除。不选。
5. **按层切，前几层给 ANE、后几层给 GPU**：同一块内两边仍是串行，只有加上因果流水才有收益。不选。

## 后果

- P3 的新代码集中在 `backends/ane/`、`runtime/ffn_offload` 和 `tools/ane/`；decode 路径不变。
- 额外内存计入 `MemoryLedger`，准入时一并计算。它是系统级 wired 内存，不出现在进程占用里，必须主动登记；内存不够就退回纯 GPU，不缩短上下文。为此图在会话的 KV 分配完之后才加载，只用剩下的内存；准入规则见 [ADR-007](adr-007-memory-ledger-and-awareness.md) ②。
- ANE 前向的数值与 GPU 不再逐位相同，验收按余弦和 top-1，不按逐位一致。

## 验收（P3.4）

| 项 | 标准 |
| :--- | :--- |
| 速度 | pp512 ≥ 1.3 倍 P2 基线。0.6B 只到 1.17 倍，按 ① 单独记录，不为它加复杂度 |
| 数值 | 见 ⑤（三个模型都通过：99.9% / 99.9% / 99.1%） |
| Decode | tg128 退化 < 1% |
| 内存 | 不超预算；看门狗到 L3 后，引擎 1 秒内放完（看进程占用），系统 1.5 秒内收回 KV 和 ANE 副本（看 wired）。原标准是全部 1 秒，用户 2026-12-22 晚改：GPU 驱动在最后一次使用后还会占住内存约 1 秒。实测两次 0.19 / 1.23 s、0.11 / 1.19 s |
| 退回 | 无校准文件、标识不符、Core ML 加载失败时自动用纯 GPU，结果与现在一致 |
| 稳定 | `scripts/dev stress` 通过 |

## 关联

- 修改 development-plan.md §5.2 第 3 条、§7 P3 和 D7 的实施顺序；目标不变。
- 依据：[`bench-p3-split-calibration-m2pro.md`](bench-p3-split-calibration-m2pro.md)、[`bench-p3-ane-feasibility-m2pro.md`](bench-p3-ane-feasibility-m2pro.md)、[`bench-roofline-m2pro.md`](bench-roofline-m2pro.md)、[`bench-p2-gpu-m2pro.md`](bench-p2-gpu-m2pro.md)。
- 约束：[ADR-002](adr-002-gguf-input-lossless-quant.md)（无损）、[ADR-003](adr-003-validation-tiers.md)（验证分档）、[ADR-007](adr-007-memory-ledger-and-awareness.md)（内存准入）。
