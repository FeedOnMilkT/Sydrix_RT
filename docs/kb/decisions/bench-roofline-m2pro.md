---
title: "基准报告：M2 Pro（16 核 GPU）CPU/GPU/ANE roofline"
slug: "bench-roofline-m2pro"
source: "local"
status: "accepted"
updated: "2026-12-07"
tags: [bench, roofline, m2-pro, ane, gpu, cpu, amx, shared-bandwidth, gables, p0]
summary: "P0 退出项。M2 Pro 16GC 实测：GPU 读 192 GB/s、矩阵 5.6 TFLOPS；ANE FP16 8.7 TFLOPS（M≥256）但权重流只有 59 GB/s、每次调用 50 µs；AMX SGEMM 2.65 TFLOPS；三单元共享总线上限约 187 GB/s。结论：Prefill 异构有约 3 倍理论空间，Decode 由 GPU 独占总线，ANE 不适合 Decode。"
---

# 基准报告：M2 Pro（16 核 GPU）CPU/GPU/ANE roofline

> P0 退出项（development-plan.md §5.2、§7）。机器可读结果：`$SYDRIX_HOME/calib/apple-m2-pro-16gc/roofline.json`，回归基线：[`tools/bench/baselines/roofline-apple-m2-pro-16gc.json`](../../../tools/bench/baselines/roofline-apple-m2-pro-16gc.json)。

## 1. 环境与方法

| 项 | 值 |
| :--- | :--- |
| 机器 | Apple M2 Pro，**16 核 GPU**，6P + 4E CPU，16 核 ANE，16 GB LPDDR5（标称 200 GB/s） |
| 系统 | macOS 26.5.1，接电源 |
| 代码 | commit `f8322b7`（测量时的工作树与该提交的基准代码一致） |
| 原始数据 | `.scratch/bench/20261207-roofline/`（solo.json、ane.json、shared.json、各步日志） |
| 复现 | `scripts/dev roofline [--baseline]`（release 构建；约 4 分钟） |

- **GPU**（`tools/bench/roofline/roofline.metal` + `gpu_bench.cpp`）：512 MiB 共享缓冲区上的 float4 网格步进读/写/拷贝；每线程 8 条 FMA 依赖链测 ALU 峰值；每个 SIMD-group 8 条 `simdgroup_multiply_accumulate` 链测矩阵峰值；计时用 `GPUStartTime/GPUEndTime`，取 7 次中最快。
- **CPU**（`cpu_bench.cpp`）：NEON 流式读（1 线程 / 全部 P 核 / 全部 E 核 / 全部核心，用 QoS 引导 P/E 放置）；16 条 NEON FMA 链；Accelerate `cblas_sgemm`（AMX）1024–4096。
- **ANE**（`ane_roofline.py`）：Core ML ML Program，L 层 C×C 的 1×1 conv 串联（NPUMoE 的 Linear 写法），FP16，`CPU_AND_NE`；用 `MLComputePlan` 确认**所有 conv 都被放在 Neural Engine 上**。计时包含 Core ML 的单次调用开销（单独测出）。
- **共享带宽**：GPU、CPU（6 个 P 核线程）、ANE（256 MiB 权重的模型反复跑）的所有组合同时读内存 6 秒，各自统计达到的带宽。

## 2. 结果

### 2.1 各单元单独运行

| 单元 | 算力峰值 | 带宽 |
| :--- | :--- | :--- |
| GPU | 矩阵（simdgroup MMA）**5.6 TFLOPS**（f16 / f32 相同，约为理论值 16×128×2×1.398 GHz ≈ 5.73 的 97%）；标量 FMA f16 4.4 / f32 2.4 TFLOPS | 读 **192.5** / 写 190.0 / 拷贝 187.1 GB/s |
| ANE | FP16 **8.7 TFLOPS**（M=256 时最高） | 权重流 **59.4 GB/s** |
| CPU | AMX（Accelerate SGEMM）**2.65 TFLOPS** fp32；NEON 全核 f32 0.37 / f16 0.69 TFLOPS | 1 个 P 核 48 / 6 个 P 核 122 / 4 个 E 核 82 / 全部核心 120 GB/s |

ANE 算力随 token 数 M 的变化（C=2048，8 层）：

| M | 1 | 16 | 64 | 128 | 256 | 512 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| TFLOPS | 0.04 | 0.57 | 2.28 | 4.22 | **8.73** | 7.32 |

### 2.2 同步与调用开销

| 项 | 中位数 |
| :--- | ---: |
| GPU 空命令缓冲提交→完成（CPU 视角） | 18 µs |
| GPU 最小 dispatch 提交→完成 | 143 µs |
| `MTLSharedEvent` CPU→GPU→CPU 往返 | **12.6 µs** |
| Core ML（ANE）单次调用下限 | **50 µs** |

### 2.3 共享带宽（GB/s，同时运行）

| 组合 | GPU | CPU | ANE | 合计 |
| :--- | ---: | ---: | ---: | ---: |
| GPU | 180.2 | | | 180.2 |
| CPU | | 121.9 | | 121.9 |
| ANE | | | 58.3 | 58.3 |
| GPU + CPU | 112.9 | 73.7 | | **186.6** |
| GPU + ANE | 122.5 | | 57.7 | 180.2 |
| CPU + ANE | | 110.6 | 54.6 | 165.2 |
| GPU + CPU + ANE | 77.8 | 60.8 | 45.3 | 183.9 |

**总线上限约 187 GB/s**（标称 200 的 93%），Gables 模型成立：任何组合的合计都不超过这个值。

## 3. 结论（对设计的影响）

1. **Decode 由 GPU 独占总线。** GPU 一个单元就能读到 180–192 GB/s，几乎吃满总线；多单元同时读，合计并不增加。异构切分 Decode 不会更快，和 §5.1 的判断一致。
2. **ANE 不适合 Decode。** M=1 时只有 0.04 TFLOPS，权重流 59 GB/s 约是 GPU 的 1/3。companion 档位如果把 Decode 算子挪到 ANE，这部分会慢约 3 倍，只能挪小算子或接受降速。挪多少由 P4 实测决定，不预设。
3. **Prefill 异构空间约 3 倍（理论）。** ANE 8.7 + GPU 5.6 + AMX 2.65 ≈ 17 TFLOPS，对比 GPU 单独 5.6。但实际要扣掉总线争抢、切分和同步开销，P3 以实测为准。
4. **ANE 的形状桶取 128 / 256 / 512，最优是 256。** M<128 时 ANE 效率急剧下降，所以 Prefill 分块不要小于 128。M=512 比 256 略低，可能是片上切块的原因，P3 会细化。
5. **ANE 子图要大。** 每次调用固定 50 µs。按层调用时，28 层的模型每次前向光调用开销就有 1.4 ms，所以一次调用必须包含多层（或一个大 GEMM 分块）。同步本身（12.6 µs）比 ANE 调用便宜，跨单元依赖的主要成本在 Core ML 调用上。
6. **CPU 在 Decode 期间要克制。** CPU 满负荷读内存时，GPU 带宽从 180 降到 113 GB/s（−37%），这印证了 PhaseGate 的结论：Decode 关键窗口里，CPU 侧的大内存任务必须由 Scheduler 推迟。
7. **CPU 的算力来自 AMX，不是 NEON。** AMX 是 NEON 的 7 倍，CPU 参与 Prefill GEMM 时走 Accelerate。NEON 只用于小算子和路由。
8. **GPU 标量 FMA 只到理论值的 42%。** 这是微基准写法本身的局限（依赖链和寄存器压力），不影响结论：真实 GEMM 内核走的是 simdgroup 矩阵路径，那条已经接近理论峰值。

## 4. 局限与后续

- ANE 部分经由 Python coremltools 调用，计时里有 Python 侧开销（已包含在 50 µs 的下限里）。§10.1 会把它改成 Objective-C++ 直接调用。
- 只测了 FP16 的 ANE 和稠密 1×1 conv。INT8 权重、分组专家图（NPUMoE）的数据留到 P3/P5 做代价表时测。
- 还没测温度和功耗模式的影响（单次 4 分钟，接电源）。
