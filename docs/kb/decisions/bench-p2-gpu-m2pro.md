---
title: "基准报告：P2 GPU 性能对照 llama.cpp（M2 Pro 16 核 GPU）"
slug: "bench-p2-gpu-m2pro"
source: "local"
status: "accepted"
updated: "2026-12-22"
tags: [bench, p2, metal, llama-cpp, decode, prefill, m2-pro, acceptance]
summary: "P2 退出项。q4_k_m 三个尺寸的门槛全部通过：decode（tg128@d0）为 llama.cpp 的 1.106–1.231 倍，prefill（pp512）为 0.916–0.929 倍，4B 有效带宽 147.4 GB/s。短板：pp2048 降到 0.87–0.90 倍，4B q8_0 decode 只快 0–3%。不做 MLX 对照。附 6 个接缝的核对结果。"
---

# 基准报告：P2 GPU 性能

> 门槛与口径见 [ADR-006](adr-006-p2-scope-and-decisions.md) 第 3 条，做法与逐步收益见 [ADR-008](adr-008-p2-gpu-kernels.md)。这组数据是 P3 异构执行的 **GPU 单单元基线**。

## 1. 环境与方法

| 项 | 值 |
| :--- | :--- |
| 机器 | Apple M2 Pro，16 核 GPU，16 GB；VS Code 与 Chrome 已关闭 |
| 代码 | commit `ecd3e7a`，release 构建 |
| 对照 | llama.cpp b13151（`f7c9e79`），Metal，flash attention 开；与 Sydrix 读同一个 GGUF 来源的权重 |
| 方法 | `scripts/dev bench <model> --quant <q> -p 128,512,1024,2048 -n 128 -d 0,1024,4096 -r 3`；每个模型先测 Sydrix 再测 llama.cpp，全程串行 |
| 原始数据 | `.scratch/bench/20261222-p2-final-*`；回归基线在 [`tools/bench/baselines/`](../../../tools/bench/baselines/) |

KV 为 f16。有效带宽 = 每个 token 实际读取的权重与 KV 字节 ÷ 时间。

## 2. 门槛

| 门槛 | 0.6B | 1.7B | 4B | 结果 |
| :--- | ---: | ---: | ---: | :--- |
| decode：tg128@d0 ≥ 1.1× | 1.231 | 1.112 | 1.106 | 通过 |
| prefill：pp512 ≥ 0.9× | 0.929 | 0.924 | 0.916 | 通过 |
| 4B 有效带宽 ≥ 144 GB/s | — | — | 147.4 | 通过 |

4B decode 的余量只有 0.6%。同一天另一轮（5 次重复）测得 1.103 和 0.917，结论一致。

## 3. 完整结果（tok/s，括号内为对 llama.cpp 的倍数）

| 测试 | 0.6B q4_k_m | 1.7B q4_k_m | 4B q4_k_m | 0.6B q8_0 | 4B q8_0 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| pp128 | 3301 (0.980) | 1183 (0.928) | 471.5 (0.921) | 3647 (0.987) | 533.2 (0.924) |
| pp512 | 3336 (0.929) | 1215 (0.924) | 474.5 (0.916) | 3660 (0.926) | 534.2 (0.915) |
| pp1024 | 3006 (0.904) | 1169 (0.914) | 456.4 (0.907) | 3272 (0.898) | 511.4 (0.905) |
| pp2048 | 2517 (0.869) | 1088 (0.898) | 424.7 (0.892) | 2675 (0.852) | 471.3 (0.887) |
| tg128@d0 | 261.7 (1.231) | 125.0 (1.112) | 59.0 (1.106) | 216.9 (1.388) | 40.3 (1.032) |
| tg128@d1024 | 216.6 (1.145) | 115.0 (1.089) | 54.2 (1.063) | 186.7 (1.318) | 37.9 (1.000) |
| tg128@d4096 | 151.3 (1.112) | 93.8 (1.078) | 44.1 (1.047) | 136.8 (1.243) | 32.8 (1.001) |

相对 P1（同一台机器，tg128@d0 / pp512）：4B 从 14.5 / 66.5 提到 59.0 / 474.5，约 4.1 倍 / 7.1 倍。

## 4. 短板

- **长 prompt 的 prefill 下降更快。** pp2048 只有 0.85–0.90 倍（不设门槛）。随上下文变长的只有 prefill 注意力，所以差距在它身上，不在 GEMM。
- **4B q8_0 decode 与 llama.cpp 持平。** 有效带宽已到 172.6 GB/s（实测上限 192.5 的 90%），两边都受带宽限制，内核上已经没有多少空间。
- **上下文越长，decode 优势越小**（4B q4_k_m：1.106 → 1.047）。
- **不做：** MLX 对照（用户决定，2026-12-22，工具里的相关代码已删）。
- **未测：** 接电源与电池的差别；长时间连续运行的降频。

## 5. 接缝核对（ADR-006 第 7 条）

| # | 接缝 | 状态 | 依据 |
| :--- | :--- | :--- | :--- |
| ① | Block 同时声明状态和 scratch | 满足 | `blocks/block.hpp` 的 `BlockFootprint`，StatePool 据此分配 |
| ② | 反量化内循环是按 dtype 共享的函数 | **部分满足** | GEMM 与 embedding 用 `sdx_dequant.h` 的 `sdx_dequant_*`；`k_gemv.metal` 的反量化与点积交织（decode 速度靠它），P5 的 Indexed GEMV 要在它的基础上改，不能直接套共享函数 |
| ③ | 保留小 M 路径，阈值查 ChipProfile | 满足 | M < `ChipProfile::gemm_min_rows` 时逐行跑 GEMV（2026-12-22 起取代更慢的 `k_matmul_*`，见 ADR-008 ②） |
| ④ | `sdx_session_generate` 给投机解码留位置 | 满足 | 按接受的 token 逐个回调，未接受的步可丢弃（[c-abi.md](../../specs/c-abi.md) §4.3.1） |
| ⑤ | 有效带宽按实际读取字节算 | 稠密模型满足 | `sydrix bench` 的 `bytes_model`；MoE 要改成只计激活的专家 |
| ⑥ | decode 注意力预留滑动窗口起点 | 满足 | `SdxAttentionParams::kv_begin`，三个注意力内核都支持，目前恒为 0，没有非 0 的测试 |
