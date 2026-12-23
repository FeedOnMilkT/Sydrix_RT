---
title: "P5 OKR：MoE 也贴着硬件上限"
slug: "p5-okr"
source: "local"
status: "draft"
updated: "2026-12-23"
tags: [p5, okr, moe, ane, calibration, performance]
summary: "P5（Mellum2.1-12B-A2.5B）的努力方向：整段对话的时间按实测 roofline 定，ANE 分担按 NPUMoE 的思路做且不丢 token，校准以对话时间为目标、以内存和精度为约束，评测能解释每一秒的去处。P5 能否结束仍按开发计划的退出标准判。"
---

# P5 OKR：MoE 也贴着硬件上限

> 与 [P4 OKR](p4-okr.md) 相同：目标故意定在按现有结构达不到的地方，**P5 能否结束看[开发计划](development-plan.md)的退出标准，不看本文。** 分数只填实测值；没测就写没测。

## 天花板从哪来

M2 Pro 实测（[roofline](../kb/decisions/bench-roofline-m2pro.md)）：GPU 矩阵 5.62 TFLOPS，ANE 8.73 TFLOPS，GPU 读带宽 192.9 GB/s。Mellum q4_k_m 共 8.07 GB 权重，每个 token 用到 8/64 的专家，读 1466 MB，做 3.97 GFLOP（不含输出层）。

| | 天花板 | 起点（纯 GPU） |
| :--- | ---: | ---: |
| decode | 132 tok/s | 85 tok/s（单 token 一步 11.80 ms） |
| prefill，GPU / GPU+ANE | 1415 / 3747 tok/s | 755–807 tok/s（256–2048 token，真实文本） |
| `agent` 对话一遍（3597 token 输入，440 输出） | 4.3 s | 11.0 s ¹ |
| `chat` 对话一遍（237 输入，660 输出） | 5.1 s | 8.5 s ¹ |

¹ `eval --quick`，合成提示词。MoE 的路由取决于文本，正式记录改用真实文本（`--words`）。

## 目标

| KR | 起点 | 目标 |
| :--- | :--- | :--- |
| **O1 整段对话贴近硬件，精度标准不变** | | |
| 1.1 Mellum `agent` / `chat` 一遍的时间 | 11.0 / 8.5 s | 7.0 / 6.5 s |
| 1.2 Mellum decode | 85 tok/s | ≥ 105 tok/s（天花板的 80%） |
| 1.3 Mellum prefill，`agent` 的提示词 | 约 750 tok/s | ≥ 1400 tok/s（超过 GPU 单独的天花板） |
| ~~1.4 0.6B / 1.7B / 4B 的 `agent`~~ | — | 取消 ² |
| **O2 ANE 分担专家，不丢 token** | | |
| 2.1 分担的 token 与精度 | 未实现 | 0 个 token 被丢弃；真实服务下答案意思对、任务通过数不减少（[ADR-015](../kb/decisions/adr-015-run-time-weights.md) ⑤） |
| 2.2 Mellum prefill 相对纯 GPU | 1.0× | ≥ 1.3× |
| 2.3 prefill 中 ANE 在算的时间 | 0 | ≥ 50% |
| **O3 校准自己找到最好的方案** | | |
| 3.1 目标与约束 | pp512；精度靠减小份额 | 整段对话的时间；内存和精度是约束，逐图选择 |
| 3.2 换一个模型 | 稠密 | 稠密和 MoE 同一条命令，代码里没有模型名 |
| 3.3 校准一次的时间 | — | Mellum ≤ 20 分钟 |
| **O4 评测能解释每一秒** | | |
| 4.1 对话时间中没有解释的部分 | 见 ADR-013 | ≤ 3% |
| 4.2 发现 1% 的变化（`--ab`） | 0.6B 上约 ±1% | Mellum 上能 |
| **O5 12B 模型在 16 GB 上安稳地跑** | | |
| 5.1 按大小决定能不能载入 | 按模型写死的估算会误拦 | 没有按模型的数字；只拒绝物理上放不下的 |
| 5.2 压测 | 围绕 4B | Mellum 通过，压力下 1 秒内释放 |
| **O6 架构：加了 MoE，没加纠缠** | | |
| 6.1 分层、lint、全部测试 | — | 通过，0 个新增豁免 |
| 6.2 模型名 | — | 引擎和校准工具里没有按模型名的分支 |

O6 优先于 O1–O5。MTP 搁置（用户 2026-12-23），不在目标里。

² 用户 2026-12-23 决定：Qwen3 之后不再使用，后面只用 Mellum 和备选的 MoE（[选型指南](../kb/docs/candidate-models-selection-guide.md)）。Qwen3 小模型只留作正确性的快速回归测试，不再校准、评测或定性能目标。

## 打分

未打分。
