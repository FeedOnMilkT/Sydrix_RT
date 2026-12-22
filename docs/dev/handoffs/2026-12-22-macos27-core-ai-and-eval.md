---
title: "交接：升级 macOS 27、加入 Core AI、P4 先做评测（2026-12-22）"
slug: "2026-12-22-macos27-core-ai-and-eval"
source: "local"
status: "accepted"
updated: "2026-12-22"
tags: [handoff, macos-27, core-ai, evaluation, p4, next-steps]
summary: "P3 已全部合并进 main 并推送；本机当晚升级 macOS 27，列出升级前后的检查单；Core AI 的后端要实现，写明接口、做法和要回答的问题；P4 先做评测框架（ADR-011），顺序已由用户确认。"
---

# 交接：macOS 27、Core AI 与 P4 的起点（2026-12-22）

> 接手时先读本文件。前序：[`2026-12-22-p3-complete.md`](2026-12-22-p3-complete.md)（P3 结果、代码位置、注意事项，仍然有效；其中「未合并、未推送」已过时）。本文件只记录写作时的状态，之后不改。

## 1. 一句话状态

P3 的全部内容和本文件都在 `main` 上，已推送。用户决定当晚把本机升级到 macOS 27，并要求加入 Core AI 支持。P4 还没有写代码。

## 2. 升级 macOS 27

写作时本机是 macOS 26.5.1（25F80）、Xcode 26.3，磁盘紧张：写作前只剩约 13 GB，随后经用户同意删除了 `~/.sydrix/hf-cache`（8.3 GB）。

升级后按顺序做，前一步不过就不做后一步：

1. **装 Xcode 27**，并确认 Metal 工具链可用（`xcrun metal --version`）。macOS 27 的 SDK 随 Xcode 27 提供；测试版期间有 Xcode 26 在 macOS 27 上打不开的报告。
2. 重新编译：`scripts/dev build`、`scripts/dev test`。旧的 `build/` 若报 SDK 路径错误就先 `scripts/dev clean`。
3. **重建 ANE 图**：`scripts/dev ane-calibrate <模型>`，三个模型依次做。系统更新会换掉 ANE 编译器，旧图的速度和精度都不能沿用。
4. 重跑精度：`sydrix_engine_tests "split with the Neural"`。**4B 只比及格线多 1 个 token，最可能在这里掉下去**；掉了如实报告，不要改标准。
5. 重跑 `scripts/dev roofline`、`scripts/dev bench` 和 `scripts/dev stress`。

**原始模型已删**：转换好的 5 个 `.sdx` 都在，运行、校准和现有测试不受影响。`scripts/dev bench` 的 llama.cpp 对照、重新转换和 `scripts/dev golden` 需要它们，先用 `scripts/dev hf-fetch` 下载；只测自己就加 `--skip-llama`。

对照数据（macOS 26.5.1，q4_k_m，tok/s，纯 GPU → GPU + ANE）：

| | 0.6B | 1.7B | 4B |
| :--- | ---: | ---: | ---: |
| pp512 | 3325 → 3899 | 1214 → 1808 | 474.3 → 751.9 |
| pp2048 | 2513 → 2701 | 1087 → 1529 | 424.5 → 629.2 |
| tg128 | 273.4 → 274.8 | 125.1 → 124.1 | 58.5 → 58.5 |

精度和 L3 的对照见[实测报告](../../kb/decisions/bench-p3-split-calibration-m2pro.md)。

## 3. 加入 Core AI

用户要求实现。**保留 Core ML**，两者在同一接口后面，由评测决定默认用哪个。

已经留好的位置：

- 接口：`engine/src/backends/ane/graph_set.hpp` 的 `GraphSet`（输入面、输出面、`run(i)`）。
- 登记：`engine/src/backends/ane/frameworks.cpp` 里的 `coreai` 一行，现在固定返回「不可用」。它排在 Core ML 前面，**一旦改成可用并且有图，就会被优先选中**，所以评测通过之前不要给它装图。
- 图的目录：`coreai-8bit/`，格式见 [`ane-artifacts.md`](../../specs/ane-artifacts.md)。

要做的事：

1. Swift 桥接：Core AI 的接口是 Swift，而现在的决定（D8）只允许在 `backends/ane/` 用 Objective-C++。先改 D8，再加一层 C 接口的 Swift 文件。
2. 建图：`tools/ane/build_ffn.py` 增加 Core AI 的输出格式。查找表、缩放和「前几层留在 GPU」的规则照旧，它们是数值上的要求，与框架无关。
3. 校准工具能按框架分别建图和测速。

先用一个小试验回答这几个问题，再决定做不做完整实现：

| 问题 | 为什么重要 |
| :--- | :--- |
| M2 Pro 的 ANE 能否运行我们的图 | 官方资料里没有找到 M2 的说明 |
| 能否确认图真的在 ANE 上跑 | 有开发者报告计算单元只是「偏好」，不保证；我们现在靠 Core ML 的计算计划来拒绝 |
| 8 位查找表是否支持、是否同样快 | 精度依赖它 |
| `ComputeStream` 绑定我们自己的 `MTLCommandQueue` 后，能否省掉每层的 CPU 中转 | 这是换用 Core AI 的主要理由 |
| 数值是否与 Core ML 一致 | 4B 没有余量 |

**预期要现实**：实测 GPU 等 ANE 的时间只有约 1–3%（见 ADR-011），所以单靠省掉中转，收益上限很小。更大的空间是 ANE 约 70% 的闲置时间，那要靠让两边错开干活，与用哪个框架无关。

资料（除第一条外都是第三方，未验证）：[Core AI 官方文档](https://developer.apple.com/documentation/coreai)、[mlx-rt 的 Core AI 计划](https://github.com/Keith-CY/mlx-rt/pull/14)、[lfm3-coreai](https://github.com/harshav167/lfm3-coreai)。

## 4. P4 的顺序

用户已确认（[ADR-011](../../kb/decisions/adr-011-evaluation-framework.md)）：环境恢复 → 评测框架 v1 → Core AI 试做 → KV 存 SSD 与资源档位 → Mellum（P5）。prefill 和 decode 要分开评测，不合成一个总分。

## 5. 遗留项

[上一份交接](2026-12-22-p3-complete.md) §7 仍然有效，其中「Core AI 要等 SDK」升级后就可以开始。新增两条：

- `gpu_busy_fraction` 把等 ANE 的时间算成忙，切分时不能用它判断利用率。
- `scripts/dev profile-ops` 只测纯 GPU；要看切分路径，得把 `kernel_profile.cpp` 里的加载选项改成 `{.ane_weight_bits = 8}`。
