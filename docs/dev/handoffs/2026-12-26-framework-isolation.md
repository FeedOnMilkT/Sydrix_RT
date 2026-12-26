---
title: "交接：每个模型一份描述符，接入 A 不再拖慢 B（2026-12-26）"
slug: "2026-12-26-framework-isolation"
source: "local"
status: "accepted"
updated: "2026-12-26"
tags: [handoff, framework, isolation, calibration, scheduling, descriptor, performance]
summary: "框架会话的结果：每个模型一份调度描述符，GPU 和 ANE 的分工都由校准写进去，引擎按它干活；四个模型的整段对话都不比接入 P7 之前慢。写清代码位置、怎么接入和校准、验证快照、踩过的坑和没做完的事。"
---

# 交接：每个模型一份描述符，接入 A 不再拖慢 B（2026-12-26）

> 接着 [框架交接](2026-12-25-framework-generality.md)。设计见 [ADR-024](../../kb/decisions/adr-024-schedule-descriptor.md)，目标和得分见[框架 OKR](../framework-okr.md)，格式见[描述符规格](../../specs/schedule.md)。

## 1. 结果

**原因**：GPU 怎样干活写在一张所有模型共用的表里，给 A 调好，B 就跟着变。现在每个模型有自己的描述符 `~/.sydrix/calib/<芯片>/<模型>/<量化>.schedule.json`，由校准写，引擎只读。

整段对话的时间，配对测速，99% 区间，负数是变快：

| 模型 | 对比 | 变化 | 区间 |
| :--- | :--- | ---: | :--- |
| Ling-3.0-tiny（8 对） | `ee19dfc`（合并前的 `main`） | −0.07% | −0.22% .. +0.09% |
| Mellum2.1 instruct（4 对） | `ee19dfc` | −0.43% | −1.00% .. +0.14% |
| Mellum2.1 thinking（4 对） | `ee19dfc` | −0.51% | −0.74% .. −0.29%；其中 `chat` 一段慢 0.34%（0.19 .. 0.48），`long` 快 1.13% |
| Nemotron-3-Nano-4B（4 对） | `bd6f9a7` | −0.22% | −0.43% .. −0.01% |
| Qwen3.5-4B（4 对） | `bd6f9a7` | +0.03% | −0.07% .. +0.14% |

两个 4B 模型只能和 `bd6f9a7` 比，`ee19dfc` 跑不了它们。

另外，每次加载模型后的第一次预填快了 23–66 ms（权重已在内存里时），因为第一块多大由实测用时算出，不再从 64 个 token 试起。

## 2. 代码在哪

| 内容 | 位置 |
| :--- | :--- |
| 描述符的读写、参数和候选的声明 | `engine/src/format/schedule.*`、`pass_time.*` |
| 每个算子家族自己的内核、参数和候选 | `engine/src/backends/metal/ops_<家族>.*`、`engine/shaders/common/sdx_params_<家族>.h` |
| 编码方式，写在一处 | `engine/src/backends/metal/command_stream.*` |
| 第一块多大 | `engine/src/runtime/gpu_pacer.*` |
| 描述符坏了退回默认值 | `engine/src/runtime/model.cpp` |
| 命令流记录 | `engine/tests/commands/*.txt`，用 `SYDRIX_UPDATE_COMMANDS=1` 更新 |
| GPU 校准 | `tools/bench/kernels/tune_gpu.py` |
| 描述符文件的读写，把旧的 `products.json` 搬进来 | `tools/bench/schedule_file.py` |
| 守门测速 | `tools/eval/guard.py` |
| 所有工具启动引擎的唯一入口，按模型卡留内存 | `tools/bench/common.py` 的 `engine_command()` |

## 3. 接入一个模型时

1. 层结构引擎都有的，不改源码。先 `scripts/dev tune-gpu <.sdx>`（10–20 分钟），再 `scripts/dev ane-calibrate <模型>`。次序不能反：ANE 的分工取决于 GPU 有多快。
2. **校准以后和基线配对测一次整段对话**：`scripts/dev eval --ab <提交> --models <模型> --ab-pairs 4 --ab-rounds 1`。校准自己的读数不能当验收，见第 5 节。
3. 需要新的层结构：新写一个家族的文件，在里面声明参数和候选，校准工具不用改。
4. 改了共用的代码：看命令流记录有没有变，再跑 `scripts/dev guard`。

## 4. 验证快照

M2 Pro 16 GB，macOS 27，2026-12-26：

| 检查 | 结果 |
| :--- | :--- |
| 引擎测试，含真实权重的对拍 | 297 项，0 失败，2 项跳过（Qwen3-0.6B q8_0 没有 ANE 图） |
| Rust 工作区 | 220 项，0 失败 |
| Python 测试 | 校准 20 项、ANE 工具 74 项、评测 87 项，全部通过 |
| clippy、格式、ruff、分层检查 | 通过 |
| `sydrix check` | 五个模型的「GPU schedule」和「calibration」都通过；Mellum thinking 没有对拍用例，一直如此 |
| 守门测速的基线 | 已建（`ab2bd89`）。同样的代码再跑一遍，粗测把 Ling 误报成慢 1.7%，交替复测排除了它；不要只用 `--no-ab` 下结论 |

## 5. 踩过的坑

- **校准的规则改了几次，每次都是整段对话测出来的问题**：固定的「快 1% 以上」漏掉了 Qwen3.5-4B 稳定快 0.97% 的设置；按字节数跳过小矩阵，又让 Ling 的回答慢了 1.1%。经过见 ADR-024 的「代价」。
- **噪声取决于测多久，不取决于模型**：Ling 一次测 0.17 秒，配对误差 1.8%；测 0.9 秒是 0.3%。
- **占多少字节不等于占多少时间**：Ling 有一种矩阵占 0.1% 的字节、1.7% 的时间。
- **不要一看到有差别就停**：边测边看会把噪声当成差别，要测到区间够窄。
- **直接启动引擎的工具要读模型卡**，否则 Mellum 会因为「内存不够」被拒绝，而 `sydrix` 能跑它。现在都走 `engine_command()`，有测试守着。
- **校准用时是权重在内存里量的**：拿它去定刚加载后几层提交一次，一个命令缓冲会占住 GPU 1.6–3.4 秒。合并进 `main`（`a2c07e7`）以后才由 P7 会话发现，已修；测冷启动要换模型测，还要测短提示词。

## 6. 没做完的

- **ANE 的分工还在旧文件里。** 引擎先读描述符里的 `neural_engine`，没有就读旧的 `products.json`。`ane-calibrate --adopt` 可以搬，只在副本上试过。P7 会话的参照版本（`bd6f9a7`）还靠旧文件运行，搬之前先问它。
- **GPU 的值变了，ANE 的分工没有重新校准。** 现在的分工是按默认的 GPU 参数量的。Ling 在新参数下重新量过一次，结果相近，没有安装。
- **框架 OKR 里没做的**：用一个全新的示例 Block 演练接入（2.x）、重放 P7 的两次变慢（1.4）、数每个模型加载几条内核（1.3）。
- **守门测速**只确认了不误报（一次），还没有拿一个真的变慢去试它认不认得出；`lint` 现在只提醒，不会失败。
- **换到 Mellum 常常白等约 6 秒**（不是这次改的，`bd6f9a7` 也一样）：加载时最多等 8 秒，等系统凑够要留的 2 GiB，凑不够就照样加载。12 月 26 日换到 Mellum 24 次，22 次等满。
- **按专家排序的门槛**（`moe.sort_min_rows`）还没有校准的办法，它取决于真实文本用到哪些专家。
- **旧的 ANE 路径**（`ane_offload`）只剩 Qwen3-0.6B 用，要不要留，等用户决定。
- ~~三个共用的 `k_*_channel_rows` 内核会不会写越界，没有测试~~：已收进来（`db054f6`，`engine/tests/test_channel_rows.cpp`）。

## 7. 仓库之外

- 五个模型的描述符都在 `~/.sydrix/calib/apple-m2-pro-16gc/`，全部由 `tune-gpu` 写成，没有手写的值。ANE 的图和 `products.json` 没有动过。
- 合并以后，要重新编译日常使用的 `sydrix` 才会用上描述符。旧版本不读这个文件，也不受影响。
