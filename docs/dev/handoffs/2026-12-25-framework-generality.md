---
title: "交接：框架层面的通用性与整理，另开一个会话做（2026-12-25）"
slug: "2026-12-25-framework-generality"
source: "local"
status: "accepted"
updated: "2026-12-25"
tags: [handoff, framework, refactoring, command-stream, ane, metal, performance, coordination]
summary: "用户决定把框架层面的通用性和整理交给另一个会话，P7 会话只做 Qwen3.5-4B 和 Nemotron。本文写清两边各管哪些文件、怎么合并和轮流用 GPU，以及第一件事：9949d49 让 Mellum 的长对话慢约 0.5 s，附二分数据和验证方法。"
---

# 交接：框架层面的通用性与整理，另开一个会话做（2026-12-25）

> 用户 2026-12-25 决定：模型接入在框架层面的通用性，和整个框架的整理，由一个新会话独立完成（下称「框架会话」）；做 P7 的会话（下称「模型会话」）只管两个稠密模型的接入。两边要配合好。

## 1. 起点

- 从分支 `feat/p7-qwen35-nemotron` 开出新分支，不要从 `main` 开：P7 的通用机制（只有一个子层的层、按行分给 ANE、`sydrix check`、权重视图）都还没有合并进 `main`。
- 先读：[ADR-005](../../kb/decisions/adr-005-structure-consolidation.md)、[开发规范](../development-conventions.md) §2.1（分层由 `scripts/check_layers.py` 检查）、[扩展指南](../extending.md)、[ADR-007](../../kb/decisions/adr-007-memory-ledger-and-awareness.md) ⑧、[ADR-015](../../kb/decisions/adr-015-run-time-weights.md) ⑧、[ADR-020](../../kb/decisions/adr-020-memory-structure.md)、[ADR-023](../../kb/decisions/adr-023-hybrid-mixers.md)。

## 2. 谁管哪些文件

| 框架会话 | 模型会话（P7） |
| :--- | :--- |
| `engine/src/runtime/`、`resource/`、`format/`、`core/`、`capi/`、`backends/ane/` | `engine/src/blocks/linear_attn/`、`engine/shaders/linear_attn/`、`ops_recurrent.cpp` |
| `engine/src/backends/metal/` 里的 `command_stream`、`kernels`、`metal_device`、`residency`、`weight_views`、`op_profiler` | `configs/models/` 和 `configs/pi/` 里这两个模型的条目，`tests/golden/` 里这两个模型的 |
| `engine/src/blocks/` 的公共部分（`block.hpp`、`registry`、`params.hpp`） | 两个模型的校准、评测、真 pi 测试 |
| `tools/ane/`、`tools/eval/`、`scripts/`、`docs/skills/` | `docs/dev/p7-okr.md`、P7 的交接 |

两边都可能要改的：`ops.cpp` / `ops.hpp`、`engine/shaders/attention/`、`engine/shaders/gemm/`、`engine/shaders/gemv/`、`chip_profile.hpp`、`crates/`。**改之前先发消息说改哪个文件、为什么**，对方回过话再动手。不在表里的按「谁先需要谁先说」。

## 3. 怎么配合

1. **接口会变就先说。** 框架会话改 `Block`、`MetalOps`、`CommandStream` 的接口，或者 `.sdx`、校准产物的格式之前，先告诉模型会话；改完说明提交号。产物格式变了，两个模型要重新校准，由模型会话做。
2. **合并方向：** 模型会话的提交小而独立，框架会话定期把 `feat/p7-qwen35-nemotron` 合进自己的分支；模型会话只在框架会话说「可以合」之后才合过来。谁都不合并 `main`、不推送，等用户决定。
3. **GPU 一次只能一个人用**，两个工作树共用一块。会加载模型的命令（评测、校准、引擎测试、加载模型的 Rust 测试）开始前，确认没有别的 `sydrix`、`llama-*`、`sydrix_eval_probe`、`sydrix_engine_tests` 在跑。对方在计时的时候也不要编译，会影响数字。
4. **共用的改动，四个模型都要测速度**：Mellum、Ling、Qwen3.5-4B、Nemotron，和改动前比（命令见 [skill](../../skills/onboard-model/SKILL.md) 第 5 步）。第 4 节就是没有这样做的后果。

## 4. 第一件事：Mellum 的 prefill 比 `main` 慢

P7 期间 Mellum 的整段对话变慢，有两个原因，都在框架里，不在算子里。

**已修（`ed5f04c`）。** 整份权重是一个 7.5 GiB 的 `MTLBuffer`，每次提交命令缓冲都要多花几毫秒内核时间。现在切成约 1 GiB 的视图。触发条件没有查清，见 ADR-007 ⑧。

**没修。** 下面每一行都是那个提交加上权重视图，同一段 `long` 对话，单位秒，除注明外各跑一次：

| 提交 | 整段 | prefill | GPU 执行 | GPU 等 ANE |
| :--- | ---: | ---: | ---: | ---: |
| `main`，不带视图（两次） | 13.69 / 13.68 | 7.76 / 7.72 | 7.20 / 7.19 | 0.51 / 0.49 |
| `a480f98` | 13.69 | 7.74 | 7.21 | 0.49 |
| `e32793e` | 13.68 | 7.73 | 7.22 | 0.46 |
| `859799b` | 13.70 | 7.75 | 7.20 | 0.50 |
| **`9949d49`** | **14.24** | **8.24** | **7.13** | **1.06** |
| `1fdf65c` | 14.15 | 8.19 | 7.15 | 0.99 |
| `013aea7` | 14.20 | 8.19 | 7.16 | 0.98 |
| `52eea28` | 14.13 | 8.18 | 7.16 | 0.98 |
| `e4795a1` | 14.20 | 8.19 | 7.13 | 1.01 |
| `ed5f04c` | 14.01 | 8.20 | 7.17 | 0.99 |

所以是 `9949d49`（中间只隔一个改测试的提交）。它把所有编码器改成并行派发，让一个矩阵的几部分同时算；当时只在两个新模型上测过。慢下来的机制还没有验证。它的第二次测量是 14.42 s，但当时 CPU 读内存有 91 GB（平时约 39 GB），受了别的程序干扰，不算数。

验证方法：在 `CommandStream::new_encoder()` 里把 `DispatchTypeConcurrent` 换成 `DispatchTypeSerial`，只对有 ANE 参与的 pass 生效，再测同一段对话。如果等待回到 0.5 s，就只在 GPU 与 ANE 交接的 pass 里这样做，生成阶段保留并行（它让 Qwen3.5-4B 的 decode 从 54.55 提到 56.47 tok/s）。

还要注意：表里「GPU 执行」和「GPU 等 ANE」由每个编码器的时间戳算出，编码方式变了，两者的分界也会跟着变；判断快慢看 prefill 和整段的时间。

**完成的标准：** Mellum 的 `agent` / `long` 回到 `main` 的 8.9 / 13.7 s，Ling 不比 `main` 慢（还没有比过；本分支 5.29 / 4.80 / 7.79 s），Qwen3.5-4B 和 Nemotron 不比现在慢（13.67 / 12.53 / 20.47 s，12.96 / 11.76 / 18.74 s）。

## 5. 其他查到但没动的地方

都是读代码时看到的，值不值得改由框架会话判断：

- **内核不管用不用得到都加载。** `Kernels::load()` 对每种数据类型都建流水线，模型没有用到的也建；Mellum 加载 128 条，其中 `q5_k` 的一条都用不到。新增数据类型会让每个模型都多加载。
- **两条 ANE 路径并存。** `ane_offload` 是权重编在图里的老办法，已安装的模型里只剩 Qwen3-0.6B 用；`ane_products` 是运行时给权重的新办法，其余五个都用它。`gpu_forward.cpp` 要同时照顾两条。Qwen3 只留作正确性回归，可以问用户还要不要老路径。
- **`AneProducts` 的输入固定是 5 个槽**，矩阵乘的图只用前 3 个，其余为空，用到的地方都要判空。
- **一遍 prefill 的提交次数很多。** 每次交给 ANE 都要提交一到两个命令缓冲，Mellum 一段 `agent` 对话 1332 次。
- **评测历史缺 Mellum 和 Ling**，所以 P7 期间变慢没有当场发现。

## 6. 仓库之外

- 模型、校准产物、GGUF 分别在 `~/.sydrix/models/`、`~/.sydrix/calib/`、`~/.sydrix/hf-cache/`，两个会话共用，不要删。
- 用户的 pi 配置（`~/.pi/agent/`）谁都不动。
