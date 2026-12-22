---
title: "交接：P3 之前的仓库整理、可移植性、KV 存 SSD 的设计（2026-12-22）"
slug: "2026-12-22-repo-cleanup-and-portability"
source: "local"
status: "accepted"
updated: "2026-12-22"
tags: [handoff, refactor, portability, adr-009, next-steps]
summary: "删掉冗余内核、无人读的配置和死代码，引擎分层由脚本强制；换 Mac 只需加一行芯片参数（tune-gpu 实测）；KV 存 SSD 的设计定为 ADR-009，P4 实现；性能与 P2 基线持平，压测 5/5；下一步 P3。"
---

# 交接：仓库整理与可移植性（2026-12-22）

> 接手时先读本文件。前序：[`2026-12-22-p2-complete.md`](2026-12-22-p2-complete.md)。本文件只记录写作时的状态，之后不改。

## 1. 一句话状态

P3 之前的整理已完成。所有工作在本地分支 `feat/p2-gpu-performance`，**未推送、未合并到 main**。

## 2. 做了什么

- **删除**：MLX 对照、无人读取的 `configs/profiles/*.toml`、P1 的小批量矩阵内核（4 个文件，比现有内核慢）、未使用的函数与 pytest 依赖。
- **分层**：引擎模块只能依赖更低的层，`scripts/check_layers.py` 在 `scripts/dev lint` 里检查（规范 §2.1）。
- **去重与拆分**：测试共用 `engine_fixture`，测试文件按主题分；Rust 封装层从单文件拆成 6 个模块；压测和基准共用 `tools/bench/common.py`。
- **可移植**：芯片参数、资源档位、模型家族、对话格式都变成「加一行表」。用法见[扩展与移植指南](../extending.md)。
- **设计**：[ADR-009](../../kb/decisions/adr-009-kv-session-store.md)，闲置会话的 KV 存到 SSD。只有设计，没有代码；P4 实现。

## 3. 验证快照

- 引擎 90/90；Rust 全部通过；golden 数字与整理前一致。
- 与 P2 基线相比，5 个模型 × 量化组合的 tg128@d0 为 −1.0% ~ +3.1%，pp512 为 −0.3% ~ 0%。
- 4B q4_k_m 的小批量前向（2 / 4 / 8 个 token）：62.7 / 71.2 / 106.2 → 29.5 / 54.5 / 82.5 ms。
- `scripts/dev stress --scenarios 5,1,3,4,2`：5/5。L3（释放 KV）仍只有单元测试覆盖。
- `tune-gpu` 在 M2 Pro 上得出的参数与手工调出的一致。**没有在其他芯片上实机验证。**

## 4. 下一步

1. 用户决定是否推送并合并本分支。
2. P3：ANE + Planner。RooflineModel 尚未实现；目标是 prefill 比 GPU 基线快 ≥ 1.3×。
3. P4：资源调控器，加 ADR-009。
4. P5 之前：MTP 验证（一次 2–4 个 token）仍要把权重读多遍，需要多 token 共享读取的 GEMV（ADR-008 ②）。
