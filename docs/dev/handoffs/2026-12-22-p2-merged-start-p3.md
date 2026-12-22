---
title: "交接：P2 与仓库整理已合并进 main，从 P3 开始（2026-12-22）"
slug: "2026-12-22-p2-merged-start-p3"
source: "local"
status: "accepted"
updated: "2026-12-22"
tags: [handoff, merge, p3, ane, planner, next-steps]
summary: "feat/p2-gpu-performance 快进合并进 main 并推送；.scratch/gguf-f32 缓存已删（可重新生成）；下一步 P3：先做代价表与 RooflineModel，再接 ANE；列出 P3 起点、约束与遗留项。"
---

# 交接：P2 已合并，从 P3 开始（2026-12-22）

> 接手时先读本文件。前序：[`2026-12-22-repo-cleanup-and-portability.md`](2026-12-22-repo-cleanup-and-portability.md)（整理内容与验证数据）。本文件只记录写作时的状态，之后不改。

## 1. 一句话状态

P0–P2、仓库整理、可移植性都在 `main` 上。`feat/p2-gpu-performance` 以快进方式合并（无合并提交），两个分支都已推送到 `origin`。P3 尚未开始。

## 2. 自上一份交接以来

- 用户批准后，合并并推送了 `feat/p2-gpu-performance`。前两份 12-22 交接里的「未推送、未合并」已过时。
- 删除了 `.scratch/gguf-f32`（4.4 GB，0.6B 参考权重的 f32 缓存）。它只被 `tools/golden/export_reference.py` 使用，下次导出 golden 时自动重建；现有 golden 参考在 `.scratch/golden/`，没有动。
- 没有改动引擎代码。

## 3. P3 从哪里开始

目标与退出标准见[开发计划](../development-plan.md) P3：Qwen3 0.6B–4B 的 prefill 比 P2 的 GPU 基线快 ≥ 1.3×，decode 不退化，数值对拍通过。GPU 基线见[基准报告](../../kb/decisions/bench-p2-gpu-m2pro.md)。

建议顺序：

1. 新建 `feat/p3-<topic>` 分支。
2. 先实现 RooflineModel 与代价表，用 [roofline 实测](../../kb/decisions/bench-roofline-m2pro.md)推算 1.3× 是否可达，再把修正后的目标值写进 ADR。
3. 可达再做 ANE 子图（`tools/ane/`、`backends/ane/`），最后接 Planner。

`hetero/` 目录还不存在；模块依赖方向由 `scripts/check_layers.py` 检查，新增模块时要登记。

## 4. 约束

- 16 GB 机器：同一时间只跑一个加载模型或占 GPU 的任务，不跑 8B 以上的稠密模型。先看 `scripts/dev gpu-status`。
- 解码路径上不加动态分派和堆分配；查表只在加载时做。

## 5. 遗留项

- 可移植性只在 M2 Pro 上实机验证过。
- 看门狗 L3（释放 KV）只有单元测试覆盖。
- P4：资源调控器，加 KV 存 SSD（[ADR-009](../../kb/decisions/adr-009-kv-session-store.md)，只有设计）。
- P5 之前：多 token 共享读取的 GEMV，供 MTP 验证使用（[ADR-008](../../kb/decisions/adr-008-p2-gpu-kernels.md) ②）。
