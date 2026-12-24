---
title: "交接：Ling 接入完成，服务按请求换模型，代理任务评测（2026-12-25）"
slug: "2026-12-25-p6-ling-and-models-on-demand"
source: "local"
status: "accepted"
updated: "2026-12-25"
tags: [handoff, p6, ling, server, pi, memory, evaluation, next-steps]
summary: "Ling-3.0-tiny 在 GPU + ANE 上跑通，对话比起点快 7–28%，速度目标没有达到；内存每一部分只有一个负责者；`sydrix serve` 按请求换模型，不用时释放；pi 里「没满就溢出」查清并修好。22 道代理任务：Mellum Thinking 14/22 最好，Ling 约三分之一。附代码位置、踩过的坑和下一步。"
---

# 交接：Ling 接入完成，服务按请求换模型，代理任务评测（2026-12-25）

> 接手时先读本文件。前序：[`2026-12-24-p5-merged-mellum-needs-idle-machine.md`](2026-12-24-p5-merged-mellum-needs-idle-machine.md)。本文件只记录写作时的状态，之后不改。

## 1. 一句话状态

Ling-3.0-tiny 能用，日常状态下可以启动，已接入 pi；P6 的退出标准（对拍通过）已满足，[P6 OKR](../p6-okr.md) 的速度目标大多没有达到。分支 `feat/mellum-squeeze` 按用户要求快进合并进 `main` 并推送。

## 2. 做了什么

| 提交 | 内容 | 设计与数据 |
| :--- | :--- | :--- |
| `6f5ecac` | 加载前让系统压缩闲置程序的内存 | [ADR-007](../../kb/decisions/adr-007-memory-ledger-and-awareness.md) ② |
| `6929336` | Ling：转换、KDA、门控 MLA、分组选专家、校准；22 道代理任务 | [ADR-018](../../kb/decisions/adr-018-recurrent-state.md)、[ADR-019](../../kb/decisions/adr-019-hybrid-moe-kernels.md) |
| `9392d47` | 内存每一部分只有一个负责者，权重只留一份 | [ADR-020](../../kb/decisions/adr-020-memory-structure.md) |
| `e2e4823` | 每个模型的自动压缩阈值；代理任务也会压缩；Ling 与 Thinking 上下文 32K | [开发计划](../development-plan.md) §3.3 |
| `f2a76b3` | 写坏的工具调用不再让整段对话失败 | §3.3 |
| `865ad65` | 按请求换模型，不用时释放；溢出错误在流开始前返回；两个 pi 扩展 | [ADR-021](../../kb/decisions/adr-021-models-on-demand.md) |

## 3. 现在怎么用

- 开一次 `sydrix serve` 就够，不写模型。在 pi 里选哪个就加载哪个；5 分钟不用或关掉最后一个 pi 就释放内存。
- pi 需要 `configs/pi/` 的四个文件，包括 `extensions/` 里的两个。用户的机器已装好。
- 选模型：要质量用 Mellum Thinking（慢，每题约 100 s），要快、要省内存用 Ling。两者都可能说做完了其实没有；不要指望文字说明能拦住危险操作。

## 4. 验证快照

M2 Pro 16 GB，macOS 27，2026-12-25：

- 引擎跑了 247 项，0 失败，2 项跳过（qwen3-0.6b q8_0 没有校准过的图）。Rust 150 项通过，Python 69 项通过；clippy、ruff、分层检查通过。
- 真正的 pi 1.9：一段对话里换四种模型，全部一次成功；最后一个 pi 关掉 3.1 秒后释放；Ling 32K 到达压缩线时压缩，对话接着进行。Mellum 16K 的压缩只在代理任务里跑过，没有用真正的 pi 测。
- 代理任务的数字见 [P6 OKR](../p6-okr.md)「代理任务」，原始对话在 `.scratch/agent/`（不入库）。

## 5. 踩过的坑

- **服务端冒名回答。** 用户在 pi 里选了 Ling，答的却是 Mellum。所有「模型表现奇怪」的反馈，先看服务端打印的 `serving` / `loading` 一行，确认是谁在答。
- **pi 只认识流开始之前的溢出错误。** 流里的错误只剩文字，状态码和错误代码都丢了。
- **pi 的一次工具输出可以占 50 KB**，约 15000 token；压缩总是保留最后一次调用的结果，所以 16K 的窗口救不回来。
- **旧模型走后，系统要一两秒才收回内存。** 马上加载会误报内存不足，或把上下文缩短。
- **对话模板对写坏的调用反应不同。** Mellum 的接受文字，Ling 的会失败；而 pi 之后每次请求都带着它。加模型时要测这一种。
- **GPU 名额被占时，Rust 的端到端测试会一直等。** 先确认没有别的 `sydrix` 在跑，并给测试加时间限制。
- **代理任务跑一遍不够。** 同一个模型两遍之间差过 5 题。

## 6. 下一步

1. 接入 Qwen3.5-4B（[开发计划](../development-plan.md) P7），同时验证 KR 2.4：引擎不再需要结构性改动。
2. 值得先做的小事：给思考设上限（Ling 5/22 的失败来自想到 8192 token 被截断）；让工具调用的 JSON 按 schema 受约束地生成（Mellum 970 次里写坏 21 次，都是括号）。两件都没有开始，收益是推测。
3. 没做完或没测：循环状态的会话存盘（返回「不支持」）；内存压力下 1 秒内释放（KR 5.2）；带权重的图和 int4 图没有在真实模型上测；Mellum 的校准是旧版本做的。

## 7. 仓库之外

- 主目录 `/Users/…/Sydrix_RT` 停在分支 `feat/p6-ling`，有一百多处没有提交的改动，是同一工作的较早快照。没有动它；更新前先存到备份分支。
- 工作树 `mem-layout`、`mem-ledger`、`mem-scratch`、`memory-plan`、`agent-ac946d50599dd23e1` 是内存重构时用的，成果已并入 `9392d47`。里面各有没提交的改动，没有逐个核对；删之前先核对，并等用户确认。
