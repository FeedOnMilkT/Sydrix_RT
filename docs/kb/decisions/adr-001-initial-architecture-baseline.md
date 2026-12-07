---
title: "ADR-001: 初始架构基线（D1–D8）"
slug: "adr-001-initial-architecture-baseline"
source: "local"
status: "accepted"
updated: "2026-12-07"
tags: [adr, architecture, heterogeneous, baseRT, rust, cpp20, ane]
summary: "2026-12-07 确认的项目基线决策：C++20 后端 + C ABI + Rust 前端、自有 .sdx 格式、CPU/GPU/ANE 极致异构、roofline+profiling+DP 放置、ANE 仅经 Core ML。"
---

# ADR-001：初始架构基线

## 背景

项目以 BaseRT 为蓝本（其引擎闭源，只能学设计），在 16 GB M2 Pro 上做本地推理，供 pi agent 使用，并要求做 CPU/GPU/ANE 极致异构计算和两个资源档位。详见 [`development-plan.md`](../../dev/development-plan.md)。

## 决策

| # | 决策 | 计划章节 |
| :--- | :--- | :--- |
| D1 | C++20 后端 + C ABI（唯一边界）+ Rust 前端 | §3 |
| D2 | 自有 `.sdx` 格式（参考 `.base` v1）；GGUF/safetensors 只作为转换输入 | §2.1、specs/sdx-format.md |
| D3 | 转换器用 Rust；Python 只用于离线工具（Golden、基准、ANE 子图），运行期不依赖 Python | §1.2 |
| D4 | CPU/GPU/ANE 都是一等后端；GPU 先打基线（P1–P2），异构 v1 紧随其后（P3） | §5、§7 |
| D5 | 约束解码由前端生成 token mask，后端在 GPU 采样时应用 | §3.1 |
| D6 | 内核参考 llama.cpp / MLX Steel / llm.c / Apple MPP 指南 | §2 |
| D7 | 放置方法：本机 roofline + 离线 profiling 代价表 + DP Planner（可选 trace 引导搜索），加载期固定 | §5.2 |
| D8 | ANE 只经 Core ML 公开接口；Objective-C++ 只出现在 `engine/src/backends/ane/` | §5.1 |

## 备选方案

- 直接用 GGUF（知识库原方案）：要等 llama.cpp 支持新架构，并且做不了转换期的融合和重排。没有选。
- ANE 只作为研究轨道：和「极致异构」的目标冲突，已改为一等后端。
- 用 ANE 私有 API：脆弱且不合规。没有选。

## 后果

- 需要维护 Rust 转换器和 Python 的 ANE 子图编译两条离线管线。
- 每个模型接入后要跑一次离线校准（代价表 + ANE 子图）。
- 异构收益依赖本机实测；如果为负，Planner 自动退回 GPU。

## 关联

- 论文笔记：[`basert-papers.md`](../thesis/notes/basert-papers.md)、[`heterogeneous-papers.md`](../thesis/notes/heterogeneous-papers.md)
