---
title: "ArchDescriptor 模型结构描述符"
slug: "arch-descriptor"
source: "local"
status: "draft"
updated: "2026-12-07"
tags: [spec, arch-descriptor, model-decoupling]
summary: "写入 .sdx 头部的规范化模型结构描述：全局参数 + 逐层 mixer/ffn kind，引擎据此组装 Block 与执行计划，从不按模型名分支。"
---

# ArchDescriptor（草案，P1 定稿）

> 设计背景：development-plan.md §4。由 `sydrix-convert/src/arch/<family>.rs` 从 HF `config.json` 生成，写入 `.sdx` 头部的 `arch` 字段。

## 1. 顶层字段

| 字段 | 说明 |
| :--- | :--- |
| `arch_version` | 描述符版本，当前为 1 |
| `vocab_size`, `hidden`, `tie_embeddings` | 全局形状 |
| `norm` | `{kind: rmsnorm \| layernorm, eps}` |
| `rope` | `{kind: neox \| gptj \| none, theta, scaling}` |
| `layers` | 逐层数组；也可以用 `{"pattern": [...], "repeat": n}` 压缩表示 |
| `heads` | `lm_head: tied \| separate`；`mtp: null \| {...}` |

## 2. 层种类（`kind`）登记表

| 位置 | kind | 首次需要 | 说明 |
| :--- | :--- | :--- | :--- |
| mixer | `gqa` | P1 Qwen3 | 参数：`n_heads`, `n_kv_heads`, `head_dim`, `qk_norm` |
| mixer | `swa` | P5 Mellum | 额外参数：`window` |
| mixer | `mamba2` | P6 Nemotron | 参数：`d_state`, `d_conv`, `n_groups`, `expand`；状态 fp32 |
| mixer | `kda` | P6 Ling | 线性注意力（门控 delta 规则族） |
| mixer | `gated_mla` | P6 Ling | 门控多头潜在注意力 |
| ffn | `dense_swiglu` | P1 | 参数：`intermediate` |
| ffn | `moe` | P5 | 参数：`n_experts`, `top_k`, `n_shared`, `expert_intermediate`, `router` |
| head | `mtp` | P5 Mellum | 多 token 预测头 |

新增 kind 的流程：先在本表登记（同一次提交），再实现 Block，加 Golden 对拍。
