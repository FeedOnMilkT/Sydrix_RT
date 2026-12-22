---
title: "ADR-003: 正确性验证按\"什么是新的\"分档，HF 对拍每个架构只做一次"
slug: "adr-003-validation-tiers"
source: "local"
status: "accepted"
updated: "2026-12-10"
tags: [adr, validation, golden, smoke-test, testing]
summary: "2026-12-10 决定（全局标准）：每个新模型只做固定问题冒烟测试（秒级，出问题再深查）；新量化类型做合成模型 GPU 对 CPU 参考加一次小模型 HF 对拍；新架构 / 新层类型第一次接入时用该家族最小模型或截到 2–4 层的模型与 HF 对拍一次。同架构换尺寸、换量化不再与 HF 对拍。"
---

# ADR-003：正确性验证按"什么是新的"分档，HF 对拍每个架构只做一次

## 背景

- P1 把每个模型、每个尺寸、每种量化都与 HF transformers 逐层对拍（[`development-plan.md`](../../dev/development-plan.md) §7 P1 原退出标准；[ADR-002](adr-002-gguf-input-lossless-quant.md) Q7、Q8）。
- 2026-12-10 给 Qwen3-4B 生成参考数据时：fp32 权重 16 GB，与整机内存一样大，只能从 SSD 按页读；逐词生成 64 个 token 每个约 30 秒，单个量化版本要一个多小时。每接入一个模型都来一轮不可接受。
- 对拍查的是**我们的实现**（转换是否改坏数值、内核位运算、张量映射、Block 逻辑），不是量化模型本身的精度。我们使用的量化模型来自上游正式发布，精度默认可信；相对 bf16 的精度变化不验证（ADR-002 Q8 已定为只报告）。
- 实现上的 bug 只可能出现在"新代码"里。同一架构换尺寸、换已验证过的量化类型，走的是已经逐层验证过的同一套代码。
- 已有的验证（P1.6，2026-12-10）：Qwen3 架构在 0.6B 的 f16、Q8_0、Q4_K_M 三种转换上与 HF 逐层对拍通过（逐层余弦 ≥ 0.999997，tf-devplan 1023–1024/1024，greedy 一字不差）；C++ CPU 参考实现在这三种转换上与 HF 一致（余弦 1.00000000）。

## 决策（全局标准）

| 档位 | 触发条件 | 做什么 | 代价 |
| :--- | :--- | :--- | :--- |
| 1 冒烟 | **每个**新模型、新尺寸、新量化文件 | 一组固定问题（英文事实、中文事实、代码补全）贪心解码，检查答案。**输出正常即通过；输出异常才用 HF 对拍、CPU 参考等工具深查** | 秒级 |
| 2 新量化类型 | 第一次支持某种 dtype（如 `q4_k`） | ① 合成小模型上 GPU 对 C++ CPU 参考（`engine/tests/test_forward.cpp`）；② 一个**已验证架构的小模型**的该量化版本与 HF（同一 GGUF 解量化，ADR-002 Q7）对拍一次，确认解量化与 llama.cpp / `gguf` 一致 | 秒级 + 约 1 分钟 |
| 3 新架构 | 第一次接入某个架构或新的 Block kind（如 Mamba2、MoE、SWA、线性注意力） | 与 HF 逐层对拍一次（参考是该量化 GGUF 解量化后的 HF 模型，ADR-004）：用该家族**最小**的模型；家族没有小模型（如 Mellum 12B）时，把 `num_hidden_layers` 截到 2–4 层，转换器与 HF 两边用同样的截断模型 | 分钟级 |

- **不再做**：同一架构换尺寸（Qwen3 0.6B → 4B → 8B）或换已验证过的量化类型时与 HF 对拍；大模型上的逐词生成对拍。
- 冒烟用例与期望答案集中维护在一处：`crates/sydrix-server/src/smoke.rs`（文本提示：3 道续写题 + 2 道走聊天模板的问答题）。运行：`sydrix smoke <model>` 或 `sydrix smoke --all`；`cargo test` 里的 `crates/sydrix-server/tests/smoke_models.rs` 对 `$SYDRIX_HOME/models` 下所有已转换模型跑同一组题。
- 档位 2、3 的数据和阈值沿用 P1：逐层余弦 ≥ 0.999，top-1 一致率 ≥ 99%（`engine/tests/test_golden_qwen3.cpp`）。ANE 分担 prefill 时按 [ADR-010](adr-010-p3-ane-prefill-split.md) ⑤ 的标准。
- 改动已有 kernel / Block / 转换器时，重跑已有的档位 2、3 用例（只涉及小模型，分钟级）。

## 备选方案

1. **每个模型都与 HF 完整对拍（P1 原方案）**：大模型的 fp32 参考装不下内存，单个模型数小时，且对已验证代码几乎不增加信息。不选。
2. **只做冒烟测试**：新架构的 bug 不一定表现为乱码，例如 RoPE 变体用错时短问题照样通顺、长对话才变差，冒烟测试会漏掉。新架构第一次接入时仍要对拍一次。不选。
3. **每个模型用 C++ CPU 参考实现对拍 GPU**：比 HF 快，但仍需对每个模型逐层跑 CPU 前向，对已验证架构收益低。保留为出问题时的排查工具，不作为常规步骤。

## 后果

- P1 退出标准调整：量化路径在 Qwen3-0.6B 的 Q8_0 与 Q4_K_M 上与 HF 对拍（档位 2、3 已完成）；Qwen3-4B 的 Q8_0 与 Q4_K_M 只需通过冒烟测试（档位 1）。取代 ADR-002 Q8 中"以 Qwen3-4B 的 Q8_0 与 Q4_K_M 对拍"的表述。
- `tests/golden/` 只保留需要 HF 对拍的用例：`qwen3-0.6b-q8_0`、`qwen3-0.6b-q4_k_m`（f16 变体已由 [ADR-004](adr-004-quantized-models-only.md) 删除；用例定义在共享的 `qwen3-cases.toml`）。
- `tools/golden/gguf_reference.py` 的内存映射加载保留，供档位 3 的截断模型和排查使用。
- 后续阶段（P5 Mellum、P6 Nemotron / Ling、P7 Gemma）的"对拍通过"按本 ADR 理解：新 Block 用小模型或截断模型对拍，其余模型冒烟。

## 关联

- [ADR-002](adr-002-gguf-input-lossless-quant.md)（Q7 参考构建方式、Q8 验收）
- [`development-plan.md`](../../dev/development-plan.md) §7、§8；[`development-conventions.md`](../../dev/development-conventions.md) §7
