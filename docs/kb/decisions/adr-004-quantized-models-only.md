---
title: "ADR-004: 只接入量化模型，去掉浮点（safetensors / f16）模型的转换与测试"
slug: "adr-004-quantized-models-only"
source: "local"
status: "accepted"
updated: "2026-12-10"
tags: [adr, quantization, converter, gguf, golden, testing]
summary: "2026-12-10 决定：项目只运行量化模型，浮点模型不会去跑。转换器只接受 HF 上的量化 GGUF（safetensors 输入、bf16→f16 转换和 f16 统计全部删除）；f16 的 golden 对拍、f16.sdx 和对应测试删除；HF 对拍的参考一律是同一份 GGUF 解量化后的 HF 模型。引擎保留 f16 这一存储 dtype，只为量化 GGUF 里偶尔留成 F16 的矩阵。"
---

# ADR-004：只接入量化模型，去掉浮点（safetensors / f16）模型的转换与测试

## 背景

- [ADR-002](adr-002-gguf-input-lossless-quant.md) Q1 让量化模型以 GGUF 为主输入，同时保留 HF safetensors（bf16）输入，用于 f16 基线、golden 对拍和没有 GGUF 的模型。
- 用户确认（2026-12-10）：项目以后只用量化模型，浮点模型本来也不会去跑。f16 基线既不是部署目标，也不再是验证手段：
  - [ADR-003](adr-003-validation-tiers.md) 之后，HF 对拍的参考已经是"同一份 GGUF 解量化后的 HF 模型"（ADR-002 Q7），不需要 bf16 权重；
  - Qwen3 架构的逐层正确性已经在 0.6B 的 Q8_0、Q4_K_M 上与 HF 对拍通过（逐层余弦 ≥ 0.999997）。
- 保留 safetensors 路径的成本：转换器多一套输入（分片索引、bf16→f16 转换、f16 范围检查与 subnormal 统计）、CLI 多一个 `--quant f16`、测试和 golden 多一个变体、下载时多拉 bf16 权重（4B 是 8 GB）。

## 决策

| # | 决策 |
| :--- | :--- |
| E1 | **转换器只接受 HF 上的量化 GGUF。** `sydrix convert <gguf 仓库> --gguf <文件> --model-id <id> [--tokenizer-from <原仓库>]`，`--gguf` 必填。safetensors 输入、`Quant` 选项、bf16→f16 转换与 `F16Stats` 删除。矩阵是 `BF16` / `F32` 的 GGUF（即浮点模型）报错。 |
| E2 | **原 HF 仓库只提供 `config.json` 和分词器文件。** `scripts/dev hf-fetch` 不再下载 `*.safetensors`（`--no-weights` 去掉，默认就是不下载）。 |
| E3 | **HF 对拍只针对量化模型。** `tests/golden/` 里没有浮点变体：用例定义在共享的 `qwen3-cases.toml`（原 `qwen3-0.6b.toml`），每个 GGUF 的对拍文件用 `cases_from` 引用；`export_reference.py` 要求 `[model.gguf]`。ADR-003 档位 3（新架构）同样用该家族最小模型的量化 GGUF（或截断层数）做参考。 |
| E4 | **引擎保留 `f16` 存储 dtype 和 GEMV 内核。** 量化 GGUF 偶尔会把个别矩阵留成 `F16`（转换器按位照搬），所以这一 dtype 不删；合成模型测试默认改为 `q8_0`，`f16` 只保留一个专门的用例。`.sdx` 格式本身不变（`format_version` 不升）。 |
| E5 | **困惑度相对 bf16 的变化不再测量。** ADR-002 Q8 原定"只报告"，没有浮点模型后这项去掉；量化质量由上游负责。 |

## 备选方案

1. **保留 safetensors → f16 作为调试基线**：多一套代码和测试要维护，而它能发现的问题（映射、融合、内核）在量化路径上一样能发现，HF 对拍也不依赖它。不选。
2. **保留 safetensors 输入但只用于自己量化（`q8g128` / `q4g64`）**：ADR-002 已否定二次量化；没有 GGUF 的模型目前不在目标里，真遇到时另写 ADR。不选。

## 后果

- 删除：`crates/sydrix-convert/tests/convert_tiny.rs`、`source.rs` 的 safetensors 读取、`dtype.rs` 的 f16 转换、CLI 的 `--quant`、工作区依赖 `safetensors`；`engine/tests/test_golden_qwen3.cpp` 的 f16 变体；`.scratch/golden/qwen3-0.6b/`。
- 转换器的端到端测试（`crates/sydrix/tests/engine_e2e.rs`）改用合成的 Q8_0 GGUF；GGUF 转换测试补上原 safetensors 测试覆盖的"未映射张量报错"和"输出逐字节可复现"。
- `$SYDRIX_HOME/models/qwen3-0.6b/f16.sdx` 和 HF 缓存里的 Qwen3-0.6B bf16 权重不再被任何代码使用，可以删除。
- `sdx-format.md` 里自定义仿射格式 `q8g128` / `q4g64` 仍在规范中，只是没有转换器路径，等有需要的模型时再说。（后续：[ADR-006](adr-006-p2-scope-and-decisions.md) 已把它们从规范和代码中删除。）
- ADR-002 Q1 中"safetensors 输入保留"一句由本 ADR 取代；ADR-002 其余决策不变。

## 关联

- [ADR-002](adr-002-gguf-input-lossless-quant.md)（Q1 被本 ADR 取代；Q7 的参考构建方式成为唯一方式）
- [ADR-003](adr-003-validation-tiers.md)（验证分档）
- [`sdx-format.md`](../../specs/sdx-format.md) §2.2、§2.4、§2.5；[`development-plan.md`](../../dev/development-plan.md) §7 P1、§8
