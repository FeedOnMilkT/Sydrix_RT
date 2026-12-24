---
title: "ADR-002: 量化模型以 HF 上的 GGUF 为主输入，.sdx 无损保留源量化"
slug: "adr-002-gguf-input-lossless-quant"
source: "local"
status: "accepted"
updated: "2026-12-10"
tags: [adr, gguf, quantization, converter, sdx, golden]
summary: "2026-12-09 决定：项目主要使用 Hugging Face 上别人量化好的模型，而各目标模型的官方量化版都是 GGUF。因此转换器以 GGUF 为量化模型的主输入，.sdx 原样保留源量化的数学定义（反量化逐位相同、位宽与 llama.cpp 一致），只做排布重排，不二次量化；首批 dtype 为 q8_0、q4_k、q6_k。"
---

# ADR-002：量化模型以 HF 上的 GGUF 为主输入，`.sdx` 无损保留源量化

## 背景

- 用户确认（2026-12-09）：项目大概率使用 Hugging Face 上**别人已经量化好的版本**，而不是自己从 bf16 量化。模型一律从 HF 获取（`scripts/dev hf-fetch`）。
- 原计划（[`development-plan.md`](../../dev/development-plan.md) §7 P1）是转换器自己把 bf16 量化成 `q8g128` / `q4g64`（[`sdx-format.md`](../../specs/sdx-format.md) §2.4）。这条路对"用别人量化好的模型"不适用。
- 2026-12-09 调查了 HF 上各目标模型的量化版本：

| 模型 | 官方量化版本 | 其他常见版本 |
| :--- | :--- | :--- |
| Qwen3-0.6B / 4B / 8B | `Qwen/*-GGUF`：0.6B 只有 Q8_0；4B 有 Q4_K_M、Q5_0、Q5_K_M、Q6_K、Q8_0 | `Qwen/*-MLX-4bit`、`*-AWQ`、`*-FP8`；unsloth / bartowski 的全套 GGUF |
| Mellum2.1-12B-A2.5B | `JetBrains/*-GGUF`：Q4_K_M、Q6_K、Q8_0、MXFP4_MOE（另有 MTP 版） | bartowski GGUF |
| Nemotron-3-Nano-4B | `nvidia/*-GGUF`：Q4_K_M；`nvidia/*-FP8` | unsloth / lmstudio GGUF |
| Ling-3.0-tiny | `inclusionAI/*-GGUF`：Q4_K_M、Q5_K_M、Q6_K、Q8_0 | `rapid-mlx/*-MLX-4bit` |
| Gemma-4-E4B | `google/*-qat-q4_0-gguf`（量化感知训练的 q4_0） | lmstudio MLX 4/5/6/8bit、unsloth GGUF |

结论：**5 个目标模型的官方量化发布都是 GGUF**，主力是 Q4_K_M 和 Q8_0。MLX、AWQ、FP8 只覆盖部分模型。

## 决策

| # | 决策 |
| :--- | :--- |
| Q1 | **量化模型的主输入是 HF 上的 GGUF 文件。** ~~HF safetensors（bf16）输入保留，用于 f16 基线、golden 对拍和没有 GGUF 的模型。~~ **2026-12-10 由 [ADR-004](adr-004-quantized-models-only.md) 取代：只接入量化模型，GGUF 是唯一输入。** MLX / AWQ / FP8 暂不支持，需要时另写 ADR。 |
| Q2 | **不二次量化。** `.sdx` 原样保留源量化的数学定义：反量化结果与源文件逐位相同，每权重位数与源文件（也即 llama.cpp）相同。转换期只允许**重排**（拆成 256 字节对齐的平面、按内核需要交织），不改数值。 |
| Q3 | **首批 dtype**：`q8_0`、`q4_k`、`q6_k`（覆盖 Q8_0 和 Q4_K_M，P1.6）；`q4_0`（Gemma QAT；Gemma 2026-12-24 移出范围，暂不做）；`mxfp4`（Mellum MoE，P5）；`q5_k` / `q5_0` 按需。每种 dtype 的平面排布在实现时写进 `sdx-format.md` §2.4（只增不改，不升 `format_version`）。 |
| Q4 | **dtype 命名**：源自 GGUF 的类型沿用 llama.cpp 的名字转小写（`q4_k`、`q6_k`、`q8_0`），一眼能对应源格式；我们自定义的仿射格式保留 `<type><bits>g<group>`（`q8g128`、`q4g64`）。两者不混用。 |
| Q5 | **每个张量各自的 dtype。** Q4_K_M 这类"混合"文件里不同张量类型不同（主要是 Q4_K 与 Q6_K，norm 为 F32），`.sdx` 本来就按张量记录 `dtype`，照搬即可。头部 `metadata.quant` 记录源文件的类型名（如 `"Q4_K_M"`）。 |
| Q6 | **映射层多一种输入，描述符不变。** 每个家族模块（`crates/sydrix-convert/src/arch/<family>.rs`）增加 GGUF 路径：从 GGUF 元数据（`<arch>.attention.head_count` 等）生成 ArchDescriptor，把 llama.cpp 张量名（`blk.{i}.attn_q.weight` 等）映射到规范名并照常融合。同一模型从 safetensors 或 GGUF 转出的 `arch` 必须相同（测试保证）。llama.cpp 转换脚本对某些架构做过的权重变换（如 LLaMA 式 RoPE 的 Q/K 行重排）在映射里显式处理，并由 golden 对拍兜底。 |
| Q7 | **量化模型的 golden 参考 = 同一份 GGUF 解量化后的 HF 模型。** 用 `gguf` Python 包把 GGUF 张量解成浮点，映射回 HF 名字，装进原始 HF 仓库 config 构建的模型，再跑 `export_reference.py`。transformers 原生支持 `gguf_file=` 的架构（已核实 qwen3、gemma3、gemma4）可以直接用；不支持的（如 Ling 的 bailing 架构）走前一种方式。`gguf` 包加入 `tools/pyproject.toml`。 |
| Q8 | **P1 验收调整**：量化模型与"同一份 GGUF 的参考输出"对拍，阈值同 f16（逐层余弦 ≥ 0.999、top-1 一致率 ≥ 99%，P1 期间校准）；相对 bf16 的困惑度变化只报告，不作为门槛（它衡量的是上游量化质量，不是我们的实现）。P1.6 首个目标：`Qwen/Qwen3-4B-GGUF` 的 Q8_0 与 Q4_K_M；快速迭代可用第三方的 `unsloth/Qwen3-0.6B-GGUF` Q4_K_M。**2026-12-10 由 [ADR-003](adr-003-validation-tiers.md) 调整**：对拍在 Qwen3-0.6B 的 Q8_0、Q4_K_M 上做，4B 只做冒烟测试。 |

本 ADR 是对 ADR-001 D2 的细化，不是推翻：D2 已规定"GGUF / safetensors 只作为转换输入"，引擎仍只读 `.sdx`（不直接读 GGUF 的理由见 ADR-001「备选方案」）。

## 备选方案

1. **自己从 bf16 量化（原 P1.6 方案，`q8g128` / `q4g64`）**：用别人量化好的模型时等于二次量化，精度只降不升；Gemma 的 QAT q4_0 换格式会丢掉量化感知训练的收益。不再作为主路径；`q8g128` / `q4g64` 留在规格里，等真正需要时再实现（例如只有 bf16 发布的模型）。
2. **把各种源格式统一重打包成一族通用仿射格式（`q4gN` / `q8gN`）**：内核种类最少，但 Q4_K（4.5 bpw）每 32 个权重要存 f16 scale + bias，变成 5.0 bpw（+11%），子块 scale 乘积存成 f16 还有舍入；Q6_K 没有 6 位仿射格式，只能升到 `q8g16`（约 9 bpw，+37%）。Decode 受带宽限制，体积大就是慢。不选。
3. **引擎直接读 GGUF**：ADR-001 已否决（结构描述按架构名分支、无融合、32 字节对齐、交错块排布不利于我们的内核）。维持。
4. **以 MLX / AWQ / FP8 为主输入**：只覆盖部分目标模型（Mellum 只有 GGUF 和 bf16）。不选。备注：MLX 4bit（仿射、每 64 个一组）与我们的 `q4g64` 数学定义一致，将来需要时可近乎无损导入。

## 后果

- **内核**：每种 GGUF dtype 各需一套 GEMV（M=1）/ GEMM（M>1）内核，llama.cpp 的 Metal 内核作对照（ADR-001 D6）。P2 与 llama.cpp 比速度时双方权重完全相同，对比更干净。
- **转换器**：新增 GGUF 读取器（元数据键值 + 张量表 + 对齐数据区）和每种 dtype 的块重排；家族模块各加一条 GGUF 路径；分词器和聊天模板从 GGUF 元数据或原 HF 仓库取得（实现时定，写进 `sdx-format.md` §2.2）。
- **规格**：`sdx-format.md` 的 `source` 增加可选字段 `file`（GGUF 文件名）；新 dtype 的排布随实现补进 §2.4。都是新增，不升版本。
- **工具链**：`tools/` 增加 `gguf` 依赖和"GGUF 解量化 → HF 模型"的 golden 路径。
- **ANE（P3）**：Core ML 要 FP16 激活 + INT8 权重。GGUF 的 4/6 位权重给 ANE 用时需要转换，那一份副本可能有损；只影响 ANE 路径，已在 [ADR-010](adr-010-p3-ane-prefill-split.md) ④ 定为默认 int8、可选 int4。
- **文档同步**：`development-plan.md` §7 P1 的转换器与退出标准、§8 决策表，以及 `development-conventions.md` §4 的量化标识命名，按本 ADR 修改。

## 关联

- [ADR-001](adr-001-initial-architecture-baseline.md)（D2、D6）
- [`sdx-format.md`](../../specs/sdx-format.md)、[`arch-descriptor.md`](../../specs/arch-descriptor.md)
- llama.cpp 量化块定义：`ggml/src/ggml-common.h`（`block_q8_0` 每 32 个权重 34 字节；`block_q4_K` 每 256 个 144 字节；`block_q6_K` 每 256 个 210 字节）
