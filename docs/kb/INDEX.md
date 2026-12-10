# Sydrix_RT Knowledge Base Index

> **Single-page routing index for both Gemini and Claude.** Read this file first before scanning `docs/kb/`.
>
> - **Source of Truth (Google Drive)**: [`本地推理引擎研发资料`](https://drive.google.com/drive/folders/1lTLFEP6lAkLHRUUQgHMHPXjDmONOUlPw) (`1lTLFEP6lAkLHRUUQgHMHPXjDmONOUlPw`)
> - **Sync Manifest**: [`docs/kb/.sync-manifest.json`](.sync-manifest.json)
> - **Maintenance Rules**: [`AGENTS.md`](../../AGENTS.md)
> - **Last Synced**: `2026-12-07`

---

## 1. Synced Design & Reference Docs (`docs/kb/docs/`)

| Local File | Original Title | Key Topics / Tags | Summary | Drive Modified |
| :--- | :--- | :--- | :--- | :--- |
| [`metal-tech-stack-and-golden-reference.md`](docs/metal-tech-stack-and-golden-reference.md) | 端侧自研 Metal 推理引擎：技术栈全景与 Golden 蓝本参考 | `metal`, `cpp20`, `gguf`, `quantization`, `golden-reference`, `mvp` | M2 Pro (16 GB, 200 GB/s) 四层技术栈全景、Golden 开源蓝本（llama.cpp / mlx / BaseRT / splash / llm.c）与 MVP 工程骨架。 | 2026-11-30 |
| [`candidate-models-selection-guide.md`](docs/candidate-models-selection-guide.md) | 端侧自研推理引擎：候选特型模型清单与选型指南 | `models`, `moe`, `mamba2`, `linear-attention`, `mtp`, `m2-pro` | 6 个候选特型模型（Mellum2.1、Ling-3.0-tiny、Ring-mini-2.0、Nemotron、Granite-4.0-H-Tiny、Sigma-8B）算子特征与三阶段验证路线。 | 2026-11-30 |
| [`official-docs-and-papers-index.md`](docs/official-docs-and-papers-index.md) | 端侧自研 Metal 推理引擎：官方文档 PDF 与模型技术报告索引 | `metal`, `specs`, `papers`, `mlsys`, `unified-memory`, `model-reports` | Apple Metal 官方规范 PDF、BaseRT 原生 Metal 论文、候选模型技术报告及 2026 MLSys 统一内存异构推理进阶论文直链。 | 2026-12-01 |

---

## 2. Thesis & Paper Notes (`docs/kb/thesis/`)

- Drive Folder: `thesis/` (`14sczMDUxheul2rJYZB2HS8nP9GhXavXQ`) — currently empty on Drive; notes below marked `local` were written from papers read directly.
- See [`thesis/README.md`](thesis/README.md) for the `notes/` (Git-tracked Markdown) vs. `raw/` (gitignored PDF cache) convention.

| Local Note | Paper / Report | Tags | Summary |
| :--- | :--- | :--- | :--- |
| [`heterogeneous-papers.md`](thesis/notes/heterogeneous-papers.md) | NPUMoE (arXiv:2604.18788) + HeteroMosaic (arXiv:2607.12839, AMD) + HELIX (arXiv:2611.06513) | `heterogeneous`, `ane`, `moe`, `roofline`, `placement` | 异构放置依据：ANE 跑 MoE 的离线校准与静态容量、扩展 roofline 与 GEMM 切分、profiling + DP 算子放置（source: local，非 Drive）。 |
| [`basert-papers.md`](thesis/notes/basert-papers.md) | BaseRT (arXiv:2607.00501) + M5 follow-up (arXiv:2607.19438) + repo | `baseRT`, `metal`, `arch-descriptor`, `weight-format`, `blueprint` | 项目蓝本：架构描述符、零分配解码、`.base` 格式、GEMV/GEMM 双路径、实测数据与局限；引擎本体闭源（source: local，非 Drive）。 |

---

## 3. Local Architecture Decisions & Benchmarks (`docs/kb/decisions/`)

- Local-only engineering records (never overwritten by Drive sync). See [`decisions/README.md`](decisions/README.md).

| Local File | Topic | Tags | Summary |
| :--- | :--- | :--- | :--- |
| [`adr-001-initial-architecture-baseline.md`](decisions/adr-001-initial-architecture-baseline.md) | 初始架构基线 D1–D8 | `adr`, `architecture`, `heterogeneous` | C++20+C ABI+Rust、自有 .sdx、CPU/GPU/ANE 极致异构、roofline+profiling+DP 放置、ANE 仅经 Core ML。 |
| [`adr-002-gguf-input-lossless-quant.md`](decisions/adr-002-gguf-input-lossless-quant.md) | 量化模型输入与 `.sdx` 量化格式 | `adr`, `gguf`, `quantization`, `converter` | 各目标模型官方量化版都是 GGUF：转换器以 GGUF 为输入（ADR-004 起是唯一输入），`.sdx` 无损保留源量化（只重排），首批 q8_0/q4_k/q6_k；golden 用同一份 GGUF 解量化的 HF 模型。 |
| [`adr-003-validation-tiers.md`](decisions/adr-003-validation-tiers.md) | 正确性验证分档（全局标准） | `adr`, `validation`, `golden`, `smoke-test` | 每个模型只做固定问题冒烟测试，出问题再深查；新量化类型、新架构第一次出现时用小模型或截断层数的模型与 HF 对拍一次；同架构换尺寸 / 量化不再对拍。 |
| [`adr-004-quantized-models-only.md`](decisions/adr-004-quantized-models-only.md) | 只接入量化模型 | `adr`, `quantization`, `converter`, `gguf` | 浮点模型不会去跑：转换器只接受量化 GGUF，删掉 safetensors 输入、bf16→f16 转换和 f16 的对拍 / 测试；引擎保留 f16 dtype 只为 GGUF 里个别 F16 矩阵。 |
| [`adr-005-structure-consolidation.md`](decisions/adr-005-structure-consolidation.md) | P1 之后的结构收敛 | `adr`, `architecture`, `refactor`, `dtype`, `blocks` | 每份知识只放一处：sydrix-format（.sdx 读写、dtype 表、模型库）、测试夹具收进 sydrix_convert::testing、引擎 dtype 表 kDtypes；P2 完成 dtype 表其余部分与前向拆成算子层 + Block。 |
| [`bench-roofline-m2pro.md`](decisions/bench-roofline-m2pro.md) | M2 Pro CPU/GPU/ANE roofline（P0） | `bench`, `roofline`, `ane`, `shared-bandwidth` | GPU 读 192 GB/s、矩阵 5.6 TF；ANE 8.7 TF（M≥256）但带宽 59 GB/s、调用 50 µs；AMX 2.65 TF；总线上限约 187 GB/s。Prefill 异构理论约 3 倍，Decode 归 GPU。 |

---

## 4. Project Engineering Docs (`docs/dev/`, `docs/specs/`)

- Not part of Drive sync. Read these before writing code or creating files.

| Local File | Topic | Status | Summary |
| :--- | :--- | :--- | :--- |
| [`../dev/development-plan.md`](../dev/development-plan.md) | 正式开发计划 | `accepted` | BaseRT 蓝本 + CPU/GPU/ANE 极致异构（roofline/profiling/DP 放置、NPUMoE 式 ANE-MoE）、dedicated/companion 档位、模型解耦、P0–P7 里程碑；P0、P1 已完成（P1：量化 GGUF 闭环 + pi 工具调用对话，§3.3 有 pi 接入步骤）。 |
| [`../dev/handoffs/2026-12-10-p1-complete.md`](../dev/handoffs/2026-12-10-p1-complete.md) | 交接 2026-12-10：P1 完成 | `accepted` | P1 位置索引、实测速度（长上下文解码掉速、prefill 慢的原因）、已知局限、P2 建议顺序（先按 ADR-005 拆前向接缝，再做性能）。 |
| [`../dev/handoffs/2026-12-07-p0-complete.md`](../dev/handoffs/2026-12-07-p0-complete.md) | 交接 2026-12-07：P0 完成 | `accepted` | 仓库与环境状态、已完成内容索引、M2 Pro roofline 关键数据、已知局限（roofline 分析模型未实现）、下一步待决（P1 或先做 RooflineModel）。 |
| [`../dev/development-conventions.md`](../dev/development-conventions.md) | 开发规范 | `accepted` | 目录归属、持久/临时文件生命周期、命名、C++/Rust/Metal/Python 代码规范、文档、测试与 agent 约束。 |
| [`../specs/sdx-format.md`](../specs/sdx-format.md) | `.sdx` 权重格式 v1 | `accepted` | 16 字节前导 + JSON 头 + 64 KiB 对齐数据区；JSON 头字段、张量条目、dtype（f32/f16/q8_0/q4_k/q6_k/q8g128/q4g64）平面排布与读取校验；`source.file` 与 GGUF 来源 dtype（ADR-002）、类型不同的融合张量按行分段；C++ 读 / Rust 写已实现。 |
| [`../specs/c-abi.md`](../specs/c-abi.md) | C ABI | `accepted` | 唯一跨语言边界：规则、线程与版本规则、P0 函数、P1 签名（模型/会话/采样/调控/统计，P1.3–1.5 已实现）与当前实现限制。 |
| [`../specs/arch-descriptor.md`](../specs/arch-descriptor.md) | ArchDescriptor | `accepted` | 模型结构描述符 v1：字段、kind 登记表、规范张量名（含行分段 `.part<k>`）、校验规则（含当前内核限制）、Qwen3-0.6B 示例。 |
