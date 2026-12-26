# Sydrix_RT Knowledge Base Index

> **Single-page routing index for both Gemini and Claude.** Read this file first before scanning `docs/kb/`.
>
> - **Source of Truth (Google Drive)**: [`本地推理引擎研发资料`](https://drive.google.com/drive/folders/1lTLFEP6lAkLHRUUQgHMHPXjDmONOUlPw) (`1lTLFEP6lAkLHRUUQgHMHPXjDmONOUlPw`)
> - **Sync Manifest**: [`docs/kb/.sync-manifest.json`](.sync-manifest.json)
> - **Maintenance Rules**: [`AGENTS.md`](AGENTS.md) in this directory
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
| [`flash-attention-and-flash-decoding.md`](thesis/notes/flash-attention-and-flash-decoding.md) | FlashAttention-2 (arXiv:2307.08691) + Flash-Decoding + FlashDecoding++ | `flash-attention`, `split-k`, `online-softmax`, `decode` | 分块 + 在线 softmax、沿 KV 的 split-K 与 LSE 归约，对照当前单 simdgroup 注意力给出 P2.4 设计（source: local，非 Drive）。 |
| [`llama-cpp-metal-kernels.md`](thesis/notes/llama-cpp-metal-kernels.md) | llama.cpp ggml-metal @ e571a692 | `llama-cpp`, `metal`, `gemv`, `gemm`, `fusion` | decode GEMV 行并行、小 M MMA 选核、mul_mm 瓦片、FA vec/split-K、融合与编码策略（source: local，非 Drive）。 |
| [`mlx-metal-kernels.md`](thesis/notes/mlx-metal-kernels.md) | MLX @ b38ebf45 | `mlx`, `simdgroup-matrix`, `quantized`, `sdpa` | steel GEMM tile、量化 qmv/qmv_mma/qmm 按 M 分派、decode SDPA 1-pass/2-pass 规则（source: local，非 Drive）。 |
| [`apple-silicon-inference-optimizations.md`](thesis/notes/apple-silicon-inference-optimizations.md) | arXiv:2610.31479 | `apple-silicon`, `speculative-decoding`, `kv-cache`, `m2-pro` | M2 Pro 实测：投机解码 E2E 为负、split-KV 非免费、字节流量主导、前缀复用有效（source: local，非 Drive）。 |
| [`kv-cache-ssd-offload.md`](thesis/notes/kv-cache-ssd-offload.md) | KVSwap (arXiv:2511.11907) + Agent Memory (arXiv:2603.04428) + CachedAttention (arXiv:2403.19708) + Gandalf (arXiv:2610.30791) | `kv-cache`, `ssd`, `session-persistence`, `p4` | KV 换出到 SSD：闲置会话整段存取比重算快约 50 倍，解码中流式读盘不划算；建议放 P4，「早写、晚丢」（设计见 adr-009），附本机 SSD 实测（source: local，非 Drive）。 |

---

## 3. Local Architecture Decisions & Benchmarks (`docs/kb/decisions/`)

- Local-only engineering records (never overwritten by Drive sync). See [`decisions/README.md`](decisions/README.md).

| Local File | Topic | Tags | Summary |
| :--- | :--- | :--- | :--- |
| [`adr-001-initial-architecture-baseline.md`](decisions/adr-001-initial-architecture-baseline.md) | 初始架构基线 D1–D8 | `adr`, `architecture`, `heterogeneous` | C++20+C ABI+Rust、自有 .sdx、CPU/GPU/ANE 极致异构、roofline+profiling+DP 放置、ANE 仅经 Core ML。 |
| [`adr-002-gguf-input-lossless-quant.md`](decisions/adr-002-gguf-input-lossless-quant.md) | 量化模型输入与 `.sdx` 量化格式 | `adr`, `gguf`, `quantization`, `converter` | 各目标模型官方量化版都是 GGUF：转换器以 GGUF 为输入（ADR-004 起是唯一输入），`.sdx` 无损保留源量化（只重排），首批 q8_0/q4_k/q6_k；golden 用同一份 GGUF 解量化的 HF 模型。 |
| [`adr-003-validation-tiers.md`](decisions/adr-003-validation-tiers.md) | 正确性验证分档（全局标准） | `adr`, `validation`, `golden`, `smoke-test` | 每个模型只做固定问题冒烟测试，出问题再深查；新量化类型、新架构第一次出现时用小模型或截断层数的模型与 HF 对拍一次；同架构换尺寸 / 量化不再对拍。 |
| [`adr-004-quantized-models-only.md`](decisions/adr-004-quantized-models-only.md) | 只接入量化模型 | `adr`, `quantization`, `converter`, `gguf` | 浮点模型不会去跑：转换器只接受量化 GGUF，删掉 safetensors 输入、bf16→f16 转换和 f16 的对拍 / 测试；引擎保留 f16 dtype 只为 GGUF 里个别 F16 矩阵。 |
| [`adr-005-structure-consolidation.md`](decisions/adr-005-structure-consolidation.md) | P1 之后的结构收敛 | `adr`, `architecture`, `refactor`, `dtype`, `blocks` | 每份知识只放一处：sydrix-format（.sdx 读写、dtype 表、模型库）、测试夹具收进 sydrix_convert::testing、引擎 dtype 表 kDtypes；P2.1/P2.2 已完成 A′（测试侧 codec 表、Rust 单表、跨语言端到端）与 B（MetalOps + 单一 Block 基类，数值逐位不变）。 |
| [`adr-006-p2-scope-and-decisions.md`](decisions/adr-006-p2-scope-and-decisions.md) | P2 的范围与决定 | `adr`, `p2`, `benchmark`, `c-abi`, `moe` | llama.cpp 固定 tag 源码构建作对照（mlx-lm 对照 2026-12-22 已取消）；带宽 ≥ 75% 按 4B 判（不上 8B dense）；新增多 token 的 sdx_session_generate；删除 q8g128/q4g64；跨语言 dtype 一致性靠端到端加载测试；为 MoE/MTP 留 6 个接缝；P2.0–P2.5 子阶段。 |
| [`adr-007-memory-ledger-and-awareness.md`](decisions/adr-007-memory-ledger-and-awareness.md) | 不让整机卡死：内存记账、准入、压力看门狗与 GPU 时间片 | `adr`, `memory`, `gpu`, `resource-governor`, `companion` | 卡死机制：GPU 用到的权重 / KV 被 wire、换不出去，以及长命令缓冲独占 GPU；统一记账 + 按系统余量与保底线准入 + 250 ms 看门狗 L1–L3（直到释放 KV）+ 命令缓冲时长上限 + 全机 GPU 重任务排队；附 stress 验收与 M0–M6。 |
| [`adr-008-p2-gpu-kernels.md`](decisions/adr-008-p2-gpu-kernels.md) | P2.4 GPU 性能设计 | `adr`, `metal`, `gemv`, `gemm`, `attention`, `sampling` | 逐核计时（encoder 时间戳）；matmul 按 M 选 GEMV / GEMM；decode 注意力组内沿 KV 加宽，长上下文换用矩阵内核；prefill 用 GEMM + 分块注意力；`sdx_session_generate` 两级流水线 + GPU 采样；融合与按模型形状特化的实测结果、无收益尝试清单；含工作拆分与验收。 |
| [`adr-009-kv-session-store.md`](decisions/adr-009-kv-session-store.md) | 闲置会话的 KV 存到 SSD | `adr`, `p4`, `kv-cache`, `ssd`, `privacy` | 已实现：只在请求之间存取，生成循环零改动；引擎只给导出 / 导入原语，策略在独立 Rust 模块和 I/O 线程；早写晚丢；只追加文件 + 分段校验；默认关闭；4B 恢复 4K 上下文 266 ms；含实现记录。 |
| [`adr-010-p3-ane-prefill-split.md`](decisions/adr-010-p3-ane-prefill-split.md) | P3 先只切 prefill 的 FFN（已被 ADR-015 取代，代码已删除） | `adr`, `p3`, `ane`, `core-ml`, `prefill`, `planner` | 每层 FFN 沿中间维切给 GPU + ANE；校准阶段用扩展 roofline 预测、实测修正后选比例，精度不合格就减小份额；ANE 副本默认 int8、可选 int4，不用 f16 权重；两块错开的流水线；Core ML（默认）与 Core AI 都已实现，同一接口、精度相同；DP Planner 推迟到 P5/P6；ANE 路径的数值标准已定（99% 的 token 余弦 ≥ 0.999，top-1 ≥ 99%）。 |
| [`adr-011-evaluation-framework.md`](decisions/adr-011-evaluation-framework.md) | 评测框架 | `adr`, `p4`, `evaluation`, `roofline`, `trace` | 接 MoE 之前先做评测（v1 已实现）：速度、利用率、访存、气泡、质量写进同一份记录；判断快慢看持续多轮对话的总时间，瞬时速率只作诊断；质量不过速度不算；实测 GPU 空等约 1–3%、ANE 闲约 70%、矩阵乘为峰值的 67%。 |
| [`adr-013-evaluation-v2.md`](decisions/adr-013-evaluation-v2.md) | 评测第二版 | `adr`, `p4`, `evaluation`, `ioreport`, `ab-test`, `history` | 取代 ADR-011 的「计数器要 root」：libIOReport 不需要 root，DRAM 读写字节与 GPU 能耗可读，已用已知负载验证（误差 ≤ 4%）；对话时间 = roofline + 按秒排序的损失 + 未解释部分；`--record` / `--history` / `--ab`（ABBA、配对区间）；CPU / ANE / DRAM 能耗读不到；只评价校准后的整段推理，质量由任务和回答的意思决定（⑨）。 |
| [`adr-014-calibration-v2.md`](decisions/adr-014-calibration-v2.md) | 校准第二版 | `adr`, `p5`, `ane`, `calibration`, `moe`, `scheduling` | 目标是整段对话的 prefill 时间，内存和 KL 散度（可相加）是约束；按图选择 QKV、稠密 FFN、MoE 热专家；一次前向均分两块错开走，短提示词也能分担；部分之间会互相干扰，组合也要实测；取自 NPUMoE / HeteroMosaic / HELIX，偏离处写明理由；MoE 默认用运行时给权重的图，引擎按实测时间表规划每次 prefill（⑧）。 |
| [`adr-015-run-time-weights.md`](decisions/adr-015-run-time-weights.md) | 权重运行时传入（MoE 起，现在任何模型） | `adr`, `p5`, `ane`, `moe`, `prefill`, `scheduling`, `metal` | ANE 图只有形状，权重由 GPU 现场解包成 int8 传入；Mellum 1024 token 快 1.58×，不丢 token；ANE int8 乘法静默算错的条件与归一化；GPU 不在两条队列间切换，改用一条队列固定轮流；按块大小选图；MoE 的精度标准与噪声对照；稠密和混合模型也用，行数超过 16384 的矩阵切成几块；大矩阵按行分给 ANE 和 GPU 同时算（Qwen3.5-4B 2048 token 4080 → 2233 ms） |
| [`adr-016-memory-for-both-units.md`](decisions/adr-016-memory-for-both-units.md) | 给 GPU 和 ANE 腾出内存 | `adr`, `p5`, `memory`, `kv-cache`, `sliding-window`, `metal`, `ane` | 多锁定的约 1 GiB 来自 GPU 驱动合并编码器，不是 ANE；prefill 的算子分开提交；窗口层的 KV 只留一个环，8K 上下文 448 → 196 MiB；回退可能退到 0，存盘的段带「完整」标记；不含权重的 ANE 图可以动用余量，至少留 1 GiB。 |
| [`adr-017-less-waiting.md`](decisions/adr-017-less-waiting.md) | 少等一点（交接、decode、常驻、规划） | `adr`, `p5`, `metal`, `ane`, `scheduling`, `decode`, `prefill`, `calibration` | ANE 等 GPU 的通知会晚 7–10 ms，改为每 50 µs 看一次事件，上下文深处的前向快 13%；decode 内核每条指令拆两个权重；权重保持常驻 180 s；上下文头 8 个 token 只用 GPU；时间表带上文长度（products.json 第 3 版）；装不下时选最快的图组合；附证伪的做法。 |
| [`adr-018-recurrent-state.md`](decisions/adr-018-recurrent-state.md) | 循环状态放在几个槽里 | `adr`, `p6`, `linear-attention`, `kda`, `state`, `session`, `memory` | 线性注意力的状态不能截短：每次前向写到另一个槽，用不到的槽就是会话能回去的位置，按重算代价决定放弃哪个；Block 只声明大小；会话存盘暂不支持。 |
| [`adr-019-hybrid-moe-kernels.md`](decisions/adr-019-hybrid-moe-kernels.md) | 混合注意力和小专家（算法、块、分担都由模型的数据决定） | `adr`, `p6`, `metal`, `ane`, `kda`, `mla`, `moe`, `prefill`, `calibration`, `loading` | 潜在注意力的两种算法按运算量选；KDA 拆成三段；块的大小由专家数决定；ANE 拿几个矩阵由校准实测；加载时后台预读权重，冷启动后的第一个请求 3.35 → 0.82 s |
| [`adr-020-memory-structure.md`](decisions/adr-020-memory-structure.md) | 内存管理的结构：声明、布局、准入、持有各有一个负责人（草案） | `adr`, `p6`, `memory`, `ledger`, `state`, `scratch`, `weights`, `ane`, `refactoring` | ADR-007 的规则不变，改的是执行它的代码分工：Block 用同一段代码算大小和切分，账本一次授予，WeightStore 管权重的一生，AneShare 管 ANE 分担，释放只有一个入口；权重改为共享映射、只留一份，账本的标记因此有期限；列出 8 处缺陷和验收结果。 |
| [`adr-021-models-on-demand.md`](decisions/adr-021-models-on-demand.md) | 服务按请求加载模型，同一时间只留一个 | `adr`, `p6`, `server`, `memory`, `pi`, `model-switching` | 旧模型答完并释放后才加载新的，不随客户端断开取消；5 分钟没有请求或最后一个 pi 关掉就释放；换模型后的加载要等系统收回内存；模型名对不上就报错，不冒名回答 |
| [`adr-022-constrained-tool-calls.md`](decisions/adr-022-constrained-tool-calls.md) | 工具调用守住格式：先自由采样，不合格的 token 拒收重抽 | `adr`, `tool-calls`, `constrained-decoding`, `sampling`, `sydrix-guide`, `c-abi` | 参数必须符合格式和工具的 JSON Schema，对所有模型生效；GPU 流水线照常跑，拒收才算 mask，概率和每步都用 mask 相同；只修形式，怕伤到内容时放手；C ABI v6 |
| [`adr-023-hybrid-mixers.md`](decisions/adr-023-hybrid-mixers.md) | 混合架构：一层一个子块，循环 mixer 按 8 个 token 一块算 | `adr`, `p7`, `linear-attention`, `delta-net`, `mamba2`, `ssm`, `block`, `qwen3.5`, `nemotron` | 层可以只有 mixer 或只有 FFN；delta 规则的两个变体共用一个 Block 和一份内核；Mamba-2 每 8 个 token 只读写一次状态，用矩阵乘完成；所有大矩阵都经 `product()` 交出去，稠密模型用 ANE 不再需要第二份权重。 |
| [`adr-024-schedule-descriptor.md`](decisions/adr-024-schedule-descriptor.md) | 每个模型一份调度描述符 | `adr`, `framework`, `calibration`, `scheduling`, `isolation`, `op-family`, `descriptor`, `planner`, `refactoring` | 接入 A 拖慢 B 的根源是决定没有按模型分开：校准搜索并写出描述符，加载时求解成不可变的计划，运行时只选或缩；资源分配模块都是「参数、求解、查表、候选」四件；新机制先作为选项并存；描述符管不到的机制代码由命令流记录和守门测速守住。 |
| [`adr-012-resource-profiles.md`](decisions/adr-012-resource-profiles.md) | 资源档位 | `adr`, `p4`, `resource-governor`, `companion` | 档位是一组数字；companion 的 GPU 占空比 40%，前台 CPU 损失 ≤ 12.5%；代价来自内存带宽；与 ANE 分担的块可用到命令缓冲上限的 2 倍，暂停后自动重试；L3 或空闲 5 分钟时连模型一起释放。 |
| [`bench-p4-hetero-m2pro.md`](decisions/bench-p4-hetero-m2pro.md) | P4 异构推理实测（macOS 27） | `bench`, `p4`, `ane`, `conversations`, `profiles` | 整段 agent 对话因 ANE 快 1.07 / 1.23 / 1.17 倍（0.6B / 1.7B / 4B），chat 不变；pp512 为 1.36 / 2.57 / 1.68 倍，不能代表对话；三个模型精度都合格；纯气泡 ≤ 3%；companion 下前台 CPU 损失 ≤ 12.5%；ANE 休眠、KV 容量等只有整段对话才看得到的问题及其修复。 |
| [`bench-p3-split-calibration-m2pro.md`](decisions/bench-p3-split-calibration-m2pro.md) | P3 切分实测与校准 | `bench`, `p3`, `ane`, `roofline`, `calibration` | pp512 1.17 / 1.49 / 1.59 倍（0.6B / 1.7B / 4B），decode 变化 < 1%；NaN 与死锁的原因和修复；六段文本合计的精度（三个模型都通过，4B 99.1% 刚好过线）；L3 真实压力释放约 1.2 s；4B 多占 1.4 GiB。 |
| [`bench-p3-ane-feasibility-m2pro.md`](decisions/bench-p3-ane-feasibility-m2pro.md) | P3.0 可行性实测 | `bench`, `p3`, `ane`, `core-ml`, `prefill` | 结论：可以做。推算 prefill 约 1.4 倍（未端到端实现）；GPU 与 ANE 互相拖慢 ≤ 1%；权重是系统级 wired 内存；int8 大体同速、内存减半；fp16 误差集中在第一个 token。 |
| [`bench-p2-gpu-m2pro.md`](decisions/bench-p2-gpu-m2pro.md) | P2 GPU 性能对照 llama.cpp | `bench`, `p2`, `decode`, `prefill` | q4_k_m 门槛全过：decode 1.106–1.231×，pp512 0.916–0.929×，4B 147.4 GB/s；短板是 pp2048（0.85–0.90×）和 4B q8_0 decode（持平）；含 6 个接缝核对（② 部分满足）。 |
| [`bench-roofline-m2pro.md`](decisions/bench-roofline-m2pro.md) | M2 Pro CPU/GPU/ANE roofline（P0） | `bench`, `roofline`, `ane`, `shared-bandwidth` | GPU 读 192 GB/s、矩阵 5.6 TF；ANE 8.7 TF（M≥256）但带宽 59 GB/s、调用 50 µs；AMX 2.65 TF；总线上限约 187 GB/s。Prefill 异构理论约 3 倍，Decode 归 GPU。 |

---

## 4. Project Engineering Docs (`docs/guide/`, `docs/dev/`, `docs/specs/`, `docs/brand/`)

- Not part of Drive sync. Read these before writing code or creating files.
- **Published**: `docs/guide/`, `docs/specs/`, `docs/skills/`, `docs/brand/`, `docs/assets/`, and in `docs/dev/` only `development-conventions.md` and `extending.md`. The plan, the OKRs and the handoffs are internal, like this directory.

| Local File | Topic | Status | Summary |
| :--- | :--- | :--- | :--- |
| [`../dev/development-plan.md`](../dev/development-plan.md) | 正式开发计划 | `accepted` | BaseRT 蓝本 + CPU/GPU/ANE 极致异构（roofline/profiling/DP 放置、NPUMoE 式 ANE-MoE）、dedicated/companion 档位、模型解耦、P0–P7 里程碑；P0、P1 已完成（P1：量化 GGUF 闭环 + pi 工具调用对话，§3.3 有 pi 接入步骤）；P2、P3、P4 已完成（验收见 bench-p2-gpu-m2pro、bench-p3-split-calibration-m2pro、bench-p4-hetero-m2pro）；P5（Mellum）已合并；P6 的 Ling 已接入，速度目标大多没达到（见最新交接），下一个是 P7 的 Qwen3.5-4B。 |
| [`../dev/p4-okr.md`](../dev/p4-okr.md) | P4 OKR | `accepted` | 按实测 roofline 天花板定的、几乎无法完成的 P4 目标（速度、档位、评测、KV、Core AI、架构约束）；2026-12-23 打分 0.63；退出标准仍以开发计划为准。 |
| [`../dev/p5-okr.md`](../dev/p5-okr.md) | P5 OKR | `draft` | Mellum2.1-12B-A2.5B 的努力方向：对话时间按 roofline 定（agent 7.0 s、chat 6.5 s），ANE 分担热专家且不丢 token，校准以整段对话为目标、内存和精度为约束；退出标准仍以开发计划为准。 |
| [`../dev/p6-okr.md`](../dev/p6-okr.md) | P6 OKR | `draft` | Ling-3.0-tiny 的努力方向：对话时间按 roofline 定（agent 3.0 s、chat 3.5 s），查出并修掉引擎里只对旧模型成立的假设，带循环状态的会话也能回退和复用；附试验记录；退出标准仍以开发计划为准。 |
| [`../dev/p7-okr.md`](../dev/p7-okr.md) | P7 OKR | `draft` | Qwen3.5-4B 和 Nemotron-3-Nano-4B 的努力方向：稠密模型的解码按带宽定（≤ 16.0 / 15.5 ms 每 token），prefill 两个单元一起 ≥ 1500 tok/s；同时把接入模型做成别人能照着做的流程和 skill；退出标准仍以开发计划为准。 |
| [`../dev/framework-okr.md`](../dev/framework-okr.md) | 框架 OKR | `draft` | 接入 A 时 B 的命令流和速度都不变、接入新模型只加文件、变慢在提交之前被拦下；附 P7 两次变慢的根源、做法和每一项的得分。 |
| [`../dev/extending.md`](../dev/extending.md) | 扩展与移植指南 | `accepted` | 每种扩展（芯片、档位、dtype、Block、模型家族、对话格式）改哪一处表；换一台 Mac 的步骤（测试 → `scripts/dev tune-gpu` → 加一行参数）；内核契约与可调参数；目前限制（只在 M2 Pro 实测，不支持 iOS）。 |
| [`../guide/quick-start.md`](../guide/quick-start.md) / [中文](../guide/quick-start.zh-CN.md) | 快速上手 | `accepted` | 从一台新 Mac 到校准好的模型：安装、下载、转换、检查、校准、启动。 |
| [`../guide/serving.md`](../guide/serving.md) / [中文](../guide/serving.zh-CN.md) | 部署服务 | `accepted` | 模型何时加载和释放、接口字段、接入 pi 和其他客户端、登录时启动、排查问题。 |
| [`../guide/configuration.md`](../guide/configuration.md) / [中文](../guide/configuration.zh-CN.md) | 配置 | `accepted` | 模型卡、资源档位、内存限制、描述符、环境变量、文件位置。 |
| [`../skills/quick-start/SKILL.md`](../skills/quick-start/SKILL.md) | 技能：部署和开发 | `accepted` | 给 AI agent 照着做：检查机器、编译、第一个模型、校准、服务、开发循环。 |
| [`../skills/onboard-model/SKILL.md`](../skills/onboard-model/SKILL.md) | 技能：接入自己的模型 | `accepted` | 给用户和 AI agent 照着做：先判断能不能跑（`sydrix check`），再转换、写模型卡、接 pi、对拍、校准、调速；每一步都有命令和通过标准，附新架构、性能和踩坑三份参考。`.claude/skills/onboard-model` 指向它。 |
| [`../dev/handoffs/2026-12-26-beta-release.md`](../dev/handoffs/2026-12-26-beta-release.md) | 交接 2026-12-26：第一个 beta 版 | `accepted` | 删掉了什么、公开与内部的界线、改写历史的办法、验证快照、剩下的事。 |
| [`../dev/handoffs/2026-12-26-p7-complete.md`](../dev/handoffs/2026-12-26-p7-complete.md) | 交接 2026-12-26：P7 收尾，两个 4B 模型和框架整理都进了 `main` | `accepted` | 两个会话的共同收尾：换模型的验证（五个模型两两互换、真 pi 同一段对话）、各模型的速度和得分、合并后的验证快照、无收益的内核尝试、剩下的事。**最新交接，接手先读。** |
| [`../dev/handoffs/2026-12-26-framework-isolation.md`](../dev/handoffs/2026-12-26-framework-isolation.md) | 交接 2026-12-26：每个模型一份描述符，接入 A 不再拖慢 B | `accepted` | 四个模型的整段对话都不比接入 P7 之前慢；代码位置、接入和校准的步骤、验证快照、校准规则踩过的坑、没做完的事（ANE 分工还在旧文件里、接入演练、守门）。 |
| [`../dev/handoffs/2026-12-25-p7-qwen35-nemotron-onboarding.md`](../dev/handoffs/2026-12-25-p7-qwen35-nemotron-onboarding.md) | 交接 2026-12-25：Qwen3.5-4B 和 Nemotron-3-Nano-4B 接入 | `accepted` | 两个模型在 GPU + ANE 上跑通并接入 pi，接入流程做成 skill；速度与 llama.cpp 对比、验证快照、踩过的坑；P7 的共用改动让 Mellum 变慢，修了大半，剩下的见框架交接。 |
| [`../dev/handoffs/2026-12-25-framework-generality.md`](../dev/handoffs/2026-12-25-framework-generality.md) | 交接 2026-12-25：框架层面的通用性与整理，另开会话做 | `accepted` | 框架会话与 P7 模型会话各管哪些文件、怎么合并和轮流用 GPU；第一件事是 `9949d49` 让 Mellum 的长对话慢约 0.5 s，附二分数据、验证方法和完成标准；另列五处查到但没动的地方。 |
| [`../dev/handoffs/2026-12-25-p6-ling-and-models-on-demand.md`](../dev/handoffs/2026-12-25-p6-ling-and-models-on-demand.md) | 交接 2026-12-25：Ling 接入完成，服务按请求换模型 | `accepted` | 提交清单与代码位置、怎么用、验证快照、踩过的坑（冒名回答、溢出错误、写坏的调用、换模型后的内存）、代理任务结论、下一步。 |
| [`../dev/handoffs/2026-12-24-p5-merged-mellum-needs-idle-machine.md`](../dev/handoffs/2026-12-24-p5-merged-mellum-needs-idle-machine.md) | 交接 2026-12-24：P5 合并；日常使用时 Mellum 启动不了 | `accepted` | Mellum 需要 8.14 GiB，日常状态只能腾出 5.9–6.4 GiB；之前的测试为什么没有发现；对验收和选模型的影响。|
| [`../dev/handoffs/2026-12-24-p5-mellum-on-both-units.md`](../dev/handoffs/2026-12-24-p5-mellum-on-both-units.md) | 交接 2026-12-24：P5 的 Mellum 跑通并优化完一轮 | `accepted` | Mellum2.1 Instruct 与 Thinking 在 16 GB 上用 GPU + ANE 跑并接入 pi；提交清单、速度与剩余空间、代码位置、验证快照、注意事项、踩过的坑（系统、评测、pi、操作）；P5 剩余两项测试、P6（Ling）的起点。|
| [`../dev/handoffs/2026-12-23-p4-complete.md`](../dev/handoffs/2026-12-23-p4-complete.md) | 交接 2026-12-23：P4 完成，从 P5 开始 | `accepted` | P4 各部分的结果与代码位置、验证快照、ANE 图 / 评测 / 磁盘的注意事项、P5 起点与遗留项；写作时改动未提交。 |
| [`../dev/handoffs/2026-12-22-macos27-core-ai-and-eval.md`](../dev/handoffs/2026-12-22-macos27-core-ai-and-eval.md) | 交接 2026-12-22：macOS 27、Core AI 与 P4 起点 | `accepted` | 升级 macOS 27 后的检查单和对照数据；Core AI 后端的接口、做法和要先回答的问题；已确认的 P4 顺序（先做评测）。 |
| [`../dev/handoffs/2026-12-22-p3-complete.md`](../dev/handoffs/2026-12-22-p3-complete.md) | 交接 2026-12-22：P3 完成，从 P4 开始 | `accepted` | GPU + ANE 切分 prefill 的结果与代码位置、NaN 与死锁的修复、验证快照、ANE 图 / 缓存 / golden 的注意事项、P4 起点与遗留项。 |
| [`../dev/handoffs/2026-12-22-p2-merged-start-p3.md`](../dev/handoffs/2026-12-22-p2-merged-start-p3.md) | 交接 2026-12-22：P2 已合并，从 P3 开始 | `accepted` | P2 与整理已快进合并进 main 并推送；gguf-f32 缓存已删；P3 的起点、建议顺序、约束与遗留项。 |
| [`../dev/handoffs/2026-12-22-repo-cleanup-and-portability.md`](../dev/handoffs/2026-12-22-repo-cleanup-and-portability.md) | 交接 2026-12-22：仓库整理与可移植性 | `accepted` | 删冗余内核与死代码、分层检查、共用夹具、扩展点统一成表、tune-gpu、ADR-009 设计；性能与 P2 基线持平，压测 5/5；下一步 P3。 |
| [`../dev/handoffs/2026-12-22-p2-complete.md`](../dev/handoffs/2026-12-22-p2-complete.md) | 交接 2026-12-22：P2 完成 | `accepted` | 性能门槛与五个防卡死场景全部通过；压测发现并修复的 3 个缺陷；分支未推送未合并；下一步 P3，待确认事项。 |
| [`../dev/handoffs/2026-12-22-p2-memory-safety-and-baseline-complete.md`](../dev/handoffs/2026-12-22-p2-memory-safety-and-baseline-complete.md) | 交接 2026-12-22：ADR-007 M0–M6 与 P1 基线完成，准备 P2.4 | `accepted` | ADR-007 M1–M6 实现与 5/5 实机压测验收（含 3 个实测 bug 修复）、0.6B/1.7B/4B P1 基线汇总（已落盘）、57/57 C++ + 52/52 Rust 验证快照、P2.4 下一步与拆分提交建议。 |
| [`../dev/handoffs/2026-12-10-p2-memory-safety-in-progress.md`](../dev/handoffs/2026-12-10-p2-memory-safety-in-progress.md) | 交接 2026-12-10：P2.0–P2.2 完成，ADR-007 做到 M1 中途 | `accepted` | B / A′ / bench / 1.7B 的位置索引与验证结果；整机卡死事件的证据与 ADR-007；M0 已完成，M1 代码未编译及其待办；M2–M6 顺序；全部改动未提交。 |
| [`../dev/handoffs/2026-12-10-p1-complete.md`](../dev/handoffs/2026-12-10-p1-complete.md) | 交接 2026-12-10：P1 完成 | `accepted` | P1 位置索引、实测速度（长上下文解码掉速、prefill 慢的原因）、已知局限、P2 建议顺序（先按 ADR-005 拆前向接缝，再做性能）。 |
| [`../dev/handoffs/2026-12-07-p0-complete.md`](../dev/handoffs/2026-12-07-p0-complete.md) | 交接 2026-12-07：P0 完成 | `accepted` | 仓库与环境状态、已完成内容索引、M2 Pro roofline 关键数据、已知局限（roofline 分析模型未实现）、下一步待决（P1 或先做 RooflineModel）。 |
| [`../dev/development-conventions.md`](../dev/development-conventions.md) | 开发规范 | `accepted` | 目录归属、持久/临时文件生命周期、命名、C++/Rust/Metal/Python 代码规范、文档、测试与 agent 约束。 |
| [`../specs/sdx-format.md`](../specs/sdx-format.md) | `.sdx` 权重格式 v1 | `accepted` | 16 字节前导 + JSON 头 + 64 KiB 对齐数据区；JSON 头字段、张量条目、dtype（f32/f16/q8_0/q4_k/q6_k）平面排布与读取校验；`source.file` 与 GGUF 来源 dtype（ADR-002）、类型不同的融合张量按行分段；C++ 读 / Rust 写已实现。 |
| [`../specs/ane-artifacts.md`](../specs/ane-artifacts.md) | ANE 图与校准结果的磁盘格式 | `accepted` | 目录布局、描述符字段 `neural_engine`、图的输入输出约定、占用的内存、校准记录；由 `scripts/dev ane-calibrate` 生成，引擎只读。 |
| [`../specs/schedule.md`](../specs/schedule.md) | 调度描述符格式 v1 | `draft` | 每个「模型 × 量化 × 芯片」一份 `<文件名>.schedule.json`：GPU 怎样干活、ANE 分走什么，各由一个工具写。GPU 内核怎样派发，每个模块一节；由 `scripts/dev tune-gpu` 生成，引擎加载时读一次；缺了、旧了、坏了都退回默认值（ADR-024）。 |
| [`../specs/c-abi.md`](../specs/c-abi.md) | C ABI | `accepted` | 唯一跨语言边界：规则、线程与版本规则、P0 函数、P1 签名（模型/会话/采样/调控/统计，P1.3–1.5 已实现）与当前实现限制。 |
| [`../specs/arch-descriptor.md`](../specs/arch-descriptor.md) | ArchDescriptor | `accepted` | 模型结构描述符 v1：字段、kind 登记表、规范张量名（含行分段 `.part<k>`）、校验规则（含当前内核限制）、Qwen3-0.6B 示例。 |
| [`../brand/README.md`](../brand/README.md) | 标志 | `accepted` | 两套标志：LU Step（当前使用）和 Fusion（备选）；文件用途、颜色与尺寸规格、使用规则 |
