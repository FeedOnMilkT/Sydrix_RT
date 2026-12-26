---
title: "Sydrix_RT 正式开发计划"
slug: "development-plan"
source: "local"
status: "accepted"
updated: "2026-12-23"
tags: [plan, architecture, baseRT, heterogeneous, ane, roofline, resource-profile, rust, cpp20, pi-agent, roadmap]
summary: "以 BaseRT 为蓝本、面向 CPU+GPU+ANE 极致异构计算的 C++20 推理后端 + Rust 前端：整体架构、异构放置设计、双资源档位、模型解耦、P0–P7 里程碑与验收标准。"
---

# Sydrix_RT 正式开发计划

> 状态：**accepted**（2026-12-07 确认）。核心决策汇总见 [`adr-001-initial-architecture-baseline.md`](../kb/decisions/adr-001-initial-architecture-baseline.md)，以后的变更各写一条新 ADR。
> 配套规范：[`development-conventions.md`](development-conventions.md)。
> 依据：知识库三篇原始文档（[技术栈与 Golden 蓝本](../kb/docs/metal-tech-stack-and-golden-reference.md)、[候选模型选型](../kb/docs/candidate-models-selection-guide.md)、[论文索引](../kb/docs/official-docs-and-papers-index.md)），以及论文笔记 [`basert-papers.md`](../kb/thesis/notes/basert-papers.md)、[`heterogeneous-papers.md`](../kb/thesis/notes/heterogeneous-papers.md)。

---

## 1. 目标与范围

### 1.1 一句话目标

在 Apple M2 Pro（16 GB 统一内存，200 GB/s）上，以 BaseRT 为蓝本，构建 **C++20 后端 + Rust 前端** 的本地推理引擎，**同时调度 CPU、GPU、ANE 做极致异构计算**。对外提供 OpenAI 兼容接口供 **pi coding agent** 调用；支持 **整机（dedicated）/ 日常（companion）两种资源档位**；**换模型不改引擎主干**。

### 1.2 范围内

- 单机、单用户、以单会话为主的推理（pi agent 场景）。
- 文本生成全链路：Prefill、Decode、采样、工具调用、结构化输出约束。
- **三个计算单元的一等支持**：GPU（Metal）、ANE（Core ML）、CPU（Accelerate/NEON/AMX），以及基于 roofline 和离线 profiling 的算子放置。
- 模型：Qwen3 小模型系列、Mellum2.1-12B-A2.5B、Ling-3.0-tiny、Qwen3.5-4B、Nemotron-3-Nano-4B，逐步接入。Qwen3 从 P5 起只留作正确性的回归测试（用户 2026-12-23 决定）；性能工作先针对 Mellum 和备选的 MoE，Qwen3.5、Nemotron 排在 Ling 之后（用户 2026-12-24 决定）。选模型看总参数：日常状态下权重、KV 和缓冲合计不宜超过约 4.9 GiB（推算，见[交接](handoffs/2026-12-24-p5-merged-mellum-needs-idle-machine.md)）。
- 自有权重格式 `.sdx`、Rust 转换工具；ANE 子图由离线 Python 工具编译。
- 资源档位与资源调控器。

### 1.3 范围外

- 多用户连续批处理、张量并行、多设备。
- CUDA / Vulkan / ROCm 后端。
- 训练和微调；LoRA 热加载以后再议。
- GUI。「Rust 前端」指服务端、CLI 和 FFI 层。
- ANE 私有 API（`_ANEClient` 等）。只用 Core ML 公开接口。

---

## 2. 蓝本与参考：各自学什么

### 2.1 BaseRT（主蓝本）

BaseRT 只开源了**格式规范、Rust CLI、C API 头文件和语言绑定**（Apache-2.0），**推理引擎本体闭源**。所以我们学它的设计原则和接口形态，内核自己写，参考 llama.cpp、MLX 和 llm.c。

| BaseRT 设计点 | Sydrix_RT 对应做法 |
| :--- | :--- |
| C++ 运行时直接调 Metal，不经过中间框架 | `engine/` 的 GPU 路径只依赖 metal-cpp |
| 稳定的 C API，多语言绑定 | `engine/include/sydrix/sydrix.h` 是**唯一**跨语言边界 |
| 架构描述符：引擎**从不按模型名分支** | `.sdx` 头部内嵌 ArchDescriptor，Block Registry 组装执行计划（§4） |
| 零分配解码循环 | StatePool 加载期一次性分配，热路径零分配，有测试守护 |
| 每种量化格式各一个 GEMV（M=1）和 GEMM（M>1）内核，反量化在寄存器内完成 | `shaders/gemv/`、`shaders/gemm/` 按格式分文件 |
| 按芯片自适应的内核参数 | 每个模型、每款芯片一份[调度描述符](../specs/schedule.md) |
| 分块 Prefill、FlashAttention 式注意力、多 token 摊薄同步 | P2 实现 |
| `.base` 格式：JSON 头 + 64 KiB 对齐，转换期完成融合和重排 | 自有 `.sdx`，结构参考 `.base` v1 |
| Rust CLI，新架构只需加一个映射文件 | `crates/sydrix-convert/src/arch/<family>.rs` |

BaseRT 自己承认的短板，正好是我们要用其他论文补的：**Prefill 落后于借助 ANE 的 uzu**；**只用 GPU，不用 ANE**；**没有投机解码**；**完全不涉及资源限制**。

### 2.2 异构计算参考（详见 [`heterogeneous-papers.md`](../kb/thesis/notes/heterogeneous-papers.md)）

| 论文 | 平台 | 拿来做什么 |
| :--- | :--- | :--- |
| **NPUMoE**（arXiv:2604.18788） | M2 Max / M2 Ultra | ANE 跑 MoE：**离线校准**统计路由 → 专家**静态容量分级**固定形状；**分组专家执行**减少图数量；**热专家常驻 ANE**。注意力和专家 FFN 放 ANE，norm、路由、scatter/gather 放 CPU |
| **HeteroMosaic**（arXiv:2607.12839，MICRO 2026） | AMD Ryzen AI 三款 | **扩展 roofline（Gables 多加速器模型，含共享带宽上限）** 作为放置的解析目标；GEMM 沿 M/K/N **按比例切分**到多个单元；因果并行 micro-batch 让 Prefill 分块互相重叠；**trace 引导的离线搜索**（只接受实测更快的改动） |
| **HELIX**（arXiv:2611.06513） | H100/B200 + 模拟器 | 基于逐算子 profiling 代价表，在**算子 DAG 上做 DP 搜索**来放置算子，内存占用用 Pareto 剪枝；同一后端的连续算子合并成子图 |
| PhaseGate / EdgePace / CORE | M2 Pro 等 | 统一内存下的带宽竞争、阶段感知调度、调频，用于资源档位（§6） |

> 需要注意：这三篇的结论都**不是在 M2 Pro 上测的**。HeteroMosaic 的收益主要在 Prefill，Decode 基本持平甚至略差；NPUMoE 只做了 Prefill，padding 浪费约 32–37%。所以我们的策略是**先在本机测 roofline，再按数据决定放置**，不预设结论。

---

## 3. 总体架构

```
┌──────────────┐   HTTP + SSE (OpenAI /v1/chat/completions)
│  pi agent    │ ─────────────────────────────────────────┐
└──────────────┘                                          ▼
┌──────────────────────────── Rust 前端 (crates/) ───────────────────────────┐
│ sydrix-server : axum/tokio，OpenAI 兼容接口，请求串行化，前缀缓存匹配         │
│ sydrix-chat   : HF tokenizers、chat template (minijinja)、各家族工具调用解析器 │
│ sydrix-guide  : 结构化约束（JSON Schema / 语法 → 检查 token、算 mask）        │
│ sydrix-cli    : sydrix serve | run | bench | convert | calibrate | profile    │
│ sydrix-convert: HF 上的量化 GGUF → .sdx（融合、重排，量化无损保留）          │
│ sydrix-format : .sdx 读写、dtype 表、模型库路径（转换器 / 服务 / CLI 共用）   │
│ sydrix / sydrix-sys : C ABI 的安全封装 / 手写 FFI                            │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ C ABI：engine/include/sydrix/sydrix.h（唯一边界）
┌───────────────────────────── C++20 后端 (engine/) ─────────────────────────┐
│ format/   : .sdx mmap → 统一内存 buffer（GPU NoCopy / ANE IOSurface 视图）  │
│ core/     : ArchDescriptor、TensorDesc、Status/Result、日志                 │
│ blocks/   : BlockRegistry —— attention / linear_attn / ssm / ffn / moe / mtp│
│ hetero/   : RooflineModel、CostTable、Planner（放置搜索）、PlacementPlan     │
│ runtime/  : StatePool、ExecutionPlan、Scheduler（跨单元依赖与同步）、        │
│             ResourceGovernor；每个模型的调度描述符（ADR-024）               │
│ backends/                                                                  │
│   metal/  : Device、PipelineCache、CommandBuffer 编码                       │
│   ane/    : Core ML 子图加载与执行（Objective-C++，唯一允许 .mm 的地方）     │
│   cpu/    : Accelerate（BLAS/BNNS → AMX）、NEON；路由、小算子、冷专家       │
│ sampling/ : GPU 端采样 + 外部 token mask                                    │
│ shaders/  : gemv/ gemm/ attention/ norm/ rope/ moe/ ssm/ linear_attn/ ...   │
└────────────────────────────────────────────────────────────────────────────┘
        离线工具：tools/ane/（coremltools 生成 ANE 子图）、tools/bench/roofline/
```

### 3.1 前后端职责

- **C++ 后端只做「张量进，token 出」**：加载、放置、前向、KV/状态管理、采样、资源调控。它不知道 chat template、工具调用或 HTTP。
- **Rust 前端负责所有「文本世界」的事**：分词、模板、工具调用解析、约束规则、协议、配置、模型管理。
- **约束解码**：前端检查每个采出的 token；不合格就拒收，再给出允许的 token 位图，后端用它重抽一个（[ADR-022](../kb/decisions/adr-022-constrained-tool-calls.md)）。

### 3.2 C ABI 概要（已在 P0 定稿，以 [`c-abi.md`](../specs/c-abi.md) 为准）

```c
sdx_status sdx_runtime_create(const sdx_runtime_config*, sdx_runtime**);   // 资源档位、可用计算单元
sdx_status sdx_model_load(sdx_runtime*, const char* sdx_path, const sdx_load_options*, sdx_model**);
sdx_status sdx_model_info_get(const sdx_model*, sdx_model_info*);
sdx_status sdx_session_create(sdx_model*, const sdx_session_options*, sdx_session**);
sdx_status sdx_session_prefill(sdx_session*, const int32_t* tokens, size_t n);
sdx_status sdx_session_decode(sdx_session*, const sdx_sampling*, const uint32_t* allowed_mask,
                              size_t mask_words, int32_t* out_token);   // 每次一个 token
sdx_status sdx_session_truncate(sdx_session*, size_t keep_tokens);         // 前缀缓存复用
sdx_status sdx_runtime_set_pacing(sdx_runtime*, const sdx_pacing*);
sdx_status sdx_runtime_stats(const sdx_runtime*, sdx_stats*, int reset);   // 各单元占用、吞吐
const char* sdx_last_error(void);
```

不抛异常、不暴露 C++ 类型、句柄不透明、结构体带 `struct_size` 字段。

### 3.3 pi agent 接入

- 启动服务：`sydrix serve`，默认在 `127.0.0.1:8765`。**在 pi 里选哪个模型，它就加载哪个**；同一时间只留一个，换的时候先答完手上的请求，再释放旧的、加载新的（Ling 约 1 秒，Mellum 约 9 秒）。5 分钟没有请求就释放内存，下次用到再加载（`--unload-after <分钟>`，0 为不释放）；装了下面的 `sydrix-presence.ts`，关掉最后一个 pi 约 3 秒后就释放。理由见 [ADR-021](../kb/decisions/adr-021-models-on-demand.md)。
- 只用一个模型时也可以写 `sydrix serve <model>`，能另配 `--quant` 和 `--ctx`。这时请求别的模型返回 404 `model_not_found`，并说明正在运行的是哪个，不会用现有的模型冒名回答。
- 把 `configs/pi/models.json` 复制为 `~/.pi/agent/models.json`（已有文件时合并 `providers.sydrix`），把 `configs/pi/settings.json` 合并进 `~/.pi/agent/settings.json`，然后 `pi --model sydrix/qwen3-4b`。后者给每个模型设压缩阈值：pi 默认在剩余不到 16384 token 时压缩历史，窗口本来就只有 16K 的模型会每一轮都压缩。规则是 `reserveTokens` = `maxTokens` + 512（总能放下一条完整回复），`keepRecentTokens` 要给系统提示、摘要和后续工作留出至少 3500；`tools/eval/test_pi_settings.py` 检查每个模型都配了，且窗口与模型卡一致。工具输出一下子超出窗口时，服务端在开始流式输出之前就返回 400 和 `context_length_exceeded`，pi 1.9 会压缩后重试一次。报错必须在流开始之前给出：流里的错误，pi 只拿到文字；所以文字也写成它认得的 `prompt is too long`（用真正的 pi 1.9 连模拟服务端验证过，2026-12-24；同一天用 Ling 32K 验证了到达压缩线时的自动压缩，压缩后对话接着进行）。
- 把 `configs/pi/extensions/` 里的两个文件复制到 `~/.pi/agent/extensions/`：
  - `sydrix-presence.ts`：pi 开着时与服务端保持一条连接，断开就说明 pi 不在了。
  - `sydrix-tool-output.ts`：pi 允许一次工具输出占 50 KB，约 15000 token，16K 的窗口一条就满，而压缩总是保留最后一次调用的结果，救不回来。所以把单次结果限制在窗口的四分之一，只影响 `sydrix` 的模型。
- 上下文用模型卡的值，与 `configs/pi/models.json` 的 `contextWindow` 一致（有测试检查）：Ling 和 Mellum Thinking 32K，其余 16K。Ling 每个位置只占 6.8 KiB，32K 比 16K 多 0.11 GiB；Thinking 的思考内容占上下文，所以也给 32K。**内存紧时会自动缩短**，这时比 pi 以为的短：服务端会打印 `note     memory is short`，超出时的报错也写明原因，pi 收到后压缩并重试。
- **Mellum 几乎占满 16 GB**：系统要能腾出 8.14 GiB（16K 上下文、纯 GPU）。不够时，`serve` 和 `run` 会先让系统压缩闲置程序的内存，最多 3.5 GiB，约 7 秒，仍不够才拒绝（[ADR-007](../kb/decisions/adr-007-memory-ledger-and-awareness.md) ②，模型卡的 `squeeze_mib`）。先用 `sydrix mem <model> --ctx <n>` 查看。运行时不要再开大程序。同一时间只能开一个 Mellum。
- 模板里的 `compat` 是实测确定的：`thinkingFormat: "qwen-chat-template"`（思考开关走 `chat_template_kwargs.enable_thinking`）、不用 `developer` 角色、`max_tokens` 字段。
- 服务端已实现（`crates/sydrix-server/src/api.rs`）：SSE 流式输出、`tools` / `tool_calls`、`finish_reason`、`stream_options.include_usage`（`prompt_tokens_details.cached_tokens` = 前缀复用的 token 数）、思考内容放在 `reasoning_content`。
- 模型写坏的工具调用（`crates/sydrix-chat/src/formats/qwen3.rs`），两种都在 Mellum Thinking 上见过：
  - 调用已闭合、但 JSON 不合法：仍作为 `tool_calls` 发出，`arguments` 是模型的原文。由客户端校验并让模型重写（OpenAI 的约定；pi 会这样做，不会执行）。当成正文的话，pi 会以为模型说完了。
  - 没有写 `</think>`，就在思考里以完整的调用结束：算作调用。后面还有别的文字的，仍是思考内容。
  - 被 token 上限截断的调用一律当正文，免得执行半截命令。
  - pi 会在之后的每次请求里带着这个写坏的调用。有的模板接受文字形式的参数，有的（Ling）会渲染失败；失败时把文字作为唯一参数再渲染一次（`crates/sydrix-chat/src/template.rs`）。
- **前缀 KV 复用是第一优先级**：pi 每轮重发整段历史（arXiv:2610.31479 在 M2 Pro 上测得多轮加速 33%–57%）。这也意味着 pi 场景的 **Prefill 占比高**，正是异构计算最能发挥作用的阶段。

---

## 4. 模型解耦设计（换模型不动主干）

### 4.1 三层解耦

1. **拓扑描述 → `.sdx` 自描述**：转换器把 HF `config.json` 翻译成规范化的 ArchDescriptor 写进头部。引擎只读描述符。
2. **算子组合 → BlockRegistry**：每种 `kind` 对应一个 Block 实现，提供：
   - `footprint()` 和 `scratch_bytes(rows)`：需要多少 KV、循环状态、临时缓冲 → StatePool 分配（状态的布局见 `runtime/state_layout`，临时缓冲的见 `blocks/regions.hpp`）；
   - `ops()`：把 Block 展开成标准算子序列（GEMM、attention、norm……），交给异构 Planner 决定放在哪个单元（§5）；
   - `validate()`：不支持的参数组合在加载期就报错。
3. **文本协议 → `sydrix-chat` 家族适配器**：优先使用模型自带的 Jinja 模板；工具调用解析器按 `chat_format` 选择。

**放置与模型无关**：Planner 只看算子类型、形状和代价表，不看模型名。换模型后只需重新跑一次离线校准（§5.3），不改代码。

### 4.2 ArchDescriptor 简化示例（已在 P0 定稿，完整字段见 [`arch-descriptor.md`](../specs/arch-descriptor.md) §7）

```json
{
  "arch_version": 1,
  "vocab_size": 151936, "hidden": 1024, "tie_embeddings": true,
  "norm": {"kind": "rmsnorm", "eps": 1e-6},
  "rope": {"kind": "neox", "theta": 1000000, "scaling": null},
  "layers": [
    {"mixer": {"kind": "gqa", "n_heads": 16, "n_kv_heads": 8, "head_dim": 128, "qk_norm": true},
     "ffn":   {"kind": "dense_swiglu", "intermediate": 3072}}
  ],
  "heads": {"lm_head": "tied", "mtp": null}
}
```

### 4.3 新增一个模型的标准流程

| 步骤 | 位置 | 已有算子的模型 | 需要新算子的模型 |
| :--- | :--- | :--- | :--- |
| 1. 权重名映射 + 描述符生成 | `crates/sydrix-convert/src/arch/<family>.rs` | ✅ | ✅ |
| 2. 模型卡 | 模型目录里的 `card.toml`（不必重新编译），或内置的默认值 `configs/models/<id>.toml` | ✅ | ✅ |
| 3. chat/tool 解析器 | `crates/sydrix-chat/src/formats/` | 通常复用 | 视情况而定 |
| 4. 新 Block 和各单元的实现（至少 GPU；ANE/CPU 可后补） | `engine/src/blocks/`、`engine/shaders/`、`engine/src/backends/*/` | — | ✅ |
| 5. 离线校准：生成代价表 + ANE 子图 | `sydrix calibrate <model>` → `$SYDRIX_HOME/calib/` | ✅ | ✅ |
| 6. Golden 对拍 | `tools/golden/` + `tests/golden/` | ✅ | ✅ |
| 7. 基准测试报告 | `docs/kb/decisions/bench-<model>.md` | ✅ | ✅ |

**验收线**：只需要第 1–3、5 步就能接入的模型，`engine/` **零改动**。

---

## 5. 异构计算设计

### 5.1 M2 Pro 上的基本事实

- 三个单元**共用一条 200 GB/s 的 LPDDR5 总线**，内存是统一的，数据「搬运」可以做到零拷贝，但**跨单元同步有固定开销**，Core ML 调用本身也有调度开销。
- **Prefill 是算力瓶颈**：把 GEMM 切给 GPU + ANE（+ CPU AMX）并行算，收益最大。这是 HeteroMosaic 和 uzu 的主要收益来源。
- **Decode 是带宽瓶颈**：多个单元同时读权重，抢的是同一条总线，切分收益有限（HeteroMosaic 的 Decode 基本持平）。Decode 的异构价值主要在于**把一部分工作从 GPU 挪走**（companion 档位）和**降低功耗**，而不是提速。
- ANE 只能通过 **Core ML** 使用：静态形状（或枚举形状）、FP16（INT8 权重）、图需要离线编译、动态 MoE 路由和静态图冲突。这些都用 NPUMoE 的离线校准思路解决（§5.3）。

### 5.2 roofline 驱动的放置

1. **本机 roofline 实测**（P0）：分别测 CPU（NEON、Accelerate/AMX）、GPU、ANE 在 M2 Pro 上的峰值算力和可达带宽，以及**多个单元同时运行时的共享带宽上限**（按 Gables 模型：各单元带宽之和 ≤ 总线带宽）。结果写成 `bench-roofline-m2pro.md`，作为 `RooflineModel` 的参数。
2. **代价表**（每个模型离线校准一次）：对每个「算子 × 形状桶 × 单元」实测耗时（HELIX 的 profiling 思路），roofline 只用来估算没测到的组合并给搜索剪枝。
3. **Planner 搜索**（P3 只选一个 FFN 切分比例：离线用 roofline 模型预测、引擎实测修正；下面的 DP 搜索推迟到 P5 / P6，见 [ADR-010](../kb/decisions/adr-010-p3-ane-prefill-split.md)）：
   - 粒度：算子级放置（HELIX）+ GEMM 沿 M/N 维按比例切分（HeteroMosaic）。
   - 算法：在层内算子 DAG 上做 DP，代价包括计算时间、跨单元同步开销、共享带宽约束，内存占用用 Pareto 剪枝。之后可选做 **trace 引导的局部搜索**：只接受在本机实测更快的改动。
   - 目标函数随档位不同（§6）：dedicated 追求**最小延迟**；companion 在满足延迟上限的前提下**最小化 GPU 占用和功耗**。
   - 输出 `PlacementPlan`，和 ExecutionPlan 一起在加载期固定下来，运行期不做搜索。
4. **调度执行**：Scheduler 按 PlacementPlan 发射各单元的任务。Metal 用 `MTLSharedEvent` 做依赖；Core ML 调用放在专门的 ANE 线程里，合并请求（HeteroMosaic 的 NPU 管理线程思路）；Prefill 分块之间做**因果流水**，让 GPU 算第 i 块时 ANE 算第 i+1 块的部分算子。

### 5.3 ANE 子系统（NPUMoE 思路）

- **形状固定**：Prefill 分块大小取一组固定的桶（如 64/128/256/512）；Linear 改写成 1×1 Conv2d；FP16 激活，INT8 权重。所有子图由 `tools/ane/` 用 coremltools **离线生成和编译**，缓存到 `$SYDRIX_HOME/calib/<chip>/<model>/ane/`。
- **MoE 离线校准**：在校准语料上跑一遍，记录每层专家的路由频次 → 给专家分配**静态容量等级**（容量约为 `r·B/E`），把多个专家**打包成分组 FFN 图**，**热专家常驻 ANE**。
- **溢出处理比 NPUMoE 更好**：NPUMoE 的路由在 Core ML 图外，超出容量的 token 只能被剪掉（损失约 10–20% token）或补零。我们的路由在 Core ML 图外由 CPU/GPU 完成，**超出容量的 token 交给 GPU 的 Indexed GEMV 路径**，不丢 token。冷专家也走 GPU 路径（NPUMoE 是回退到 CPU）。
- **Decode 阶段**：先实测 ANE 处理 M=1 的效率，再决定 companion 档位里哪些算子交给 ANE。

### 5.4 CPU 的角色

- Rust 侧：分词、工具调用的格式检查（和 GPU Decode 重叠执行；mask 只在拒收时才算，[ADR-022](../kb/decisions/adr-022-constrained-tool-calls.md)）。
- C++ 侧：MoE 路由和 scatter/gather（给 ANE 路径用）、SSM 的 fp32 小状态运算（BaseRT 也把 SSM_A 放在 CPU）、companion 档位下的冷专家，以及 Accelerate（AMX）能赢的小矩阵。
- PhaseGate 的结论：CPU 侧的内存密集任务会拖慢 GPU Decode。所以 CPU 任务要避开 Decode 的关键窗口，由 Scheduler 统一排期。

---

## 6. 资源档位与资源调控器

### 6.1 原则

16 GB 的 M2 Pro 上，日常使用时**最稀缺的是内存容量和内存带宽**，其次才是 GPU 时间片。异构计算让我们多了一个调节维度：**companion 档位里尽量把工作放到 ANE（和少量 CPU），给前台应用留出 GPU**。但 ANE 也吃总线带宽，所以带宽占空比节流仍然是必需的。这正是你设想的「ANE 跑满、CPU/GPU 留余量」，再加上带宽约束。

### 6.2 两个档位

> 下表是最初的设想。**实际取值和取舍见 [ADR-012](../kb/decisions/adr-012-resource-profiles.md)（2026-12-23）**：数字集中在 `resource_policy()`，按本机内存缩放，没有配置文件；companion 的 GPU 占空比为 40%；QoS、Q8 KV 和把 decode 算子放到 ANE 都没有做，理由在 ADR 里。

| 维度 | `dedicated`（整机） | `companion`（日常） |
| :--- | :--- | :--- |
| 设计意图 | 机器只跑推理，追求最高吞吐和最长上下文 | 给 IDE、浏览器等前台应用留余量，体感不卡 |
| Planner 目标 | 最小延迟：GPU + ANE + CPU AMX 全部参与 | 在延迟上限内**最小化 GPU 占用**：ANE 优先，GPU 补位，CPU 只用少量线程 |
| ANE | Prefill 与 GPU 并行切分 | **尽量满载**：Prefill 和适合的 Decode 算子优先放 ANE |
| GPU | 满载 | 设占用上限：单个 CommandBuffer 时长上限约几 ms，避免挤占 WindowServer 渲染 |
| CPU | 线程不限，QoS 为 user-initiated | 最少线程，QoS 为 utility；避开 Decode 关键窗口 |
| 内存预算 | 约 `recommendedMaxWorkingSetSize` 的 90%，可选 mlock；文档提示用户可自行调整 `iogpu.wired_limit_mb`（需 sudo，引擎不代办） | 默认 **≈ 7 GB**（可配置），超预算拒绝加载并给出建议 |
| 默认模型 | Mellum2.1-12B（Q4 约 8 GB）等大模型 | Qwen3-4B / Ling-3.0-tiny / Nemotron-Nano-4B 这类 ≤ 5 GB 的模型 |
| KV / 状态 | FP16 KV，大上下文 | KV 用 Q8，上下文上限更低 |
| 带宽节流 | 不节流 | token 速率上限或占空比；检测到前台压力时主动让出（EdgePace 思路） |
| 内存压力 | 记录告警 | 监听 `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`：先缩 KV，再暂停，最后卸载 |
| 空闲 | 常驻 | 空闲 N 分钟后释放 KV 和 scratch，权重页交给系统回收 |

- **加载时固定**：内存预算、KV 精度、最大上下文、PlacementPlan（每个档位一份，切换档位需要重新加载）。
- **运行时可调**：节流、分块大小、线程数（`sdx_runtime_set_pacing`、服务端 `/sydrix/v1/profile`）。
- 验收方法：companion 档位下同时运行固定的前台基准负载，对比推理开启前后前台负载的退化率，以及 GPU 占用率。

---

## 7. 分阶段里程碑

每个阶段都有**退出标准**，不满足就不进入下一阶段。

### P0 工程基建 + 本机 roofline ✅（2026-12-07 完成，结论见 [`bench-roofline-m2pro.md`](../kb/decisions/bench-roofline-m2pro.md)）

- 目录骨架、CMake + Cargo 工作区、`scripts/dev` 统一入口、uv 管理的 Python 工具环境、git + GitHub 私有仓库。
- vendor metal-cpp；构建期把 `.metal` 编译成 `sydrix.metallib`。
- 定稿规范：`docs/specs/c-abi.md`、`sdx-format.md`、`arch-descriptor.md`。
- **roofline 微基准**：`tools/bench/roofline/` 测 CPU/GPU/ANE 的峰值算力、可达带宽、共享带宽上限和跨单元同步开销。结果写成机器可读的 `$SYDRIX_HOME/calib/<chip-id>/roofline.json`（不写死芯片常数，为 §10.1 的通用化留口子），结论写成 `docs/kb/decisions/bench-roofline-m2pro.md`。
- **退出标准**：`scripts/dev build && scripts/dev test` 通过；Rust 能调用 C ABI；`.sdx` 头部能写入并读回；roofline 报告完成。

### P1 稠密模型闭环：Qwen3-0.6B（GPU 单单元）✅（2026-12-10 完成）

- 转换器：HF 上的量化 GGUF → `.sdx`（`q8_0`、`q4_k`、`q6_k`，无损保留源量化，见 [ADR-002](../kb/decisions/adr-002-gguf-input-lossless-quant.md)；只接入量化模型，见 [ADR-004](../kb/decisions/adr-004-quantized-models-only.md)）。
- 内核：embedding、RMSNorm、RoPE、GEMV（f16 / q8_0 / q4_k / q6_k）、decode attention（GQA + QK-norm）、SwiGLU。采样在 P1 走 CPU（直接读共享内存），GPU 采样移到 P2。
- StatePool + ExecutionPlan，**零分配解码**。
- Rust：tokenizer、Qwen3 模板、工具调用解析、OpenAI 兼容 SSE 服务；**pi 完成一次带工具调用的对话**。约束解码（`sydrix-guide`）推迟到需要时再做：P6 的评测里小模型常写坏工具调用，已于 2026-12-25 加上（[ADR-022](../kb/decisions/adr-022-constrained-tool-calls.md)）。
- 实测（2026-12-10）：pi + Qwen3-4B Q4_K_M 两轮会话、两次工具调用（读文件、追加一行）结果正确，每轮只重算 25–53 个新 token。长上下文解码偏慢（4B 在 1.4K 上下文 7 tok/s、prefill 66 tok/s），由 P2 解决。
- **退出标准**：Qwen3-0.6B 的 Q8_0 与 Q4_K_M 与同一份 GGUF 解量化后的 HF 参考对拍：逐层余弦相似度 ≥ 0.999，top-1 一致率 ≥ 99%；Qwen3-4B 的 Q8_0 与 Q4_K_M 通过固定问题冒烟测试（验证分档见 [ADR-003](../kb/decisions/adr-003-validation-tiers.md)）；pi 端到端多轮对话加至少一次工具调用。

### P2 GPU 性能对标（已完成 2026-12-22，范围与决定见 [ADR-006](../kb/decisions/adr-006-p2-scope-and-decisions.md)）

> 验收：[bench-p2-gpu-m2pro](../kb/decisions/bench-p2-gpu-m2pro.md)，门槛全部通过；MLX 对照按用户决定取消（2026-12-22）。下面是当时的计划，实际做法见 [ADR-008](../kb/decisions/adr-008-p2-gpu-kernels.md)。

- **P2.0 前置**：论文 / 实现笔记（FlashAttention-2 + Flash-Decoding、llama.cpp Metal 内核、MLX Metal 内核、arXiv:2610.31479）；对照环境（llama.cpp 按固定 release 源码构建到 `$SYDRIX_HOME/tools/`，mlx-lm 进 `tools/` 环境）；补 Qwen3-1.7B 的 q4_k_m（不上 8B dense，见 ADR-006）。
- **P2.1 B**：按 [ADR-005](../kb/decisions/adr-005-structure-consolidation.md) 把 `GpuForward::run()` 拆成 `MetalOps` 算子层 + 按 kind 创建的 `MixerBlock` / `FfnBlock`，`run()` 只剩层循环；建最小 ChipProfile（线程组大小等不再写死）；数值逐位不变。
- **P2.2 A′**：测试侧 dtype codec 表、Rust 侧单表、删除 `q8g128` / `q4g64`、跨语言端到端加载测试。
- **P2.3 基准**：`sydrix bench`（pp128–pp2048、tg128，上下文深度 0 / 1K / 4K，有效带宽）与 `scripts/dev bench`（同机对照 llama-bench、mlx-lm）；先在 P1 代码上测基线。
- **P2.M 防卡死**（先于 P2.4，见 [ADR-007](../kb/decisions/adr-007-memory-ledger-and-awareness.md)）：统一内存记账与按系统余量 + 保底线准入、默认上下文改小、250 ms 压力看门狗（L1 拒绝增长 → L2 节流 → L3 释放 KV）、命令缓冲时长上限（前向按层切分、prefill 块自适应）、全机 GPU 重任务排队；`tools/bench/stress` 验收：运行期间 swap 不增长、交互探针 p99 < 50 ms。
- **P2.4 性能**（按预期收益）：decode GEMV 重写 → Flash-Decoding 式 split-K decode attention → GPU 采样 + 多 token 的 `sdx_session_generate` → 融合（目标每层 dispatch 从约 14 降到 6–7）→ simdgroup_matrix GEMM 与 FlashAttention-2 式 prefill attention。前缀缓存维持 P1 的单会话最长公共前缀复用。
- **P2.5 验收**：Qwen3-0.6B/1.7B/4B 对照 llama.cpp、mlx-lm，基准报告、基线、交接。
- **为 MoE / MTP 留的接缝**（P5 才实现，P2 验收时逐条核对，详见 ADR-006 第 7 条）：① Block 同时声明状态和 scratch；② GEMV / GEMM 的反量化内循环写成按 dtype 共享的函数，稠密 matmul 只是外壳；③ 保留 M = 2–8 的小 M 路径，切换阈值查 ChipProfile；④ `sdx_session_generate` 给投机解码留位置；⑤ 有效带宽按实际读取字节算；⑥ decode attention 预留滑动窗口起点。
- **退出标准**：q4 Decode **≥ 1.1× llama.cpp**（tg128、深度 0，所有尺寸）；Decode 有效带宽 ≥ 75%（按 4B q4_k_m 判，即 ≥ 144 GB/s）；Prefill 不低于 llama.cpp 的 90%（pp512）。口径细节见 ADR-006。这是后续异构对比的 **GPU 单单元基线**。

### P3 异构执行 v1：ANE + Planner（稠密模型）

> 分步与范围见 [ADR-010](../kb/decisions/adr-010-p3-ane-prefill-split.md)：P3.0 可行性（已完成，[报告](../kb/decisions/bench-p3-ane-feasibility-m2pro.md)） → P3.1 prefill 的 FFN 切给 GPU + ANE（已完成，Core ML） → P3.2 / P3.3 用 roofline 模型校准切分比例（已完成，`scripts/dev ane-calibrate`，[实测 1.17 / 1.49 / 1.59 倍](../kb/decisions/bench-p3-split-calibration-m2pro.md)） → P3.4 验收（数值标准已定；[`stress`](../kb/decisions/bench-p3-split-calibration-m2pro.md) q8_0 与 q4_k_m 各场景已通过，L3 已在真实压力下走到。数值按六段文本合计判，三个模型都通过，L3 释放标准改为引擎 1 s、系统 1.5 s，实测通过）。下面列表里的 DP Planner、CPU 算子和因果流水按 ADR-010 推迟。

- `backends/ane/`：Core ML 子图执行；`tools/ane/`：静态形状桶子图生成和编译。
- `backends/cpu/`：Accelerate/NEON 算子。
- `hetero/`：代价表采集（`sydrix calibrate`）、RooflineModel、DP Planner、PlacementPlan；Scheduler 跨单元依赖和 Prefill 因果流水。
- **退出标准**：Qwen3（0.6B–4B）Prefill **比 P2 的 GPU 基线快 ≥ 1.3×**（目标值在 roofline 实测后修正写入 ADR），Decode 不退化；数值对拍仍然通过。

### P4 评测、资源档位与调控器（已完成 2026-12-23）

> 验收：companion 下前台 CPU 损失最大 12.5%、帧率损失最大 3.8%，GPU 占空比 40%（[ADR-012](../kb/decisions/adr-012-resource-profiles.md)）；内存释放 0.29 s；压测 6 个场景通过。整段对话的速度和全部数据见 [P4 报告](../kb/decisions/bench-p4-hetero-m2pro.md)，OKR 打分 0.63，遗留项见[交接](handoffs/2026-12-23-p4-complete.md)。
>
> 顺序（用户 2026-12-22 确认，见 [ADR-011](../kb/decisions/adr-011-evaluation-framework.md)）：恢复 macOS 27 环境 → 评测框架 v1 → Core AI 后端（保留，与 Core ML 并存；对比只决定默认用哪个，用户 2026-12-23 决定） → KV 存 SSD → 资源档位。之后进入 P5。努力方向见 [P4 OKR](p4-okr.md)，是否结束只看下面的退出标准。

- **闲置会话的 KV 存到 SSD**（设计见 [ADR-009](../kb/decisions/adr-009-kv-session-store.md)）：只在请求之间存取，生成循环不加任何判断；引擎给导出 / 导入两个原语，策略在独立的 Rust 模块；早写晚丢，默认关闭。在 P5 之前完成。
- dedicated / companion 两档：每个档位的 Planner 目标函数、内存预算、KV 精度、节流、QoS、内存压力响应、空闲释放。
- **退出标准**：companion 档位下前台基准负载退化 ≤ 10–15%，GPU 占用明显低于 dedicated（具体阈值在本阶段定基线后写入 ADR）；内存不超预算；内存压力事件 1 秒内响应。

### P5 MoE + MTP + ANE-MoE：Mellum2.1-12B-A2.5B

> 努力方向见 [P5 OKR](p5-okr.md)，是否结束只看下面的退出标准。

- GPU：MoE 路由、零重排 Indexed GEMV/GEMM、滑动窗口注意力（3:1）、MTP 自投机解码（草稿 k 个 → 一次 M=k+1 的验证）。
- ANE：NPUMoE 式离线校准、容量分级、分组专家、热专家常驻；溢出 token 和冷专家走 GPU。
- **退出标准**：Golden 对拍通过；ANE-MoE 让 Prefill 比纯 GPU 更快，且不丢 token；pi 终端排障场景工具调用稳定。~~MTP 让 Decode 提速 ≥ 1.4×~~（搁置，见下）。
- **MTP 搁置（用户 2026-12-23 决定）**：完整 Mellum q4_k_m 上，单 token 一步 11.80 ms，两 token 一步 19.47 ms（1.65 倍）。相邻两个 token 选中的专家大多不同（每层平均 11–12 个，共 16 个名额），权重读取几乎不能共享。加上约 1.5 ms 的草稿计算（估计值），按实测命中率 0.93 / 0.85 / 0.74，代码约快 8%、agent 约快 4%、中文约慢 2%。转换器仍保留 MTP 层的权重；引擎不执行，也不映射，不占内存。

### P6 线性注意力：Ling-3.0-tiny（已完成 2026-12-25）

> 对拍通过，另加了按请求加载模型。实测、OKR 打分和遗留项见[交接](handoffs/2026-12-25-p6-ling-and-models-on-demand.md)。

- Ling-3.0-tiny：KDA、Gated MLA、细粒度 MoE + 共享专家（sigmoid 路由，先选 8 组里的 4 组，再在组内选 8 个专家）。目标和试验见 [P6 OKR](p6-okr.md)，接入步骤见[扩展指南 §2.1](extending.md)。
- 固定大小的循环状态第一次在这里出现。它不能按位置截断，多轮对话的回退靠保留在几个槽里的旧状态（[ADR-018](../kb/decisions/adr-018-recurrent-state.md)）。
- 循环状态在各单元之间的放置纳入 Planner（参考 Empowering Hybrid Attention on NPUs，arXiv:2609.32114）。
- **退出标准**：对拍通过（新 Block 用小模型或截断层数的模型，按 ADR-003）。

### 发布 0.1.0-beta.1

> 2026-12-26 整理完成，见[交接](handoffs/2026-12-26-beta-release.md)。之后的待办以 `README.md` 的 To do 为准，第一项是和 BaseRT 比速度。

### P7 Qwen3.5-4B、Nemotron-3-Nano-4B

> 已完成（2026-12-26），已合并进 `main`。努力方向和打分见 [P7 OKR](p7-okr.md)，是否结束只看下面的退出标准。收尾状态见[交接](handoffs/2026-12-26-p7-complete.md)。

用户 2026-12-24 决定加入，排在 Ling 之后。两者之间的先后是建议，按可复用的程度排。Gemma 4 E4B 同日移出范围（agent 任务上的公开分数明显偏低）。

- Qwen3.5-4B：Gated DeltaNet（与 KDA 同族，复用 P6 的循环状态和快照）、注意力输出门控。
- Nemotron-3-Nano-4B：Mamba-2 Selective Scan、1D 因果卷积、无 RoPE 的 GQA；一层只有 mixer 或只有 FFN；不带门控的 ReLU² FFN；SSM 状态用 fp32。
- **退出标准**：两个模型对拍通过；Nemotron 在 64K 上下文下内存基本不增长。
- **实测（2026-12-25）**：两个模型对拍通过。Nemotron 的上下文设为 64K，真 pi 里同一段对话从 3 千涨到 6 万 token，服务进程一直是 2230–2242 MB；读长提示词时 ANE 的图要锁住内存，多占约 0.4–1 GB，读完就放。KV 在加载时一次分配好，所以增长不在对话里，而在设置里：64K 比 8K 多 0.875 GiB。

> 模型顺序：Qwen3 → Mellum → Ling → Qwen3.5 → Nemotron。Qwen3 放在最前面，作为快速实验和对标基线。

---

## 8. 已确认的决策（详见 ADR-001；量化与转换输入见 ADR-002、ADR-004；验证分档见 ADR-003）

| # | 决策 |
| :--- | :--- |
| D1 | C++20 后端 + C ABI + Rust 前端 |
| D2 | 自有 `.sdx` 权重格式（参考 `.base` v1）；GGUF / safetensors 只作为转换输入（ADR-004 起只接受量化 GGUF） |
| D3 | `.sdx` 转换器用 Rust；Python 只用于离线工具（Golden、基准、ANE 子图编译），运行期不依赖 Python |
| D4 | **极致异构**：CPU / GPU / ANE 都是一等后端；GPU 先打基线（P1–P2），异构 v1 紧随其后（P3） |
| D5 | 约束解码：先在 GPU 上自由采样，前端检查；不合格的 token 拒收，前端算出 mask 再抽一次（ADR-022；原设想是每一步都用 mask） |
| D6 | 内核参考 llama.cpp / MLX Steel / llm.c / Apple MPP 指南 |
| D7 | 放置方法：本机 roofline + 离线 profiling 代价表 + DP Planner（+ 可选的 trace 引导搜索），加载期固定，运行期不搜索。P3 先只选一个切分比例，DP 推迟到 P5 / P6（ADR-010） |
| D8 | ANE 只通过公开框架使用：目前只有 Core ML，在统一接口后面（ADR-015）。Core AI 后端随权重写进图里的旧路径一起删除（用户 2026-12-26 决定，取代 2026-12-23 的保留决定）；Objective-C++ 只允许出现在 `engine/src/backends/ane/` |
| ADR-002 | 量化模型以 HF 上的 GGUF 为主输入；`.sdx` 无损保留源量化（只重排不改数值），首批 `q8_0` / `q4_k` / `q6_k` |
| ADR-003 | 正确性验证分档（全局标准）：每个模型只做固定问题冒烟测试；新量化类型、新架构第一次出现时用小模型（或截断层数的模型）与 HF 对拍一次 |
| ADR-004 | 只接入量化模型：转换器只接受量化 GGUF，不再有 safetensors / f16 模型的转换、对拍和测试 |
| ADR-005 | 结构收敛：每份知识只放一处（sydrix-format、测试夹具、引擎 dtype 表）；P2 开头把前向拆成算子层 + Block |
| ADR-006 | P2 的范围与决定：llama.cpp 固定 tag 源码构建作对照（mlx-lm 对照于 2026-12-22 由用户决定取消）；带宽门槛按 4B 判（不上 8B dense）；新增多 token 的 `sdx_session_generate`；删除 `q8g128` / `q4g64`；跨语言 dtype 一致性靠端到端加载测试；为 MoE / MTP 留 6 个接缝 |
| ADR-007 | 不让整机卡死：统一内存记账、按系统余量与保底线准入、压力看门狗分级降级到释放 KV、命令缓冲时长上限、全机 GPU 重任务排队；P2.4 之前完成 |

---

## 9. 风险与应对

| 风险 | 影响 | 应对 |
| :--- | :--- | :--- |
| ANE 经 Core ML 的调度和同步开销吃掉并行收益 | 异构 Prefill 加速不明显 | P0 先测；子图要够大（分组、按层合并）；放置由实测代价决定，收益为负就自动退回 GPU |
| 三篇异构论文都不是在 M2 Pro 上测的 | 方向判断偏差 | 一切以本机 roofline 和实测为准 |
| Core ML 图编译慢，形状桶数量膨胀 | 首次加载慢、磁盘占用大 | 离线编译并缓存；桶数量设上限 |
| 16 GB 内存装 Mellum Q4（约 8 GB）+ KV + ANE 子图权重 | 内存压缩、掉速 | ANE 子图尽量和 GPU 共享同一份权重（如果做不到就只给热专家建 ANE 副本）；KV 量化；只在 dedicated 档位开放 |
| 新架构公开资料不足 | 对拍困难 | 以 HF transformers 为准，必要时先写 CPU 参考实现 |
| C ABI 早期定得太死 | 难以扩展 | 不透明句柄 + `struct_size` + 版本号；P1 结束前视为不稳定 |

---

## 10. MVP 之后的事项（已记录，暂不排期）

### 10.1 硬件感知通用化：任意 Apple Silicon 跑一遍感知即可正确分配

> 2026-12-07 记录。目标：换到别的 Mac（M1/M3/M4/M5，基础款/Pro/Max/Ultra）上，跑一次硬件感知就能得到正确的放置和资源档位，不改代码、不改常量。

P0 已经为此留好接口，不需要返工：

- roofline 基准**不写死任何 M2 Pro 常数**，结果按芯片 ID 存成 `$SYDRIX_HOME/calib/<chip-id>/roofline.json`（schema `sydrix.roofline/1`）。M2 Pro 的结果另存一份到 `tools/bench/baselines/` 作回归基线。
- 芯片 ID = `machdep.cpu.brand_string` 规范化 + GPU 核数（IORegistry `gpu-core-count`），如 `apple-m2-pro-16gc`，这样同型号不同 GPU 核数（M2 Pro 有 16/19 核）的机器不会混用校准结果。

2026-12-22 已提前完成的部分（用法见[扩展与移植指南](extending.md)）：内核参数按芯片 ID 查表并有回退、`scripts/dev tune-gpu` 实测出一行参数、加载时检查内核契约、资源档位按内存缩放。只在 M2 Pro 上实机验证过。

MVP 之后要做的：

1. **`sydrix calibrate --hardware`**：把 `tools/bench/roofline/` 的流程搬进 CLI（C++ 部分已在引擎侧；ANE 部分改用 Objective-C++ 直接调 Core ML，去掉 Python 依赖），首次启动时没有 `roofline.json` 就提示运行，或者跑一个 30 秒左右的快速版。
2. **硬件的上限只来自 `roofline.json`**（内核怎样派发由每个模型的调度描述符决定，[ADR-024](../kb/decisions/adr-024-schedule-descriptor.md)）：Planner、ResourceGovernor 的所有阈值（带宽上限、各单元峰值、同步开销、companion 的内存预算比例）都从这里来；没有校准文件时用按芯片家族给的保守默认值，并在日志里提示。
3. **代价表按芯片隔离**：`calib/<chip-id>/<model-id>/` 已经是这个结构；换机器后只重跑校准，不复用别的芯片的代价表。
4. **多芯片验证**：至少在一台基础款（GPU 核少、带宽 100 GB/s 级）和一台 Max/Ultra（带宽 400–800 GB/s、Ultra 是双 die）上跑通；M5 起 GPU 带神经加速器（BaseRT M5 论文 2607.19438），roofline 要多测一项 GPU 矩阵单元峰值。
5. **漂移检测**：系统升级或温度/电源模式变化会让实测偏离，`roofline.json` 记录 OS 版本和电源状态，差异大时提示重新校准。
