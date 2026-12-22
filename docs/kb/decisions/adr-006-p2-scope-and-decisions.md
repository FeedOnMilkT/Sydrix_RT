---
title: "ADR-006: P2 的范围与决定（对照方法、验收口径、decode 接口方向、dtype 精简、为 MoE / MTP 留的接缝）"
slug: "adr-006-p2-scope-and-decisions"
source: "local"
status: "accepted"
updated: "2026-12-10"
tags: [adr, p2, performance, benchmark, c-abi, dtype, moe, mtp]
summary: "P2 开工前确认的决定：llama.cpp 按固定 release 源码构建、mlx-lm 进 tools 环境作对照；补 Qwen3-1.7B 的 q4_k_m（不上 8B dense）；带宽 ≥ 75% 按 4B 判、0.6B 只判 ≥ 1.1× llama.cpp；decode 增加多 token 的 sdx_session_generate 并给投机解码留位置；删除无人使用的 q8g128 / q4g64；跨语言 dtype 一致性靠端到端加载测试、不加 C ABI；P2 的 6 个接缝检查项保证 P5 的 MoE / MTP 不返工。"
---

# ADR-006：P2 的范围与决定

> **2026-12-22 更新**：对照只剩 llama.cpp。MLX 对照由用户决定取消，`mlx-lm` 依赖与 `--mlx-model` 已删除。

## 背景

P1 完成后（[交接](../../dev/handoffs/2026-12-10-p1-complete.md)），P2 的目标是 GPU 单单元性能对标（[development-plan](../../dev/development-plan.md) §7 P2）。开工前对代码做了一次梳理，P1 的瓶颈都已在代码里确认：

| 现象 | 原因（代码位置） |
| :--- | :--- |
| 短上下文有效带宽只有 26–55 GB/s（峰值 192.5） | GEMV 一个 SIMD 组算一行、一个线程组 4 行，访存并行度不足（`engine/shaders/gemv/`、`sdx_shared.h`） |
| 解码速度随上下文线性下降 | `k_attention` 每个 (head, token) 一个 SIMD 组顺序扫完全部历史；4B decode 只有 32 个 SIMD 组在算 |
| Prefill 约 65 tok/s（4B） | 没有 GEMM，prefill 复用 GEMV，每 8 个 token 重读一遍权重 |
| 固定开销大，0.6B 尤其明显 | 每层约 14 次 dispatch、无融合；每个 token 一次 `waitUntilCompleted`；采样在 CPU |

另外，C ABI 的 `sdx_session_decode` 每次调用只采样一个 token 再跑一次前向，所以“多 token 摊薄同步”需要先定接口方向。

## 决策

| # | 内容 |
| :--- | :--- |
| 1 | **对照环境**：llama.cpp 从源码按固定 release tag 构建，放在仓库外的 `$SYDRIX_HOME/tools/llama.cpp/<tag>/`（可随时重建），tag 和 commit 写在构建脚本里、也写进每份基准报告。llama-bench 与 sydrix 读**同一个 GGUF 文件**，量化逐位一致。mlx-lm 装进 `tools/` 的 uv 环境；MLX 格式权重的下载另行确认，没确认前 MLX 对照跳过。 |
| 2 | **模型**：补 Qwen3-1.7B，只取 q4_k_m。0.6B / 4B 保持 q8_0 + q4_k_m。**不上 8B dense**：16 GB 的笔记本上 8B 与对照工具、开发进程同时运行时内存压力过大（实测会把并行的 GPU 任务拖到卡住），4B 是 dense 模型的上限。 |
| 3 | **验收口径**（细化计划 §7 P2 的退出标准）：<br>• **Decode 有效带宽 ≥ 75%** 以 4B 的 q4_k_m 判定；分母是 P0 实测 GPU 读带宽 192.5 GB/s（[bench-roofline-m2pro](bench-roofline-m2pro.md)），即 ≥ 144 GB/s。<br>• **q4 Decode ≥ 1.1× llama.cpp** 对所有尺寸判定，以 tg128、上下文深度 0 为门槛；深度 1K / 4K 作为报告项，不设门槛。<br>• **Prefill ≥ llama.cpp 的 90%** 以 pp512 为门槛，pp128–pp2048 全部报告。<br>• 0.6B / 1.7B 每 token 只有几毫秒，主要受 dispatch 与同步开销限制，带宽一项不对它们设门槛。<br>• **有效带宽 = 每个 decode token 实际读取的字节 ÷ 时间**：权重按 `.sdx` 头逐张量累加（tied embedding 由 head 全量读取；不共享时 embedding 只算一行），再加 KV 读取量（2 × 层数 × KV 头数 × head_dim × 元素字节 × 平均上下文）。计算只放在 `sydrix bench` 的一个函数里。 |
| 4 | **decode 接口**：新增 `sdx_session_generate`（一次最多生成 n 个 token、GPU 采样、停止 token 集合、逐 token 回调以支持流式）；需要外部 token mask（结构化约束）时仍走 `sdx_session_decode`，等价于 n = 1。接口要给 P5 的投机解码留位置：一次内部前向可能验证多个 token、接受数量可变，回调按接受的 token 逐个触发。具体签名在实现时定，同一次提交更新 [`c-abi.md`](../../specs/c-abi.md)。 |
| 5 | **dtype 精简**：从 C++ `kDtypes` 与 Rust `Dtype` 中删除 `q8g128` / `q4g64`。它们没有生产者（ADR-004 后转换器只接受 GGUF）、没有内核、没有参考实现，符合 ADR-005 的“不提前抽象”。`.sdx` 用名字标 dtype，删除不影响已有文件。命名规范里 `<type><bits>g<group>` 的规则保留，供以后真正需要自定义格式时使用。 |
| 6 | **跨语言 dtype 一致性**（ADR-005 A′ ③）：**不加 C ABI 函数**（测试辅助不进正式接口）。改为扩展 `crates/sydrix/tests/engine_e2e.rs`：合成的 Qwen3 GGUF 覆盖每种矩阵 dtype（q8_0、q4_k、q6_k、f16，以及 q4_k + q6_k 混合），经 Rust 转换后由 C++ 加载；C++ 加载时按自己的表校验每个张量的字节数，张量形状选成各平面字节数都不是 256 的倍数，使总字节数依赖每个平面的大小和顺序。平面语义由 C++ 内核对拍与 golden 覆盖。 |
| 7 | **为 MoE / MTP 留的接缝**（P5 才实现 MoE，P2 只保证不返工，作为 P2 验收检查项）：<br>① Block 同时声明自己需要的**状态和 scratch**，由 StatePool 统一分配（MoE FFN 要路由 logits、top-k id 与权重）。<br>② GEMV / GEMM 的“反量化 + 点积”内循环按 dtype 写成共享头文件里的函数，稠密 matmul 只是一层外壳；P5 的 Indexed GEMV / MoE GEMM 是另一层外壳。<br>③ 保留小 M 路径（M = 2–8：MTP 验证、MoE 每专家不均匀的 token 数）；GEMV / GEMM 切换阈值按 M 查 ChipProfile，不写死 M = 1。<br>④ `sdx_session_generate` 给投机解码留位置（见第 4 条）。<br>⑤ 有效带宽按实际读取字节算（见第 3 条），MoE 时只计激活专家。<br>⑥ decode attention 参数预留滑动窗口起点（Mellum 3:1）。 |
| 8 | **ChipProfile**：在 B（拆前向）里建最小版本，先只有 M2 Pro 16GC 一张表；线程组大小、tile 尺寸、内核选择阈值都从这里或 function constants 来（规范 §5.2），不再写死在编码代码里。读 `roofline.json` 的通用化仍按计划 §10.1 以后做。 |

## P2 子阶段

| 子阶段 | 内容 | 依赖 |
| :--- | :--- | :--- |
| P2.0 | 论文 / 实现笔记（FlashAttention-2 + Flash-Decoding、llama.cpp Metal 内核、MLX Metal 内核、arXiv:2610.31479）；对照环境；补模型 | — |
| P2.1 | B：`MetalOps` + `MixerBlock` / `FfnBlock`，`run()` 只剩层循环；最小 ChipProfile；数值逐位不变 | — |
| P2.2 | A′：测试侧 dtype codec 表、Rust 单表、删 q8g128 / q4g64、跨语言端到端测试 | — |
| P2.3 | `sydrix bench` + `scripts/dev bench`（对照 llama-bench、mlx-lm）；先在 P1 代码上测基线 | — |
| P2.4 | 性能：decode GEMV → split-K decode attention → GPU 采样 + `sdx_session_generate` → 融合 → prefill GEMM 与 FlashAttention-2 式 prefill attention | P2.1、P2.3 |
| P2.5 | 验收：四个尺寸对照、基准报告、更新基线、交接 | 全部 |

### P2.0 调研对 P2.4 的修正

四篇笔记读完后，P2.4 的顺序不变，具体做法按下面调整（笔记里的数字多经网页转述或 PDF 文本还原，进入设计前以源码 / 实测为准）：

- **先测每个内核的实际字节流量，再决定优化顺序。** arXiv:2610.31479 在 M2 Pro 上测得：只减 dispatch 数收益为零或为负，add + RMSNorm 融合只有 +1–1.8%。所以融合排在最后，`sydrix bench` 要能按内核报告有效带宽（接缝 ⑤）。参照值：同文 MLX Qwen3-4B 4-bit 在 M2 Pro 上 decode 56.7 tok/s，与本 ADR 的 75% 门槛（约 58 tok/s）同一量级。
- **decode GEMV**：llama.cpp 的 Q4_K / Q6_K 每 simdgroup 算 2 行、每 threadgroup 2 个 simdgroup；Q8_0 按 K 切分后在 threadgroup 内归约。MLX qmv_fast 每 threadgroup 8 行，权重放在寄存器里。现在每 simdgroup 只算 1 行，内存并行度太低。按 dtype 选行数与切分方式，参数放进 ChipProfile。
- **decode attention 分两步。** 第一步，在 1-pass 内加宽并行：一个 GQA 组共享一次 KV 读取，每个 head 用多个 simdgroup。现在每个 (head, token) 只有一个 simdgroup，这是随上下文线性变慢的主因。第二步，加 split-K（单独的 reduce dispatch），按上下文长度阈值开启：MLX 在 n_keys ≥ 1024 时转 2-pass，GQA 下 ≥ 4096。同文报告 split-KV 在 M2 Pro 上并非白赚，所以阈值实测后写入 ChipProfile，不硬编码。
- **投机解码**：同文在 M2 Pro 上测了 6 种方法，端到端全部为负。P2 只保留 `sdx_session_generate` 的接缝（接缝 ④），不做实现；P5 的 MTP 投机先在本机测收益再决定。
- **基准对照加 Q4_0**：同文测得 M2 Pro 上 Q4_0 decode 比 Q4_K_M 快约 15%，可用来区分格式开销与内核开销。只在 bench 中对照，不改变「只支持 GGUF 已有量化」的范围。

## 备选方案

- **带宽门槛对所有尺寸生效**：0.6B 达标需要每 token 约 2.7 ms，其中固定开销占比太大，llama.cpp 也做不到；这个门槛衡量的是 dispatch 开销而不是带宽利用，所以不采用。
- **接口不变、引擎内部推测性续跑**（返回第 t 个 token 前提交第 t+1 步）：不改 ABI，但语义隐晦（取消、约束 mask、错误都要特殊处理），P5 的投机解码还得再改一次接口。不采用。
- **加 `sdx_dtype_info` C ABI 做一致性测试**：最直接，但把测试辅助放进了正式接口，违反 ADR-005。不采用。
- **brew 安装 llama.cpp**：省事但版本随 brew 更新漂移，基线不可复现。不采用。

## 后果

- 基准报告与基线都绑定 llama.cpp 的固定 tag；升级 tag 要重测并在报告中说明。
- C ABI 版本号在加入 `sdx_session_generate` 时递增；旧的 `sdx_session_decode` 保留。
- 新增 dtype 的步骤不变（ADR-005 §影响），只是少了两行死表项。
- P2 的每个性能提交都附 bench 前后数据；P2 验收时逐条核对第 7 条的 6 个接缝。

## 关联

- 计划：[development-plan.md](../../dev/development-plan.md) §7 P2、§10.1
- 规范：[development-conventions.md](../../dev/development-conventions.md) §3（`$SYDRIX_HOME/tools/`）、§5.2、§7
- ADR：[ADR-003](adr-003-validation-tiers.md)、[ADR-004](adr-004-quantized-models-only.md)、[ADR-005](adr-005-structure-consolidation.md)
- 基准：[bench-roofline-m2pro.md](bench-roofline-m2pro.md)
- 论文 / 实现笔记（P2.0 产出）：[flash-attention-and-flash-decoding](../thesis/notes/flash-attention-and-flash-decoding.md)、[llama-cpp-metal-kernels](../thesis/notes/llama-cpp-metal-kernels.md)、[mlx-metal-kernels](../thesis/notes/mlx-metal-kernels.md)、[apple-silicon-inference-optimizations](../thesis/notes/apple-silicon-inference-optimizations.md)
