---
title: "BaseRT: Best-in-Class LLM Inference on Apple Silicon via Native Metal (+ M5 follow-up)"
slug: "basert-papers"
source_drive_id: "local"
source_url: "https://arxiv.org/abs/2607.00501"
source_folder: "thesis"
drive_modified: "n/a"
last_synced: "2026-12-07T00:00:00+08:00"
tags: [baseRT, metal, apple-silicon, zero-allocation, arch-descriptor, weight-format, blueprint]
summary: "BaseRT 两篇论文（arXiv:2607.00501、2607.19438）及开源仓库的要点：架构描述符、零分配解码、.base 格式、GEMV/GEMM 双路径、实测数据与局限；引擎本体闭源。"
---

# BaseRT 论文与仓库阅读笔记

> 来源：arXiv:2607.00501（HTML 全文）、arXiv:2607.19438（HTML 全文）、[basecompute/baseRT](https://github.com/basecompute/baseRT) 的 README 和 `base-convert/FORMAT.md`。这份笔记不是从 Drive `thesis/` 同步来的，`source_drive_id` 标为 `local`。
> 用途：作为 Sydrix_RT 的设计蓝本，见 [`development-plan.md`](../../../dev/development-plan.md) §2。

## 1. 开源范围（最重要的事实）

- 仓库（Apache-2.0）只包含：Rust CLI `basert`（含转换器）、`.base` 格式规范、C API 头文件（`include/baseRT/`）、Python/Node/Rust/Swift 绑定。
- **推理引擎本体是闭源的预编译二进制**。因此我们只能学设计原则和接口形态，内核要自己写。

## 2. 架构要点（2607.00501）

- C++ 运行时直接调用 Metal，不经过 MLX、PyTorch 或 Core ML；对外提供 C API。
- **架构描述符**：激活函数、norm 变体、MoE 参数、注意力和 RoPE 约定都写在紧凑的描述符里，引擎「从不按架构身份分支」；新增架构是「一个自包含的声明式改动」。
- **零分配解码**：残差、注意力和 FFN 的 scratch、logits、token buffer 都在加载期预分配；KV 按最大上下文预分配；Prefill 分块以限制 scratch 大小。
- **内核**：每种量化格式各有一个 GEMV（M=1）和一个 GEMM（M>1）内核，反量化在内循环完成；GEMM 用 simdgroup_matrix，按序列长度区间调整 tile；注意力用 FlashAttention 式分块 + 在线 softmax；注意力路径和 FFN 内有算子融合（论文没有列出细节）。
- **芯片自适应**：根据 GPU 核数和家族（M1–M5）生成配置，决定线程组大小、内核选择阈值和融合开关。
- **调度**：低开销派发；decode 把 CPU-GPU 同步摊薄到多个 token 上（论文没有给细节）。
- 量化：Q2–Q8、BF16、FP16。

## 3. M5 版（2607.19438）

- 加载期检测是否为 M5：Prefill 的 GEMM、MoE 专家 GEMM、Prefill 注意力走 Metal 4 张量路径（MPP matmul2d）；Decode 仍用专门的 GEMV；形状不满足条件时回退到 SIMD 内核。M2 Pro 用不上这条路径。
- 混合模型（Qwen3.5/3.6 Gated DeltaNet）：格式层面通过每层的 `layer_types` 和类型化的层种类表达（`attention_gqa`、`attention_sliding`、`ssm`、`attention_moe`、`dense_moe` 等）；SSM 层强制 f32。

## 4. `.base` 格式 v1

- 魔数 `BASE` + u32 版本号 + u64 头长度 + 规范化 JSON 头 → 填充到 64 KiB 边界 → 权重区；为 mmap 零拷贝设计。
- 转换期完成：转置、AWQ scale 折叠、QKV 融合、gate+up 融合、SIMD/tensor-core tile 交织，运行期不做重排。
- 量化：`base_q4` 是非对称 INT4、group 64；`base_q8` 是对称 INT8、group 128；还支持 bf16/f16/f32、mxfp4、nvfp4、fp8 等。
- 每个张量有 xxh64 校验，可选 ed25519 签名；新增架构只需加一个 `base-arch/<name>.rs` 映射文件。

## 5. 实测数据（tok/s，BaseRT / llama.cpp / MLX）

| 机器 | 场景 | 数据 |
| :--- | :--- | :--- |
| M4 Pro 24 GB | Qwen3-0.6B Q4 decode | 464.5 / 297.4 / 343.6 |
| M4 Pro | Qwen3-30B-A3B Q4 decode | 84.1 / 80.7 / 83.1 |
| M4 Pro | Qwen3-0.6B Q4 pp128 | 4331 / 4796（llama.cpp 领先）/ — |
| M3 16 GB | 稠密模型 decode | 比 llama.cpp 快 1.13–1.34×（Qwen3-0.6B Q4：223.0 vs 180.5） |
| M5 Pro 48 GB | Qwen3-0.6B Q4 decode | 530.8 / 386.1 / 398.1 |

- 没有 M2 系列的数据。Decode 收益受带宽限制；在稠密模型上，Prefill 在 M4 及更早的芯片上并不领先（uzu 借助 ANE 在 Prefill 上领先）。
- 所有数据都来自作者自测，需要在本机复现。

## 6. 局限（论文自述）

- 单设备、单用户；无连续批处理、无张量并行（但 README 说其 Superfluid 服务支持连续批处理，两者口径不一致）。
- 只用 GPU，不用 ANE；论文完全不讨论资源限制、功耗和前后台行为。
- 未来工作：VLM、混合 SSM、投机解码、CUDA/Vulkan 后端。

## 7. 对 Sydrix_RT 的启示

1. 采用「描述符 + Block 注册表 + 加载期静态执行计划」，实现模型解耦。
2. 自有格式参考 `.base`，把融合和重排挪到转换期完成。
3. 用 Qwen3-0.6B 作为第一个对标模型，可以直接和论文的头条数据对照。
4. 补上 BaseRT 没做的部分：MTP 投机解码、SSM/KDA、资源档位、ANE 研究。
