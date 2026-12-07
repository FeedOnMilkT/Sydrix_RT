---
title: "端侧自研推理引擎：候选特型模型清单与选型指南"
slug: "candidate-models-selection-guide"
source_drive_id: "1z_yZZfbZ9NOUmwczewa5t3gjsivjYenSUse1c7kHLXk"
source_url: "https://docs.google.com/document/d/1z_yZZfbZ9NOUmwczewa5t3gjsivjYenSUse1c7kHLXk"
source_folder: "docs"
drive_modified: "2026-11-30T06:35:45.898Z"
last_synced: "2026-12-07T14:03:09+08:00"
tags: [models, moe, mamba2, linear-attention, mtp, selection-guide, m2-pro]
summary: "16 GB M2 Pro 专版候选特型模型清单（Mellum2.1、Ling-3.0-tiny、Ring-mini-2.0、Nemotron、Granite-4.0-H-Tiny、Sigma-8B）与分三阶段引擎验证路线。"
---

# 端侧自研推理引擎 · 候选特型模型清单与选型指南（16 GB M2 Pro 专版）

**文档背景与硬件约束**

* **目标平台**：Apple M2 Pro MacBook Pro（16 GB 统一内存，实际可用显存安全上限约 10–12 GB，200 GB/s 内存带宽）。  
* **核心诉求**：自研轻量化、高性能 Metal 推理引擎，驱动离线本地桌面维护 Agent 与日常智能助理，兼顾低内存驻留、高 Decode 吞吐与工具调用可靠性。

---

## 一、 候选模型总览与参数对照表

| 模型名称 | 总参 / 激活参 | Q4 量化体积 | 核心架构与算子特征 | 引擎验证定位 | 日常使用角色 |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **JetBrains/Mellum2.1-12B-A2.5B** (`Instruct` / `Thinking`) | 12B / 2.5B (64选8) | \~8.07 GB (Q6 约 10.9 GB) | GQA \+ 滑动窗口 \+ MoE \+ **原生 MTP 投机采样头** | 首发标准 MoE 闭环 \+ **原生自我投机采样解码** | 硬核终端执行官 / 代码与排障专家 |
| **inclusionAI/Ling-3.0-tiny** | 7.9B / 1.3B (128专家+共享) | \~4.8 GB | **3:1 KDA 线性注意力 \+ Gated MLA** \+ 细粒度 MoE | 异构混合注意力调度、固定状态缓存 (O(1) 内存) | 极速常驻日常中文管家 / 长日志摘要 |
| **inclusionAI/Ring-mini-2.0** (`Ling-mini-2.0`) | 16B / 1.4B | \~9.5 GB | 高稀疏比 MoE \+ 强中文推理与指令微调 | 16 GB 内存安全红线边界压测、静态内存池管理 | 重装版中文深度大脑 / 多步任务拆解 |
| **NVIDIA/Nemotron-3-Nano-4B** & **Nemotron-Nano-12B-v2** | 4B / 12B (Dense混合) | \~2.6 GB / \~7.5 GB | **Mamba-2 (SSM) \+ 1D 因果卷积 \+ 少量 GQA** (无 RoPE) | **SSM Selective Scan 算子**、超长上下文零膨胀 | 无视上下文长度的本地海量日志/文档阅读器 |
| **IBM/granite-4.0-h-tiny** | 7B / 1B | \~4.5 GB | **Mamba-2 (36层) \+ GQA (4层) \+ 细粒度 MoE** | 三合一混合架构极简基线、毫秒级 Dispatch | 无感后台常驻意图路由器（小脑） |
| **NVIDIA/Nemotron-Labs-Sigma-8B** | 8B | \~5.0 GB | **连续扩散语言模型 (Continuous Diffusion LLM)** | 非自回归（Non-Autoregressive）并行去噪计算管线 | 前沿架构实验机 / 双向完形填空（FIM） |

---

## 二、 各模型详细解析（技术架构 × 实际使用体验）

### 1\. JetBrains/Mellum2.1-12B-A2.5B（`Instruct` & `Thinking`）

* **底层算子特点**：  
  * 采用标准的 GQA \+ 滑动窗口注意力 \+ 常规 MoE（64 专家每次激活 8 个），没有复杂的循环状态依赖，最适合作为手写 Metal 引擎的首发验证模型。  
  * **原生自带 MTP（Multi-Token Prediction）头**：仓库附带仅约 0.25 GB 的多词预测头，无需额外挂载独立 Draft 小模型即可在引擎内部实现自我投机采样（Speculative Decoding），在 M2 Pro 上可将生成速度再提升 1.5–2 倍。  
* **实际使用体验**：  
  * **性格定位**：话少活好的资深运维与代码工程师。`Instruct` 版去除了冗长思考链，工具调用和 Shell 指令首字延迟极低；遇到复杂跨文件 Bug 可切换至 `Thinking` 版进行多步推演。  
  * **优势与短板**：经真实代码库与 Shell 环境强化学习（RL）训练，Bash 排障、Python 自动化脚本与 JSON Schema 约束调用极稳；短板是纯中文语境和日常闲聊相对生硬，偏科英文与代码。

### 2\. inclusionAI/Ling-3.0-tiny（蚂蚁百灵）

* **底层算子特点**：  
  * **异构混合注意力（3:1 KDA \+ Gated MLA）**：每 3 层 Kimi Delta Attention（线性注意力）搭配 1 层门控多头潜在注意力（Gated MLA），并结合带共享专家的细粒度 MoE。  
  * 线性注意力层维持固定大小的状态矩阵，KV Cache 几乎不随上下文长度增长而膨胀。  
* **实际使用体验**：  
  * **性格定位**：响应极快的日常中文管家。4.8 GB 的小体积加上 1.3B 激活计算量，在 M2 Pro 上基本实现秒回，且后台常驻几乎不影响 Xcode、VS Code 或剪辑软件运行。  
  * **优势与短板**：中文指令遵循优秀，塞入几万字系统日志或网页总结时内存稳定且不掉速；受限于 7.9B 总参，超复杂多步逻辑推理上限略低于 12B–16B 梯队。

### 3\. inclusionAI/Ring-mini-2.0 / Ling-mini-2.0（蚂蚁百灵）

* **底层算子特点**：  
  * 16B 总参搭配仅 1.4B 激活参数的超高稀疏比 MoE，Q4 量化权重约 9.5 GB，刚好卡在 16 GB 统一内存的安全边界（为 macOS 预留约 6 GB 空间）。  
* **实际使用体验**：  
  * **性格定位**：主力中文深度大脑（重装版）。脑容量与中文常识扎实，擅长理解模糊的自然语言需求并拆解为多步执行计划。  
  * **优势与短板**：在输出速度保持轻快的同时具备更强的复杂意图理解力；但属于重装上阵，运行时需控制浏览器与 Docker 的内存占用，避免触发 macOS 内存压缩导致掉速。

### 4\. NVIDIA/Nemotron-3-Nano-4B & Nemotron-Nano-12B-v2

* **底层算子特点**：  
  * **Mamba-2 \+ Self-Attention 混合架构**：超过 90% 的网络层为 Mamba-2 状态空间模型（Selective Scan \+ 1D 因果卷积），仅保留极少数标准 GQA 层，且完全不使用位置编码（No RoPE）。  
  * 内置可控推理预算（Reasoning Budget）机制，支持动态开关思考链或限制思考 Token 上限。  
* **实际使用体验**：  
  * **性格定位**：无视上下文长度的本地吞吐阅读器。无论是 2K 还是 64K 的超长文档或 Crash Log，内存占用近乎水平直线，生成速度不衰减。  
  * **优势与短板**：英文、代码与 STEM 理工科推理扎实（4B 版极度省资源，12B v2 综合能力更强）；短板是中文语感生硬，多轮严格工具调用（Strict Tool Calling）的细腻度略逊于 Mellum2.1 和 Ling 系列。

### 5\. IBM/granite-4.0-h-tiny

* **底层算子特点**：  
  * **三合一极简混合体**：36 层 Mamba-2 \+ 4 层 GQA \+ 细粒度 MoE（含 Shared Expert），Apache 2.0 协议，Q4 仅约 4.5 GB。  
* **实际使用体验**：  
  * **性格定位**：毫秒级后台意图路由器（小脑）。1B 激活量在 M2 Pro 上响应在数百毫秒内完成，几乎无感常驻。  
  * **优势与短板**：专为低延迟 Function Calling 与工具分发微调，适合作为多 Agent 系统的第一道前置分发网关；不适合直接承担复杂代码编写或开放式深度分析。

### 6\. NVIDIA/Nemotron-Labs-Sigma-8B

* **底层算子特点**：  
  * **连续扩散语言模型（Continuous Diffusion LLM）**：非传统自回归逐字生成，而是从固定长度的高斯噪声画布出发，通过多步去噪并行生成整块文本。  
* **实际使用体验**：  
  * **性格定位**：全局显影的并行生成实验机。交互上整段文本同时从噪声逐步清晰，天然支持双向完形填空（代码中间插行补全 FIM、局部改写）。  
  * **优势与短板**：适合推理引擎后期探索非自回归并行管线；目前去噪阶段算力开销大，且在严格 JSON 约束与系统工具调用稳定性上尚未成熟，不建议接入生产级终端操作。

---

## 三、 分阶段引擎验证与日常搭配建议

1. **Phase 1（标准算子闭环 \+ 终端 Agent 实战）**  
   * **首选模型**：`Mellum2.1-12B-A2.5B-Instruct`（8.07 GB）  
   * **工程目标**：基于 `metal-cpp` \+ GGUF `mmap` 跑通标准 `GQA + MoE` 算子，随后接入其原生 **MTP 投机采样头**，率先跑通本地代码与终端排障 Agent。  
2. **Phase 2（异构混合注意力 \+ 中文全能进阶）**  
   * **首选模型**：`Ling-3.0-tiny`（4.8 GB） & `Ring-mini-2.0`（9.5 GB）  
   * **工程目标**：在引擎中实现 **KDA 线性注意力** 与 **Gated MLA** 算子及固定状态缓存，补齐纯中文桌面维护与日常交互能力。  
3. **Phase 3（SSM 状态空间与多模型协同）**  
   * **首选模型**：`Nemotron-3-Nano-4B` / `Granite-4.0-H-Tiny`  
   * **工程目标**：攻克 **Mamba-2 Selective Scan** Metal Kernel，并可尝试以 `Granite-4.0-H-Tiny` 作为前置毫秒级意图路由器，实现多模型按需路由调度。
