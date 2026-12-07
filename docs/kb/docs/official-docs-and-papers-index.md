---
title: "端侧自研 Metal 推理引擎：官方文档 PDF 与模型技术报告索引"
slug: "official-docs-and-papers-index"
source_drive_id: "1oi3FKQFoh1hKqSQFLzQF4JH-5yRLmv3TuP4li8YMFJc"
source_url: "https://docs.google.com/document/d/1oi3FKQFoh1hKqSQFLzQF4JH-5yRLmv3TuP4li8YMFJc"
source_folder: "docs"
drive_modified: "2026-12-01T11:40:29.152Z"
last_synced: "2026-12-07T14:03:09+08:00"
tags: [metal, specs, papers, mlsys, unified-memory, model-reports]
summary: "Apple Metal 官方规范 PDF、BaseRT 原生 Metal 论文、候选开源模型技术报告，以及 2026 年 MLSys 统一内存异构推理进阶论文索引。"
---

# **端侧自研 Metal 推理引擎：官方文档 PDF 与模型技术报告索引**

**文档说明**

本文档汇总了 Apple Silicon（M2 Pro）自研 Metal 推理引擎所需的底层技术栈官方 PDF 规范、原生 Metal 推理运行时参考论文，以及候选端侧特型开源模型的技术报告与架构文档直链，便于在开发各阶段查阅核对。

# **一、 Apple Metal 技术栈官方 PDF 文档**

1. **Metal Shading Language Specification (v4.1, 2026-06)**  
   * **核心用途**：编写自定义 `.metal` Compute Kernel、查询地址空间（`device` / `threadgroup`）、数据类型对齐与 `simdgroup` 内置函数的核心参考手册。  
   * **官方直链**：[Metal-Shading-Language-Specification.pdf](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)  
2. **Metal Performance Primitives (MPP) Programming Guide (2026-03)**  
   * **核心用途**：苹果 2026 年发布的底层矩阵与张量计算原语指南，重点阐述 Apple Silicon GPU 的 GEMM Threadgroup Tile 切分、Cooperative Tensors 以及算子后置融合（Postfix Fusion）优化。  
   * **官方直链**：[Metal-Performance-Primitives-Programming-Guide.pdf](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf)  
3. **Metal Resources & Feature Set Tables**  
   * **核心用途**：包含各代 Apple GPU（含 M2 Pro）硬件参数规格表与 `metal-cpp` 纯头文件 C++ 接口入门资源。  
   * **官方直链**：[Apple Metal Resources](https://developer.apple.com/metal/resources/)  
4. **Metal Best Practices Guide**  
   * **核心用途**：官方统一内存管理（`ResourceStorageModeShared` / `Private`）、`MTLCommandBuffer` 异步编排与编译期 `.metallib` 构建最佳实践。  
   * **官方直链**：[Metal Best Practices Guide](https://developer.apple.com/library/archive/documentation/3DDrawing/Conceptual/MTLBestPracticesGuide/)

# **二、 原生 Metal 推理引擎参考论文**

* **BaseRT: Best-in-Class LLM Inference on Apple Silicon via Native Metal (`arXiv:2607.00501`)**  
  * **核心用途**：详细阐述如何绕过通用框架层开销，基于原生 Metal 实现零分配解码循环（Zero-Allocation Decode Loop）、静态张量内存池与芯片级算子融合。  
  * **论文直链**：[BaseRT Paper PDF (arXiv:2607.00501)](https://arxiv.org/pdf/2607.00501)

# **三、 候选开源模型技术报告与架构文档**

| 模型系列 | 对应论文 / 技术报告 | PDF / 官方技术文档链接 |
| :---- | :---- | :---- |
| **JetBrains Mellum 2 / 2.1** | **Mellum2 Technical Report (`arXiv:2605.31268`)**（含 64 选 8 MoE、3:1 滑动窗口注意力与单层 MTP 投机采样头完整架构表） | \* [Mellum2 Technical Report PDF](https://arxiv.org/pdf/2605.31268)\* [Mellum 2.1 RL 训练官方博客](https://blog.jetbrains.com/ai/2026/10/mellum2-1-gets-to-work-a-fast-open-model-for-coding-agents/) |
| **蚂蚁百灵 Ling / Ring 系列** | **Every FLOP Counts: Scaling a 300B MoE Ling LLM (`arXiv:2503.05139`)** & **Ling-3.0-tiny / Ring-mini-2.0** 官方文档（含 KDA 线性注意力 \+ Gated MLA \+ 细粒度 MoE 架构说明） | \* [Ling 架构论文 PDF](https://arxiv.org/pdf/2503.05139)\* [inclusionAI/Ling-3.0-tiny 文档](https://huggingface.co/inclusionAI/Ling-3.0-tiny)\* [inclusionAI/Ring-mini-2.0 文档](https://huggingface.co/inclusionAI/Ring-mini-2.0) |
| **NVIDIA Nemotron Nano 2 (9B/12B v2)** | **NVIDIA Nemotron Nano 2: An Accurate and Efficient Hybrid Mamba-Transformer Reasoning Model (`arXiv:2508.14444`)**（含 Mamba-2 \+ GQA 无 RoPE 混合层排布与推理预算控制机制） | \* [NVIDIA Nemotron Nano 2 Technical Report PDF](https://research.nvidia.com/labs/adlr/files/NVIDIA-Nemotron-Nano-2-Technical-Report.pdf) |
| **NVIDIA Nemotron 3 Nano (4B / 30B-A3B)** | **Nemotron 3 Nano: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model** | \* [NVIDIA Nemotron 3 Nano Technical Report PDF](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf)\* [nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 文档](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16) |
| **IBM Granite 4.0-H-Tiny** | **IBM Granite 4.0: Hyper-efficient, High Performance Hybrid Models**（36 层 Mamba-2 \+ 4 层 GQA \+ 细粒度 MoE 技术文档） | \* [IBM Granite 4.0 官方架构公告](https://www.ibm.com/new/announcements/ibm-granite-4-0-hyper-efficient-high-performance-hybrid-models)\* [ibm-granite/granite-4.0-h-tiny 模型文档](https://huggingface.co/ibm-granite/granite-4.0-h-tiny) |
| **NVIDIA Nemotron-Labs-Sigma-8B** | **Large Language Continuous Diffusion Models (`arXiv:2610.02665`)** & **Nemotron-Labs-Diffusion (`arXiv:2607.05722`)** | \* [Sigma 论文摘要页 (arXiv:2610.02665)](https://arxiv.org/abs/2610.02665)\* [Diffusion 统一解码论文 (arXiv:2607.05722)](https://arxiv.org/abs/2607.05722) |

# **四、 2026 年 MLSys 与统一内存异构端侧部署系统论文（进阶参考）**

* **NPUMoE: Efficient Mixture-of-Experts LLM Inference with Apple Silicon NPUs (`arXiv:2604.18788`, 2026-04)**  
  * **核心贡献**：首篇系统性解决 Apple Neural Engine (ANE) 动态 MoE 推理的系统论文（M2 芯片实测），提出静态专家容量分级、分组专家执行与负载感知专家驻留策略，解决静态图编译与动态路由冲突。  
  * **论文直链**：[NPUMoE Paper PDF (arXiv:2604.18788)](https://arxiv.org/pdf/2604.18788)  
* **BaseRT (M5 进阶版): Advancing Best-in-Class LLM Inference with Apple M5 Neural Accelerators (`arXiv:2607.19438`, 2026-07)**  
  * **核心贡献**：`BaseRT` 团队进阶架构论文与开源实现，详述 Prefill（Compute-bound 分块 Cooperative GEMM）与 Decode（Memory-bandwidth-bound 专用 GEMV）双路径分发逻辑，以及 `Qwen3.5` 混合注意力算子拆分。  
  * **论文与源码直链**：[BaseRT M5 Paper PDF (arXiv:2607.19438)](https://arxiv.org/pdf/2607.19438) ｜ [basecompute/baseRT GitHub](https://github.com/basecompute/baseRT)  
* **Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon (`arXiv:2610.31479`, 2026-10)**  
  * **核心贡献**：直接基于 **M2 Pro** 等芯片的系统级实证研究，验证旋转量化（QuaRot）在 Apple Silicon 上的负收益、原生分组仿射量化的优势，以及 KV Cache 前缀复用在多轮对话中的端到端加速（33%–57%）。  
  * **论文直链**：[Apple Silicon Inference Optimizations PDF (arXiv:2610.31479)](https://arxiv.org/pdf/2610.31479)  
* **Impact of Scheduling for Terminal Agent Workloads on Unified-Memory Workstations (MLSys 2026\)**  
  * **核心贡献**：针对统一内存工作站运行 Terminal Agent（高频短工具输出 \+ 膨胀历史上下文 \+ 后台 Shell 子进程并发）的总线带宽竞争与系统调度研究。  
  * **会议直链**：[MLSys 2026 Poster Page](https://mlsys.org/virtual/2026/poster/10203)  
* **HELIX: HEterogeneous LLM Inference with FleXible and Fine-Grained Partitioning (`arXiv:2611.06513`, 2026-11)**  
* **核心贡献**：针对紧耦合统一内存异构硬件，在初始化期通过 Profiling \+ 动态规划搜索算子级最优切分策略，支持跨计算单元的细粒度算子编排与分段编译，全面覆盖稠密、稀疏 MoE 及混合状态空间模型（SSM）。  
  * **论文直链**：[HELIX Paper PDF (arXiv:2611.06513)](https://arxiv.org/pdf/2611.06513)  
* **HeteroMosaic: Exposing and Exploiting Heterogeneous Execution Opportunities for Energy-Efficient Edge LLM Inference (`arXiv:2607.12839`, MICRO 2026\)**  
  * **核心贡献**：面向统一内存端侧 SoC（CPU \+ GPU \+ NPU）的异构协同执行框架，挖掘跨计算单元的并行执行窗口，降低同步等待与总线闲置能耗。  
  * **论文直链**：[HeteroMosaic Paper PDF (arXiv:2607.12839)](https://arxiv.org/pdf/2607.12839)  
* **EdgePace: Deadline- and Freshness-Aware LLM Scheduling on Unified-Memory Platforms (`arXiv:2610.37307`, 2026-10)**  
  * **核心贡献**：解决统一内存平台上后台 LLM 推理（尤其是 Memory-bound 的 Decode 阶段）抢占内存总线导致前台高优先级任务卡顿的问题；通过硬件 PMU 监控总线竞争风险，在安全子层边界动态控制推理准入与暂停。  
  * **论文直链**：[EdgePace Paper PDF (arXiv:2610.37307)](https://arxiv.org/pdf/2610.37307)  
* **PhaseGate: Phase-Aware CPU Retrieval Scheduling for On-Device LLMs on Unified Memory (`arXiv:2610.04537`, 2026-10，含 M2 Pro 实测)**  
  * **核心贡献**：直接在 M2、M2 Pro 和 M4 上实测本地 Agent/RAG 场景下的内存总线冲突，揭示 CPU 检索对 GPU Prefill（Compute-bound）影响极小但严重拖慢 Decode（Memory-bound）的不对称规律，据此提出阶段感知的 CPU 检索并发调度器。  
  * **论文与源码直链**：[PhaseGate Paper PDF (arXiv:2610.04537)](https://arxiv.org/pdf/2610.04537) ｜ [SeoyoonYum/PhaseGate GitHub](https://github.com/SeoyoonYum/PhaseGate)  
* **llm.npu: Fast On-device LLM Inference with NPUs (`ASPLOS 2025` / `arXiv:2407.05858`)**  
  * **核心贡献**：端侧 NPU+CPU/GPU 异构推理的奠基性顶会工作，提出分块共享静态图（Chunk-Sharing Graphs）、CPU/GPU 并行影子离群值执行（Shadow Outlier Execution）及跨单元乱序子图调度，并附完整 C++ 开源实现。  
  * **论文与源码直链**：[llm.npu Paper PDF (arXiv:2407.05858)](https://arxiv.org/pdf/2407.05858) ｜ [UbiquitousLearning/mllm GitHub](https://github.com/UbiquitousLearning/mllm)  
* **PowerInfer-2: Fast Large Language Model Inference on a Smartphone (`arXiv:2406.06282`, 2024\)**  
  * **核心贡献**：利用统一内存移动端设备的激活稀疏性，将高频激活稠密热神经元调度至 NPU/GPU 发挥矩阵算力，稀疏冷神经元留在 CPU 侧共享内存动态计算，结合细粒度神经元簇 I/O 流水线。  
  * **论文直链**：[PowerInfer-2 Paper PDF (arXiv:2406.06282)](https://arxiv.org/pdf/2406.06282)  
* **Empowering Hybrid Attention Models on NPUs (`arXiv:2609.32114`, 2026-09)**  
  * **核心贡献**：研究如何将混合线性注意力（Linear Attention）与标准 Softmax 注意力模型在统一内存平台的 NPU 与 CPU/GPU 之间进行算子切分，解决循环状态更新的内存瓶颈。  
  * **论文直链**：[Hybrid Attention on NPUs PDF (arXiv:2609.32114)](https://arxiv.org/pdf/2609.32114)  
* **HAWK: Heterogeneity-Aware KV Cache Transfer for Efficient GPU-NPU Disaggregation (`arXiv:2610.29873`, 2026-10)**  
  * **核心贡献**：探索 GPU Prefill / NPU Decode 异构分离架构，专门解决 GPU 行主序与 NPU 5D 分块通道打包布局不匹配的问题，实现统一内存下 KV Cache 的零中转共享。  
  * **论文直链**：[HAWK Paper PDF (arXiv:2610.29873)](https://arxiv.org/pdf/2610.29873)  
* **Rethinking DVFS for Mobile LLMs: Unified Energy-Aware Scheduling with CORE (`MLSys 2026` / `arXiv:2610.35309`)**  
  * **核心贡献**：分析统一内存 SoC 在 LLM 推理期间的动态调频策略，实证 Memory-bound Decode 阶段锁高频的功耗浪费，提出挂钩内存控制器利用率的阶段感知调频机制。  
  * **论文直链**：[CORE Paper PDF (arXiv:2610.35309)](https://arxiv.org/pdf/2610.35309)  
* **Beyond Prefill-Decode Disaggregation: Dissecting LLM Inference for Heterogeneous NPU-PIM Systems / DOPS (`arXiv:2607.25498`, 2026-07)**  
  * **核心贡献**：打破粗粒度 Prefill/Decode 阶段切分，将异构加速器上的算子放置与主存权重排布（Weight Layout）联合建模，通过动态调度器 Bifocal 与权重布局仲裁器优化端到端延迟。  
  * **论文直链**：[DOPS Paper PDF (arXiv:2607.25498)](https://arxiv.org/pdf/2607.25498)  
* **StrataFlux: Memory-Hierarchy-Native Low-Bit LLM Inference (`arXiv:2611.08363`, 2026-11)**  
  * **核心贡献**：面向统一内存与多层存储层级（RAM \+ SSD）的低比特推理架构，提出选择性精度流式传输（Selective Precision Streaming），在统一内存驻留紧凑低比特权重的基础上，按需异步补充关键通道/Token 的高比特残差以兼顾速度与精度。  
  * **论文直链**：[StrataFlux Paper PDF (arXiv:2611.08363)](https://arxiv.org/pdf/2611.08363)  
* **omni-macos: On-Device Omni-Modal Search on Apple Silicon (`arXiv:2608.05543`, 2026-09)**  
  * **核心贡献**：直接基于 Apple Silicon 与 Metal 栈构建的本地全模态检索引擎系统论文，深入剖析在统一内存池下 CPU、GPU 与框架缓存共享预算时的张量混合精度分配、Kernel 启动合并（Launch Merging）与尾部行裁剪优化。  
  * **论文直链**：[omni-macos Paper PDF (arXiv:2608.05543)](https://arxiv.org/pdf/2608.05543)
