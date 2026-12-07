---
title: "Heterogeneous inference papers: NPUMoE, HeteroMosaic, HELIX"
slug: "heterogeneous-papers"
source_drive_id: "local"
source_url: "https://arxiv.org/abs/2604.18788"
source_folder: "thesis"
drive_modified: "n/a"
last_synced: "2026-12-07T00:00:00+08:00"
tags: [heterogeneous, ane, npu, moe, roofline, placement, amd, apple-silicon]
summary: "异构推理三篇：NPUMoE（M2 上 ANE 跑 MoE，离线校准固定形状）、HeteroMosaic（AMD Ryzen AI，扩展 roofline + GEMM 切分 + trace 搜索）、HELIX（profiling + DP 算子放置）。"
---

# 异构推理论文笔记

> 来源：arXiv HTML 全文（2604.18788、2607.12839、2611.06513）。这份笔记不是从 Drive `thesis/` 同步来的。用途见 [`development-plan.md`](../../../dev/development-plan.md) §2.2、§5。
> 三篇都**没有在 M2 Pro 上测过**，结论要靠本机复现。

## 1. NPUMoE（arXiv:2604.18788）— Apple ANE 跑 MoE

- **平台**：M2 Max、M2 Ultra；Core ML。
- **离线校准**：在校准语料上统计每层专家的路由频次并排序 → 每个专家分到一个**静态容量等级**（`n_max ≈ r·B/E`，例：B=256、E=8、r=2 时为 64）→ 图的形状固定。
- **分组专家执行**：把多个专家打包成一个静态分组 FFN 图，减少调用次数。
- **负载感知驻留**：热专家组常驻 NPU，冷专家或小组回退到 CPU。
- **放置**：注意力（QKV、softmax、KV 更新）和专家 FFN 放 NPU；LayerNorm、mask、top-k 路由、scatter/gather 放 CPU；GPU 作为后备。
- **形状约束的处理**：分块 Prefill、按容量补零、离线编译图、形状取 2 的幂且是 16 的倍数、Linear 改写成 1×1 Conv2d、FP16。超出容量的 token 在运行期不能溢出到 CPU（Core ML 编译期就固定了放置），只能补零或按 L2 显著性剪掉。
- **结果**：Prefill 延迟降低 1.32–5.55×，能效提升 1.81–7.37×，精度损失 < 1.1%。GPU 比它快 1.26–5.4×，但能耗高 1.87–4.48×。
- **局限**：只做了 Prefill；padding 浪费约 32–37%；丢掉约 10–20% 的 token；图太大时回退 CPU。
- **我们的改进**：路由放在 Core ML 图外，超出容量的 token 和冷专家交给 GPU 的 Indexed GEMV，**不丢 token**。

## 2. HeteroMosaic（arXiv:2607.12839，MICRO 2026）— AMD 平台 + roofline

- **平台**：AMD Ryzen AI 7 350、Ryzen AI 9 HX 370、Ryzen AI Max+ 395（CPU + RDNA 3.5 iGPU + XDNA 2 NPU，统一内存）。
- **roofline**：从经典 `P = min(P_peak, B·I)` 出发，扩展成 **Gables 多加速器模型**，加入**共享带宽上限**和各单元的效率系数（NPU 约 0.4，iGPU 约 0.7）。作者把它定位为「解析目标」，不是端到端预测器。
- **技术**：
  - 因果并行 micro-batch：Prefill 分块之间通过 KV 依赖重叠执行。
  - 异构 GEMM 沿 M/K/N 维按比例切分，比例来自微基准。
  - 关键区间延迟整形；长 prompt 用非对称 micro-batch。
  - trace 引导的协同优化：每个改动都在机器上实测，只接受变快的。离线搜索约 8 小时/模型/设备。
- **运行时**：共享 buffer + 事件同步；专门的 NPU 管理线程负责合并请求。
- **结果**：相对 iGPU 基线最高 1.73×、相对 llama.cpp 最高 2.05×；收益主要来自 **Prefill**，**Decode 持平或略差**。摘要里的能耗结论需要核对原文。

## 3. HELIX（arXiv:2611.06513）— 算子级放置的 DP 搜索

- **平台**：H100/B200 实测 + DRAM-PIM、3DCIM 模拟器（与 Apple 无关）。
- **方法**：拦截 torch.fx 图 → 把算子分配给后端 → 同一后端的连续算子合并成子图 → 插入异步传输。
- **搜索**：在 stage DAG 上做 DP（含残差分叉的 frontier 状态 + 内存占用 Pareto 剪枝），代价来自逐设备 profiling 查表。Llama-8B 搜索约 16 ms。
- **roofline**：只用于模拟器和投影；作者认为 profiling 比 roofline 准。
- **借鉴**：Planner 的 DP 结构、以 profiling 为主 roofline 为辅、同后端算子合并子图。
