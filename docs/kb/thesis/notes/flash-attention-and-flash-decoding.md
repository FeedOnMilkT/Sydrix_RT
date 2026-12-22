---
title: "FlashAttention-2、Flash-Decoding 与 FlashDecoding++：解码注意力的并行化思路"
slug: "flash-attention-and-flash-decoding"
source_drive_id: "local"
source_url: "https://arxiv.org/abs/2307.08691"
source_folder: "thesis"
drive_modified: "n/a"
last_synced: "2026-12-10T00:00:00+08:00"
tags: [flash-attention, flash-decoding, split-k, online-softmax, gqa, decode, metal, p2]
summary: "FlashAttention-2 的分块与在线 softmax、Flash-Decoding 沿 KV 维度的 split-K 与 LSE 归约、FlashDecoding++ 的统一最大值，并对照 Sydrix_RT 当前单 simdgroup 注意力内核给出 P2 设计启示。"
---

# FlashAttention-2 / Flash-Decoding / FlashDecoding++ 阅读笔记

> 用途：为 P2 的 decode 注意力内核设计提供依据，见 [`development-plan.md`](../../../dev/development-plan.md) 的 P2 节。
> 约定：未标「推测」的陈述来自下列来源；Sydrix_RT 的代码事实来自仓库文件，并注明路径。

## 1. 来源

1. FlashAttention-2，arXiv:2307.08691，<https://arxiv.org/abs/2307.08691>（HTML: <https://arxiv.org/html/2307.08691>），读取成功。
2. Flash-Decoding，Tri Dao、Daniel Haziza、Francisco Massa、Grigory Sizov，2023-10-12，<https://crfm.stanford.edu/2023/10/12/flashdecoding.html>，读取成功（未使用 PyTorch 镜像）。
3. FlashDecoding++，arXiv:2311.01282，<https://arxiv.org/abs/2311.01282>（HTML: <https://arxiv.org/html/2311.01282>），读取成功，只摘取单 batch decode 相关部分。

注意：以上内容经 WebFetch 工具读取，页面由小模型转述，不是逐字原文。公式和数字已按转述内容记录，写入 ADR 或对外引用前应对照原文复核。来源 2 没有说明 end-to-end 实验所用的 GPU。

## 2. FlashAttention-2 要点（与 prefill 相关的部分）

- **并行维度**：前向外层循环遍历 Q 的行块（Alg. 1 第 3 行），每个行块分给一个 thread block，块间无通信。相比 FA1 的 batch × head 并行，FA2 增加了序列长度维度的并行（§3.2）。
- **warp 划分**：FA1 把 K、V 切给各 warp（split-K），需要 shared memory 中间结果和同步。FA2 改为把 Q 切给各 warp，所有 warp 共享同一份 K、V，各算输出的一段，warp 之间无需通信（§3.3）。
- **分块**：Q 切成 `T_r` 个 `B_r x d` 块，K、V 切成 `T_c` 个 `B_c x d` 块。内层循环每次把一个 K_j、V_j 块装入片上，S_ij = Q_i K_j^T 和概率块只存在片上，不写回 HBM（§2.3.1，Alg. 1）。
- **在线 softmax**：每行维护 running max `m` 和 running sum `l`。新块到来时：`m' = max(m, rowmax(S))`，`l' = exp(m - m') * l + rowsum(exp(S - m'))`，累加器 `O' = exp(m - m') * O + exp(S - m') V`。
- **延迟重缩放（deferred rescaling）**：累加器在循环中保持未归一化，循环结束后只除一次 `l`（§3.1.1）。论文的动机是减少非 matmul 的 FLOP。反向只保存每行的 `L = m + log(l)`（§3.1.1）。
- **为什么 decode 用不上 FA2 的并行轴**：FA2 的并行轴是 Q 行块。decode 时 query 长度为 1，即 `T_r = 1`，只剩 batch × head 一个并行轴（推测，结合 Flash-Decoding 的论述）。
- **与 GQA 的关系**：§3.1.2 提到 MQA/GQA 时，多个 query head 共享同一组 K/V。GQA 组内的 query head 可以看作一个 Q 块，共享 K/V 的加载（推测，这是把 FA2 思路套到本引擎上的做法）。

## 3. Flash-Decoding 要点

- **问题**：decode 每步只有 1 个 query token。FlashAttention 只在 batch 和 query 块上并行，batch=1 时 SM 没有足够的工作量。页面给出：batch=1 时 FlashAttention 只用到 A100 的不到 1%。上下文越长，为放进显存所需的 batch 越小，问题越严重。
- **做法**：沿 KV 序列长度增加并行维度，分三步：
  1. split：把 K、V 切成若干 chunk。页面称这一步不涉及 GPU 运算，chunk 只是原张量的视图。
  2. 每个 chunk 独立计算注意力，输出该 chunk 的部分输出，加上每行一个标量 log-sum-exp（LSE）。
  3. reduce：用各 chunk 的 LSE 对部分输出加权合并，结果与完整注意力一致，这一步开销很小。
- **chunk 大小**：页面没有说明如何选择。
- **报告的结果与条件**：
  - CodeLlama-34B 端到端解码，序列长度 512 到 64k，batch=1：长序列上最多 8 倍吞吐（页面未说明 GPU）。
  - 注意力微基准，A100，f16，batch=1，16 个 query head、head dim 128、2 个 KV head（对应 CodeLlama-34B 4 卡切分）：注意力耗时在 32k 内基本不随序列长度增长，64k 时接近不变；相对 FlashAttention 最多快 50 倍。「50 倍」是对比未切分的 FlashAttention，不是对比其他 decode 实现。

## 4. FlashDecoding++ 要点（只摘取 decode 相关部分）

- **统一最大值（unified max）**：所有部分 softmax 共享一个固定缩放因子 `phi`。softmax 对任意实数 `phi` 都不变（分子分母同时约掉），因此各部分可以独立计算，最后求和并做一次除法，中间不需要像 FA 那样做同步重缩放（§3，Eq. 3-4）。
- **何时安全**：`phi` 偏小会使 `exp(x - phi)` 在 float32 下溢出，偏大则下溢、丢失精度。论文在 Llama2-7B 上统计到超过 99.99% 的元素落在 (-16.8, 6.5) 区间，取 `phi = a`（区间下界）（§3）。OPT-6.7B 的范围过大，不适用（Fig. 5）。
- **回退**：若某个向量的 `x_i - phi` 落在 (a, b) 之外，该向量停止异步计算，改用 FA / Flash-Decoding 的同步部分 softmax 重算。论文认为在观察到的分布下开销可忽略（§3，Fig. 4(b)）。
- **单 batch decode 的线性层**：M=1 时线性层变为 GEMV。论文用离线 profile 为每个 [N, K] 形状找拐点 M1、M2，运行时查表选择 FastGEMV 或 Tensor Core 路径（§5）。这与本仓库的 GEMV 派发阈值有关，但不属于注意力内核本身。

## 5. 对 Sydrix_RT 的启示

### 5.1 现状（代码事实）

- `engine/shaders/attention/k_attention.metal`：一个 threadgroup（1 个 simdgroup，32 lane）处理一个 (head, query token)。K 按 32 个一组扫描，每个 lane 负责一个 key 的点积，做在线 softmax，再用 `simd_shuffle` 广播概率并累加 V。整段历史上下文串行扫描，没有沿 KV 维度的并行。注释写明它是 prefill 与 decode 共用的 P1 基线。
- GQA 组大小为 4（`g = h / (n_heads / n_kv_heads)`）。同一 KV head 对应的 4 个 query head 各自独立读取同一份 K/V。推测：这使 KV 的设备内存读取量最多放大 4 倍，实际取决于 cache 命中。
- 读取方式：K 的读取中，相邻 lane 相隔一整行（`head_dim x 2` 字节），访问不合并；V 的读取中，lane 之间地址连续，是合并的。推测：K 的非合并读取会拖慢 decode，需要实测。
- decode 时的并行度：grid 为 (n_heads, 1)，即 32 个 threadgroup、32 个 simdgroup。推测：在 16 核 GPU 上这个并行度远不足以占满硬件。

### 5.2 数据量与带宽上限（Qwen3-4B：32 个 query head、8 个 KV head、head_dim 128、36 层）

- 每个上下文 token、每层的 K+V 为 `2 x 8 x 128 x 2 B = 4 KiB`，36 层共 144 KiB。
- 按 192.5 GB/s 的理想值，每步 decode 读完整 KV 的时间：ctx=1K 约 0.78 ms，ctx=4K 约 3.1 ms，ctx=32K 约 25 ms（推测：只计一次读取，未计 GQA 放大）。
- 对照：`development-plan.md` 记录 4B 模型在 1.4K 上下文时只有 7 tok/s，约 143 ms/token。KV 的理想读取时间远小于此，所以瓶颈很可能不只是 KV 带宽。需要按 kernel 计时才能判断（推测）。

### 5.3 split-K 在 16 核 GPU 上能给出多少并行 item

推测的计算，以 32 个 query head 或 8 个 GQA 组为基数：

| 上下文 | chunk 大小 | 每层 chunk 数 | 按 query head 切（32 组） | 按 GQA 组切（8 组） |
| :--- | :--- | :--- | :--- | :--- |
| 1K | 256 | 4 | 128 | 32 |
| 4K | 256 | 16 | 512 | 128 |
| 4K | 512 | 8 | 256 | 64 |

- 目标是让 simdgroup 数量足以覆盖 16 个核的驻留能力。具体下限要靠实测确定，不能凭推测定。
- 建议：chunk 数由目标并行度反推，并保证每个 chunk 至少 128 个 key，避免 reduce 开销占比过大。chunk 大小取 32 的倍数。

### 5.4 GQA 组内共享 K/V 加载

- 让一个 threadgroup 处理一个 KV head 对应的全部 4 个 query head。每个 lane 在寄存器中持有 4 组 `acc`（每组 head_dim/32 = 4 个 float）和 4 对 `(m, l)`，共 16 个 float 加 8 个标量。寄存器压力可接受（推测）。
- 每个 K/V 块只读一次，供 4 个 head 复用，KV 读取量降为原来的 1/4。代价是并行 item 数减为 1/4，需要靠 split-K 补回。
- 替代方案：一个 threadgroup 放 4 个 simdgroup，各负责 chunk 内的一段 key，组内用 threadgroup memory 合并。这样归约可以在 threadgroup 内完成（推测）。

### 5.5 chunk 大小与 reduce 步骤

- 部分结果缓冲：每个 (head, chunk) 存 head_dim 个 float 加 `m`、`l`。Qwen3-4B 在 max_ctx=8K、C=128 时，每层约 1 MB。该缓冲可在加载期预分配、所有层共用，与零分配原则一致（参见 [`basert-papers.md`](basert-papers.md) §2）。
- reduce 的三种做法（推测）：
  - (a) 单独一个 dispatch 做 reduce：实现简单，但每层多一次派发，36 层共 36 次额外派发。需要确认同一 encoder 内的 barrier 语义。
  - (b) 最后完成的 threadgroup 用原子计数器做 reduce：省一次派发，但需要设备内存 fence 和计数器复位，实现复杂。
  - (c) 与下一个算子融合：实现复杂度最高，收益待测。
- 初版建议用 (a)，再用实测的派发开销决定是否改为 (b)。

### 5.6 滑动窗口起点参数（Mellum，P5）

- 在 `SdxAttentionParams` 中增加 `kv_begin` 字段，取值 `max(0, last + 1 - W)`。chunk 网格只覆盖 `[kv_begin, last]`。full attention 时 `kv_begin = 0`，对性能没有影响。
- `SdxAttentionParams` 的定义本次未读，字段需在 `engine/shaders/common/sdx_shared.h` 中确认。

### 5.7 unified max（FlashDecoding++）

- 第一版不采用。原因：安全性依赖模型的 score 分布，需要先在 Qwen3 的 golden 测试样本上统计 `x - phi` 的范围（推测）。
- 若采用：回退路径就是当前的在线 softmax，即 P1 内核的行为，数值对拍结果不变。
- 收益点：若 unified max 成立，各 chunk 的结果可以直接相加，reduce 可能简化为求和，甚至可以用原子加替代 reduce pass（推测，依赖 Metal 的 float 原子操作支持，需要验证）。

### 5.8 需要测量的指标

1. 每层 attention kernel 的 GPU 耗时（用 command buffer 的 GPU 时间戳或 counter sample），按 ctx = 512 / 1K / 2K / 4K / 8K / 16K 画曲线。换算有效带宽 = KV 字节数 / 耗时，与 192.5 GB/s 比较。P2 退出标准要求 decode 有效带宽 >= 75%，即约 144 GB/s。
2. 整体 decode tok/s 及 attention 占比，并区分 KV 读取、K 非合并读取、派发开销三项。
3. split-K 与单遍内核的数值差：f32 下的最大绝对误差，并通过 golden 对拍。
4. prefill pp128 / pp512 / pp2048 的耗时，因为 prefill 同样使用这个内核。
5. 派发开销：36 次额外 reduce 派发占总耗时的比例。
