---
title: "Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon"
slug: "apple-silicon-inference-optimizations"
source_drive_id: "local"
source_url: "https://arxiv.org/abs/2610.31479"
source_folder: "thesis"
drive_modified: "n/a"
last_synced: "2026-12-10T00:00:00+08:00"
tags: [apple-silicon, metal, mlx, kv-cache, speculative-decoding, quantization, kernel-porting, m2-pro, p2]
summary: "arXiv:2610.31479 在 M2、M2 Pro、M3 Ultra、M4 Pro 上实测四类推理优化：KV 剪枝与前缀复用有收益，投机解码在本文设置下 E2E 全部为负，CUDA 内核移植只部分成立，量化收益取决于芯片带宽余量；全文已读。"
---

# Apple Silicon 推理优化适用性评测：论文阅读笔记

> 来源：arXiv:2610.31479v1（2026-10-22 提交，cs.LG / cs.DC，CC BY 4.0）。全文通过 PDF 读取（HTML 版本返回 404）。PDF 文本由本地解析得到，上标、乘号、部分 % 与小数点丢失，下文数字已按上下文还原；标注「还原」的数字需对照原文核实。
> 用途：P2（GPU 性能）优先级的参考，见 [`development-plan.md`](../../../dev/development-plan.md)；与 [`basert-papers.md`](basert-papers.md) 对照阅读。
> 「推测」为笔者的推断，不是论文结论。

## 1. 来源与实验环境

- 作者：MacPaw AI&Research 等 8 人（Kyiv）。评测对象是 batch 1、统一内存的单用户场景，并附 RTX 4090 对照。
- 设备：M2、M2 Pro、M3 Ultra、M4 Pro 四台；投机解码补充实验另有 M3 Max、M3 Pro；RTX 4090 为对照。
- 正文中未找到各芯片的内存容量、GPU 核数、macOS 版本。
- 框架与版本：MLX、MLX-LM、llama.cpp 均未给版本号（llama.cpp 引用访问日期 2026-09-04）；KVPress 访问日期 2026-08-19；KV 剪枝经 Transformers 以 bf16 运行；RTX 对照为 PyTorch 2.13、CUDA 13.2、vLLM。
- 模型：Qwen3-4B（MLX 4-bit 与 BF16）、Qwen3-8B-4bit、Qwen3-0.6B-4bit（投机草稿）、Qwen3-4B-Instruct-2507（剪枝，bf16）、LFM2.5-2.6B、LFM2.5-1.2B、LFM2.5-8B-A1B（混合 / MoE；量化研究只用它）、gemma-3-4b-it-4bit 与 granite-4.0-h-micro-4bit（仅算缓存占用）。
- 量化：MLX 4-bit（affine、DWQ、MXFP4、NVFP4）与 W8；GGUF Q8_0、Q6_K、Q5_K_M、Q4_K_M、Q4_0；RTN-Asym；QuaRot + GPTQ（Asym / Sym / Mixed）。
- 投机草稿：Classic 用 Qwen3-0.6B-4bit；EAGLE-3 用 AngelSlim/Qwen3-4B_eagle3；DFlash 用 z-lab/Qwen3-4B-DFlash-b16；DDTree 与 DFlash 共用 block drafter。
- 负载：投机为 100 条对话，平均 prefill 约 1,776 token、输出约 54–62 token，贪心，上限 512；量化为 1,024 prompt / 512 生成（长）与 512 / 256（短）；内核 decode 生成 256 或 512。

## 2. 逐项结论

### 2.1 KV cache 剪枝与持久前缀复用

- 方法：SnapKV、KNorm、StreamingLLM、TOVA、ExpectedAttention、FastKVzip，压缩比 0.5–0.75。论文明确未评估输出质量。
- Qwen3-4B-Instruct-2507，4,096 上下文，256 输出：ExpectedAttention 在 M2 Pro 为 1.75×、M3 Ultra 1.61×、M4 Pro 1.72×、RTX 4090 0.98×；SnapKV 等三者在 Apple 上 1.36–1.50×，RTX 4090 上 0.99–1.02×；FastKVzip 在所有设备都低于 1（0.28–0.96）。512 上下文时 Apple 最高仅 1.24×。
- 峰值内存：512 上下文下剪枝可使峰值内存最多上升 155.5%（Qwen），作者归因于临时打分与压缩分配。
- 作者解释：收益取决于被剪掉的 attention 工作量占比，输出越长、上下文越长越明显；因跨平台 baseline 不同，作者称无法单独归因于硬件。
- 前缀复用（Figure 1c，Qwen3-4B，MLX-LM 持久缓存）：多轮对话的 wall time 在后期轮次下降 33%、42%、57%（Table 1 写作第 9 轮 57%）。作者说节省来自避免重复 prefill，不提升稳态 decode。

### 2.2 投机解码

- 方法：Classic、N-gram、Cascade-n-gram、EAGLE-3、DFlash、DDTree，均在 MLX、batch 1 上运行；主比较为 M2 Pro 与 M3 Ultra 上的 4-bit 与 BF16 Qwen3-4B。
- M2 Pro，4-bit 目标：decode 下降 25.2%（N-gram）至 69.8%（DFlash）；E2E 下降 5.5%（N-gram，最接近持平）至 32.5%（DFlash）。Classic 的 decode 从 56.65 降到 31.86 tok/s。
- M2 Pro，BF16 目标：只有 Classic 的 decode 为正（+1.1%），E2E 为 -13.8%。
- 作者解释：一轮的「草稿 + 验证 + 提交」成本必须小于一次自回归步，decode 才加速；本文 prompt 长、输出短，prefill 占比大且不被加速；草稿与验证路径（自定义 mask、KV 更新、同步）的额外开销抵消了接受长度的收益。
- 少数正例（表 2）：M3 Max 上 N-gram decode +13.0%；M3 Pro 上 DDTree BF16 E2E +15.5%。同一方法在 M4 Pro 上 DFlash E2E 慢约 15%，正例不稳定。
- 8B 补充实验（Table 19）：没有任何方法达到 E2E 正收益。

### 2.3 CUDA 内核移植到 Metal

作者把每个机制分为 TRANSFERS（可移植）、HW-GAP（缺硬件指令）、RUNTIME（需先测运行时）、N/A（依赖负载）四类。

- Marlin 式 W4 GEMM：寄存器内反量化、group factoring、离线重排可移植；异步拷贝因公开 MSL 不可用而为 HW-GAP；M=1 时矩阵单元无用，无收益。M=2–8 的小批路径在 Qwen3-4B/8B 上约 1.09–1.20×；Table 4 中 verify M=8 的比值为 1.13–1.14×（还原）。
- FlashInfer 式 decode attention（在线 softmax、split-KV、零拷贝 cache 视图）：在线 softmax 与 split-KV 可移植。Qwen3-4B 端到端 decode：M4 Pro 从 1.02× 升到 16k 上下文的 1.20×；M2 从 1.02× 降到 16k 的 0.97×。作者认为 split-KV 的第二次派发与 partials 读写有固定成本，只在单个 query 占不满 GPU 时划算；因此按芯片实测表决定是否启用，未测芯片保持 stock MLX。
- MoE gather：不排序、不分组，只把专家权重基址做一次间接寻址。四台 Apple 设备都有 decode 收益（图 7c，还原范围：M2 约 1.03–1.05×，M2 Pro 约 1.09–1.12×，M4 Pro 约 1.05–1.10×，M3 Ultra 约 1.10–1.12×）。Table 1 写作「+312%」，正文未说明口径。
- 融合与派发数（主要在 M4 Pro，MLX）：作者认为派发边界几乎免费，字节流量才是主导。融合 add + RMSNorm（少一遍读写）+1% 至 +1.8%；把整个 MoE block 融为一次派发则为负；conv mixer 由 6 个算子合为 1 个仅 +1–7%，且只在短上下文。megakernel 在 Metal 上缺少可靠的 grid 级同步保证，作者不认为它是稳健的优化。
- 4-bit KV cache（Table 10，设备未明确）：2k 以下 decode 1.17–1.37×。

### 2.4 训练后量化（LFM2.5-8B-A1B）

- 带宽余量决定收益。Q8_0 到 Q4_0 的 decode 增益：M2 Pro +63.7%，RTX 4090 +38.2%，M3 Ultra +20.4%。Prefill 偏计算受限：MLX 从 8-bit 到 4-bit 的 prefill 只增加 2–7%。
- GGUF 的 k-quant 在两台 Apple 芯片上 prefill 都慢于 Q8_0（M2 Pro 最多约 17%），RTX 4090 上基本没有这一现象；只有 Q4_0 的 prefill 超过 Q8_0。
- QuaRot 在 weight-only 设定下是纯开销：decode 降 2.4–4.2%，且没有低精度激活内核可以吃掉旋转的收益；IFBench 质量也下降。
- 最佳 runtime 因芯片而异：M2 Pro 上 GGUF Q4_0 的 prefill、decode、E2E 全部领先；M3 Ultra 上 MLX-W4-Affine 的 decode 略高。

## 3. M2 Pro 相关数据

长场景（1,024 prompt / 512 生成），Table 15，单位 tok/s，TTFT 单位 ms：

| 方法 | TTFT | Prefill | Decode | E2E |
| :--- | ---: | ---: | ---: | ---: |
| GGUF-Q8_0 | 914.6 | 1,120 | 79.0 | 69.3 |
| GGUF-Q4_K_M | 989.7 | 1,035 | 109.9 | 90.8 |
| GGUF-Q4_0 | 868.1 | 1,180 | 129.3 | 106.2 |
| MLX-W8 | 1,901.3 | 539 | 84.0 | 63.8 |
| MLX-W4-Affine | 1,862.1 | 550 | 119.8 | 82.7 |
| RTN-Asym (MLX) | 1,714 | 597 | 113.4 | 82.3 |
| QR+GPTQ-Asym (MLX) | 1,733.9 | 591 | 110.3 | 80.2 |

其他 M2 Pro 数据：

- 投机（Qwen3-4B，MLX，短 prompt 对话）：4-bit 自回归 decode 约 56.7 tok/s；BF16 约 21.0 tok/s。
- 短场景（512 / 256）：GGUF-Q4_0 decode 130.6，Q8_0 79.1，MLX-W4-Affine 121.5（Table 20）。
- KV 剪枝（4,096 上下文）：ExpectedAttention 1.75×；SnapKV 等 1.36–1.50×。
- Split-KV（LFM2.5-8B-A1B，仅 attention 内核，Table 7）：16k 上下文约损失 5.7%，依赖链气泡 24.0%（M2 为 1.7% 与 7.0%）。
- 论文采用的 M2 Pro 标称带宽为 200 GB/s。

## 4. 局限

作者自述：

- 只测单请求，没有多请求服务和连续批处理；批处理留作未来工作。
- KV 剪枝未做任务质量评测。
- megakernel 只在一个模型、一台芯片（M4 Pro）上研究。
- 投机各方法混用 MLX 与 PyTorch 实现，作者明确说这不是受控排名；以 Qwen3-4B 为主。
- 量化只做 weight-only，且只用一个 MoE 混合模型。

笔者补充（推测）：

- 缺少内存容量、GPU 核数、macOS 与 MLX 版本，结果难以在其他 Mac 上复现。
- 没有稠密 4B 模型在 M2 Pro 上的 prefill 数据，无法直接对照我们约 65 tok/s 的 prefill。
- 没有 ANE、功耗、温度、后台行为的数据。
- 部分 GB/s 数值（如正文的 440 GB/s）与所标设备的标称带宽对不上，无法确认对应芯片，不作为对标数据。
- 没有测量每 token 的 CPU 同步与 CPU 采样，而这正是我们的主要问题之一。

## 5. 对 Sydrix_RT 的启示（P2）

我们的 P1 数据（M2 Pro）：Qwen3-4B q4_k_m decode 14.9 tok/s（短上下文，约 37 GB/s 有效带宽，实测峰值 192 GB/s）；decode 随上下文线性下降；prefill 约 65 tok/s；每层约 14 次派发；每 token 一次 CPU 同步与 CPU 采样；单会话 LCP KV 复用已实现。

- 带宽利用率（推测，口径不完全一致）：论文 MLX 的 Qwen3-4B BF16 decode 21.0 tok/s，按约 8 GB 权重估算约 170 GB/s；4-bit 56.7 tok/s，按约 2.2 GB 估算约 120–130 GB/s。我们 37 GB/s 远低于这一参照，因此 P2 第一项应是逐内核测带宽利用率。这与论文「字节流量主导」的结论一致，确认了优先级。
- 派发数（修正）：论文显示减少派发次数本身收益很小。因此每层 14 次派发不必是首要目标（推测）；但每 token CPU 同步是论文没测的独立问题，仍需单独处理（推测）。融合应优先选减少读写字节的组合，如 add + RMSNorm。
- Split-KV（修正）：论文在 M2 与 M2 Pro 上发现 split-KV 随上下文增长反而有损失。「缺少 split-K」不能直接当作已知瓶颈去修。推测：我们 decode 随上下文下降更可能来自每头串行读 KV 或 KV 布局，应先测来源，再按芯片实测阈值决定是否启用 split-K。
- GEMM 与 prefill（确认）：论文证明 M=1 的 GEMV 接近带宽上限，M>1 需要「反量化一次、多行复用」的小批路径。我们 prefill 仍走 GEMV 复用，因此 GEMM 路径应提前（推测）；论文没有稠密模型 prefill 数据，无法定量。
- 前缀复用（确认）：论文报告多轮 wall time 下降 33–57%，主要来自避免 prefill。我们的单会话 LCP 已覆盖这一路径；因为我们的 prefill 慢，复用收益可能比论文更大（推测）。多会话与缓存持久化可作为后续项。
- 投机解码（确认并降级）：M2 Pro 上六种方法 E2E 全为负（-5.5% 至 -32.5%），负载又接近我们的对话场景。BaseRT 笔记中的 MTP 投机应放在 P2 后段，待 decode 与 prefill 修好再评估（推测）。
- 量化格式（新增对照）：LFM2.5-8B-A1B 在 M2 Pro 上 GGUF Q4_0 的 decode 比 Q4_K_M 高约 15%（129.3 对 109.9），prefill 也更快。我们 P1 用 q4_k_m，建议 P2 基准加入 q4_0 对照，并自测质量；论文的 MMLU / IFBench 数值本笔记未逐项核对（推测）。
- 权重旋转（不纳入）：没有低精度激活内核时 QuaRot 为负收益，P2 不做。

修正后的 P2 顺序（推测）：

1. 逐内核带宽剖析，把 M=1 的 GEMV 与 attention 推向 M2 Pro 带宽上限。
2. 去掉每 token CPU 同步，采样移到 GPU。
3. 长上下文 attention：先测后改，按芯片决定 split-KV 阈值。
4. GEMM（M>1）路径，同时服务 prefill 与后续投机验证。
5. 前缀复用扩展到多会话；投机解码最后。
