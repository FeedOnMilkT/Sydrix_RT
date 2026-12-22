---
title: "KV cache 换出到 SSD：四篇论文与 Sydrix_RT 的取舍"
slug: "kv-cache-ssd-offload"
source_drive_id: "local"
source_url: "https://arxiv.org/abs/2511.11907"
source_folder: "thesis"
drive_modified: "n/a"
last_synced: "2026-12-22T00:00:00+08:00"
tags: [kv-cache, ssd, offload, session-persistence, resource-governor, p4]
summary: "KVSwap（解码中按需读盘）、Agent Memory（Apple Silicon 上整段存取会话 KV）、CachedAttention（闲置会话分层存放）、Gandalf（SSD 写寿命），加上本机 SSD 实测：整段存取闲置会话收益约 50 倍，解码中从 SSD 流式读 KV 不划算；建议放在 P4。"
---

# KV cache 换出到 SSD

> 状态：调研。设计决策见 [ADR-009](../../decisions/adr-009-kv-session-store.md)，两者不一致时以 ADR 为准。
> 前三篇经 WebFetch 由小模型转述，部分章节只有摘要；引用数字前应对照原文复核。Gandalf 是从 PDF 提取的原文，只读了摘要、引言和第 2 节。

## 1. 来源

| 论文 | 做法 | 关键数字（作者自测） |
| :--- | :--- | :--- |
| KVSwap，arXiv:2511.11907 | **解码中**换出：全量 KV 在盘上，内存只留低秩 K 索引，预测下一层要用的条目并预取 | Jetson Orin + NVMe 1.8 GB/s，LLaMA3-8B，16K，单 batch：6.93 tok/s（全在内存的 vLLM 为 9.69）；RULER 平均 −2.6%。全量读盘的 FlexGen 只有 0.8 tok/s |
| Agent Memory，arXiv:2603.04428 | **会话间**换出：每个 agent 的 KV 以 4 bit 存成文件，恢复时整段读回 | M4 Pro，Llama 3.1 8B，4K：冷启动首 token 10235 ms，从盘恢复 290 ms；4 bit KV 体积为 FP16 的 28%，困惑度 −0.7% ~ +3.0% |
| CachedAttention，arXiv:2403.19708（ATC'24） | **会话间**换出：会话闲置时存到 DRAM / SSD，恢复时按层预读，边读边算；保存与计算并行 | 首 token 时间最多降 87%；按层预读让 prefill 时间降 61% |
| Gandalf，arXiv:2610.30791 | 关注 **SSD 写寿命**：只让会被反复用到的全注意力 KV 进 SSD；滑窗 / 线性注意力状态只用一次，留在内存 | 数据中心负载下 SSD 寿命不到 1 年，按类型准入平均延长 7.3 倍 |

## 2. 本机的账（M2 Pro 16 GB，Qwen3-4B，f16 KV）

- KV 大小：36 层 × 2 × 1024 × 2 字节 = **147 KB / token**。4K 上下文 0.60 GB，12.6K 上下文（stress 里自动截短后的值）1.86 GB。
- SSD 实测（2026-12-22，1 GiB 顺序读写，`F_NOCACHE`）：**读 3.2 GB/s，写 1.7 GB/s**（写带 `F_FULLFSYNC`）。单次小样本，未测长时间持续写。

| 4K token 的 KV | 时间 |
| :--- | :--- |
| 重新 prefill（按 pp512 的 465 tok/s；更长时更慢） | ≥ 8.8 s |
| 从 SSD 读回（估算） | 约 0.19 s |
| 写到 SSD（估算） | 约 0.36 s |

- **整段存取闲置会话：读回比重算快约 50 倍。** 而且我们的 L3 目前是直接丢弃 KV，代价正是上表第一行。
- **解码中每步全量读盘：不划算。** 每生成一个 token 都要用到全部历史 KV，4K 上下文时光读盘就要 0.19 s，上限约 5 tok/s，而现在是 58.7 tok/s。KVSwap 用选择性读取缓解，但有精度损失，与我们「无损、与 HF 逐 token 一致」的要求冲突。

## 3. 建议

**主体放在 P4（资源调控器）**，不进 P2：P2.4 的性能门槛还没全过，而这件事不影响单会话的解码速度。它应当在 P5 之前完成，因为 12B MoE 权重约 7 GB，留给 KV 的内存最紧。

1. **P4a 会话存取。** `StatePool` 按层把 `[0, n_tokens)` 的 KV 写到 `$SYDRIX_HOME/cache/`，恢复时读回。文件头记录模型文件标识、KV 布局与 dtype、token 序列；任何一项不符就作废重算。用 `pread` / `pwrite` + `F_NOCACHE` 直接读写共享 buffer，不经页缓存，否则换出本身会占用内存。
2. **P4b 接入看门狗：早写、晚丢。** 压力为 critical 时再写 1–2 GB 需要约 1 s，来不及也不安全。所以在会话闲置或 L1 时就写好增量，L3 只丢弃已经写过的部分；没写过的照旧直接丢弃重算。
3. **P4c 省写入。** 只追加新 token 的 KV；短会话（重算不到约 1 s）不写；总量设上限，按最近使用淘汰。滑窗层和 SSM 状态（P5 / P6）按 Gandalf 的结论单独处理。
4. **与 KV 量化的关系。** P4 已计划 KV 精度分档。4 bit 能让体积和写入量都降到约 28%，但有损，所以先做 f16 无损存取，量化作为 companion 档位的选项。

**暂不做：** 解码中的流式换出（KVSwap 式）。等到确有「单个会话的 KV 就放不进内存」的需求时再评估。

**P4 的验收建议：** 恢复后的续写与未换出时逐 token 一致；4K 会话恢复 < 0.5 s；存取期间 swap 不增长；L3 释放仍在 1 s 内完成。

## 4. 隐私

KV 可以近似还原出对话内容，落盘等同于保存聊天记录：文件权限 0600，提供关闭开关和一键清除，默认是否开启由用户决定。
