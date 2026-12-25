---
title: "P7 OKR：两个 4B 混合模型，解码贴着内存带宽"
slug: "p7-okr"
source: "local"
status: "draft"
updated: "2026-12-25"
tags: [p7, okr, qwen3.5, nemotron, delta-net, mamba2, performance, onboarding]
summary: "P7 接入 Qwen3.5-4B 和 Nemotron-3-Nano-4B 的努力方向：每个 token 要读完全部权重，解码的天花板是带宽；prefill 靠两个单元一起算；同时把接入模型这件事做成别人也能照着做的流程。P7 能否结束仍按开发计划的退出标准判。"
---

# P7 OKR：两个 4B 混合模型，解码贴着内存带宽

> 与 [P6 OKR](p6-okr.md) 相同：目标故意定在几乎达不到的地方，**P7 能否结束看[开发计划](development-plan.md)的退出标准，不看本文。** 分数只填实测值；没测就写没测。

## 天花板从哪来

M2 Pro 实测（[roofline](../kb/decisions/bench-roofline-m2pro.md)）：GPU 矩阵 5.62 TFLOPS，ANE 8.73 TFLOPS，GPU 读带宽 192.9 GB/s。

这两个模型是稠密的，和前两个 MoE 不同：每生成一个 token 都要把全部权重读一遍，所以解码几乎只由带宽决定，prefill 每个 token 的计算量也是 Ling 的 3.5–4 倍。

| | Qwen3.5-4B | Nemotron-3-Nano-4B |
| :--- | ---: | ---: |
| 层 | 32：24 层 gated delta net，8 层注意力 | 42：21 层 Mamba-2，17 层 MLP，4 层注意力 |
| 每个 token 读的权重（q4_k_m） | 2730 MB | 2547 MB |
| 每个 token 读写的循环状态 | 2 × 50 MB | 2 × 83 MB |
| prefill 每个 token | 3.57 GMAC | 3.15 GMAC |
| **decode 天花板** | 约 68 tok/s（14.7 ms） | 约 71 tok/s（14.1 ms） |
| **prefill 天花板，GPU / GPU+ANE** | 约 790 / 2000 tok/s | 约 880 / 2200 tok/s |
| `agent` 一遍（约 3600 token 输入，440 输出） | 约 8.3 s | 约 7.8 s |
| `chat` 一遍（约 240 输入，660 输出） | 约 9.8 s | 约 9.4 s |
| `long` 一遍（约 7900 输入，500 输出） | 约 11.3 s | 约 10.6 s |

天花板没有计入注意力随上下文增长的部分、归一化和调度，因此偏乐观。

**prefill 的 GPU+ANE 天花板定得过高（写完之后才量出来的）**：8.73 TFLOPS 是权重固化在图里的数字。权重作为输入时（[ADR-015](../kb/decisions/adr-015-run-time-weights.md) ⑦），ANE 最多约 5.0 TFLOPS，GPU 在这两个模型上约 3.8–4.1，两个单元完全重叠也只有约 1250 / 1400 tok/s。目标 1.2 因此不可能达到；仍按原目标打分，不改目标。

## 目标

| KR | 目标 |
| :--- | :--- |
| **O1 整段对话贴近硬件，精度标准不变** | |
| 1.1 decode，`chat` 里每个 token | Qwen ≤ 16.0 ms，Nemotron ≤ 15.5 ms（天花板的 91%） |
| 1.2 prefill，2048 token，两个单元一起 | ≥ 1500 tok/s（天花板的 70–75%，约为 GPU 单独天花板的 1.8 倍） |
| 1.3 prefill，64 token 的短提示词 | ≥ 600 tok/s |
| 1.4 `agent` / `chat` / `long` 一遍 | Qwen 9.5 / 10.8 / 13.5 s，Nemotron 9.2 / 10.4 / 12.8 s |
| 1.5 相对 llama.cpp 跑同一个文件 | decode ≥ 1.4 倍，prefill ≥ 3 倍 |
| **O2 接入新模型干净、通用** | |
| 2.1 引擎里的模型名 | 0 处；两个模型只多了描述符能写的参数、Block 和内核 |
| 2.2 只对前两个模型成立的假设 | 逐个查出，改成由描述符、张量形状或校准决定，并有测试 |
| 2.3 与参考实现一致 | 每个新内核对 CPU 参考，切片模型对黄金数据，全部通过 |
| 2.4 ANE 校准 | 同一条命令，不认识模型；稠密模型也不再存第二份权重 |
| **O3 别人能照着接入自己的模型** | |
| 3.1 接入用的 skill | 放在 `docs/skills/`，步骤都能用命令验证 |
| 3.2 接入前就知道差什么 | 一条命令说清：架构、张量、精度、对话格式、内存 |
| 3.3 验证 | 没参与开发的代理只看 skill，能对一个没见过的模型得出正确结论 |
| **O4 用起来和前两个模型一样** | |
| 4.1 日常状态下启动 | 不需要 `--force`，不降低 1 GiB 的安全余量 |
| 4.2 按需加载、空闲释放、上下文压缩 | 与 Mellum、Ling 同一套，没有特例 |
| 4.3 多轮对话 | 普通续写 0 个 token 重算；模板改写历史时从最近的保留点重算 |
| **O5 质量** | |
| 5.1 任务题 | 不少于 llama.cpp 跑同一个文件 |
| 5.2 Pi 工具调用 | 10 种任务各 3 遍，格式错误 0 次 |
| 5.3 分层、lint、全部测试 | 通过，0 个新增豁免 |

O2、O3 和 O5 优先于 O1。

## 现状（2026-12-25）

| KR | 实测 | 达到 |
| :--- | :--- | :--- |
| 1.1 | Qwen 17.92 ms，Nemotron 16.87 ms（中位数；天花板的 82% / 84%） | 否 |
| 1.2 | 917 / 929 tok/s（校准时测，2048 token 用时 2233 / 2204 ms；只用 GPU 是 4080 / 3473 ms） | 否；目标本身不可能达到，见「天花板从哪来」 |
| 1.3 | 432 / 488 tok/s | 否 |
| 1.4 | Qwen 13.67 / 12.58 / 20.44 s，Nemotron 12.95 / 11.84 / 18.76 s | 否，差 14–51% |
| 1.5 | decode：Qwen 1.29 倍，Nemotron 1.72 倍；prefill 2048 token：1.97 / 2.52 倍 | 只有 Nemotron 的 decode 达到 |
| 2.1 | 引擎里没有按模型名分支的代码，只有几处注释引用了实测数字 | 是 |
| 2.2 | 查出 7 处，都改成了通用机制，清单见[交接](handoffs/2026-12-25-p7-qwen35-nemotron-onboarding.md) | 是 |
| 2.3 | 新内核对 CPU 参考、两个切片模型对黄金数据，全部通过；另三个旧模型的黄金数据也重新跑过 | 是 |
| 2.4 | `scripts/dev ane-calibrate <id>`，两个模型都没有为它改代码；权重只有一份 | 是 |
| 3.1 | [`docs/skills/onboard-model/`](../skills/onboard-model/SKILL.md) | 是 |
| 3.2 | `sydrix check` 不必下载整个模型就能回答 | 是 |
| 3.3 | 没参与开发的代理只看 skill，三个没见过的模型都判断正确 | 是 |
| 4.1 | 开着浏览器等日常程序，真 pi 里按需加载，没有用 `--force`，保底线仍是 1 GiB | 是 |
| 4.2 | 同一套代码，没有特例。同一个服务里先用 Qwen 再用 Nemotron，自动换模型；长对话里 Qwen 压缩 5 次、Nemotron 1 次 | 是 |
| 4.3 | 真 pi 里续写只算新增的几十个 token；模板改写历史时从最近的保留点重算 | 是 |
| 5.1 | 48 题：Qwen 47，Nemotron 46，与 llama.cpp 相同，答错的题也相同 | 是 |
| 5.2 | 14 种任务各 3 遍：Qwen 758 次、Nemotron 681 次调用，pi 都能读懂。Nemotron 另有 2 段回复写满 8192 token 被截断 | 是 |
| 5.3 | 分层、lint、全部测试通过（引擎 286 项、Rust 220 项、Python 156 项，另有 2 项因缺 ANE 图跳过）。新增 4 处豁免：两处隐式构造函数、两处 ruff 行内豁免 | 测试是，豁免否 |
