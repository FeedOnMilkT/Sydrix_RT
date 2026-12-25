---
title: "交接：Qwen3.5-4B 和 Nemotron-3-Nano-4B 接入完成，附接入模型的 skill（2026-12-25）"
slug: "2026-12-25-p7-qwen35-nemotron-onboarding"
source: "local"
status: "accepted"
updated: "2026-12-25"
tags: [handoff, p7, qwen3.5, nemotron, delta-net, mamba2, ane, onboarding, skill, next-steps]
summary: "P7 完成：Qwen3.5-4B 和 Nemotron-3-Nano-4B 在 GPU 和 ANE 上跑通，对拍通过，能在真的 pi 里用；接入流程改成通用机制并写成 skill。速度比 llama.cpp 快（decode 1.29 / 1.72 倍，2048 token prefill 1.97 / 2.52 倍），但 OKR 的整段对话目标没有达到。P7 的共用改动让 Mellum 变慢，修好了大半，剩下的交给框架会话。分支没有合并、没有推送，等用户决定。"
---

# 交接：Qwen3.5-4B 和 Nemotron-3-Nano-4B 接入完成，附接入模型的 skill（2026-12-25）

> 接手时先读本文件。前序：[`2026-12-25-p6-ling-and-models-on-demand.md`](2026-12-25-p6-ling-and-models-on-demand.md)。本文件只记录写作时的状态，之后不改。

## 1. 一句话状态

P7 的退出标准都已满足：两个模型对拍通过，Nemotron 在 64K 上下文下内存基本不增长。两个模型都已安装、校准，和 Mellum、Ling 用同一套服务、按需加载和上下文压缩。[OKR](../p7-okr.md) 里通用性、skill、日常使用和质量的目标达到了，速度目标大多没有。

**没有收尾的一件事：** P7 期间的两处共用改动让 Mellum 的整段对话慢了约 11%。一处已修（`ed5f04c`），现在 `agent` / `long` 是 9.05 / 14.08 s，`main` 是 8.9 / 13.7 s；另一处是 `9949d49`，连同框架层面的通用性和整理，用户决定交给另一个会话，见[框架交接](2026-12-25-framework-generality.md)。合并进 `main` 之前应先修好它。

改动都在分支 `feat/p7-qwen35-nemotron` 上，**没有合并进 `main`，没有推送**。

## 2. 做了什么

| 内容 | 主要提交 | 设计与数据 |
| :--- | :--- | :--- |
| 一层可以只有 mixer 或只有 FFN；gated delta net、Mamba-2、注意力输出门、不带门的 FFN；`q5_k` | `b33e634`、`e32793e`、`13527a4` | [ADR-023](../../kb/decisions/adr-023-hybrid-mixers.md) |
| 解码：一个矩阵的几部分同时算，窄矩阵有自己的派发形状 | `9949d49`、`1fdf65c` | ADR-023 ⑦⑧ |
| 一个矩阵按行分给 ANE 和 GPU；校准不认识模型，稠密模型也能用 | `e4795a1`、`191e46b`、`8ce0e36` | [ADR-015](../../kb/decisions/adr-015-run-time-weights.md) ⑧ |
| XML 写法的工具调用，生成时守住格式 | `1f7049b`、合并 `main` 的 [ADR-022](../../kb/decisions/adr-022-constrained-tool-calls.md) | [接入新架构](../extending.md) §2.1 |
| 长上下文的解码注意力换用矩阵内核 | `c397fc9` | [ADR-008](../../kb/decisions/adr-008-p2-gpu-kernels.md) ③ |
| 权重切成约 1 GiB 的视图，不再是一个缓冲区 | `ed5f04c` | [ADR-007](../../kb/decisions/adr-007-memory-ledger-and-awareness.md) ⑧ |
| 接入前先检查：`sydrix check`、`sydrix convert --dry-run` | `83afb40`、`4511ecb` | [skill](../../skills/onboard-model/SKILL.md) |
| 接入模型的 skill | `73c6c0e`、`ffdc681`、`745b7fe` | [`docs/skills/onboard-model/`](../../skills/onboard-model/SKILL.md) |
| 在真的 pi 里跑整套任务：`scripts/dev pi` | `a7fc360`、`3923346` | [`tools/eval/pi_eval.py`](../../../tools/eval/pi_eval.py) |

接入时查出、并改成通用机制的地方：

| 原来写死的 | 现在 |
| :--- | :--- |
| 每层都是「mixer + FFN」 | 描述符里缺哪个就没有哪个 |
| Block 忽略不认识的参数 | 拒绝加载，并列出它认识的键 |
| 校准认识 Mellum 和 Ling 的矩阵名 | 从权重表里找值得分担的矩阵 |
| ANE 只能拿整个矩阵 | 按行分，比例由校准定 |
| 模型的测试写在代码里的清单上 | 加一个 `tests/golden/<id>.toml` 就会被找到 |
| 调速参数只按数据类型分 | 也按矩阵的宽窄分 |
| 标签式工具调用每个模型一份解析器 | 共用 `formats/calls.rs`，新格式只写差别 |

## 3. 现在怎么用

- 和前两个模型一样：开一次 `sydrix serve`，在 pi 里选 `qwen3.5-4b` 或 `nemotron-3-nano-4b`。
- 两个模型都已装好、校准好，日常状态下启动不需要 `--force`。
- 用户自己的 pi（`~/.pi/agent/`）还没有这两个模型：要把 `configs/pi/models.json` 和 `settings.json` 里新增的条目加进去。没有替用户改。
- 接入别的模型：让 Claude Code 用 `onboard-model` 这个 skill，或照着它的 [SKILL.md](../../skills/onboard-model/SKILL.md) 一步步做。

两个模型在我们这套题上的表现（真 pi，不开思考，14 种任务各 3 遍）：

| | Qwen3.5-4B | Nemotron-3-Nano-4B |
| :--- | ---: | ---: |
| 任务做完 | 21 / 42 | 7 / 42 |
| 工具调用，pi 读不懂的 | 758，0 | 681，0（另有 2 段回复写满 8192 token 被截断） |
| 约 6 万 token 的长对话，答对 | 6 / 6 | 5 / 6，重跑两次都是 1 / 6 |
| 48 道问答题（llama.cpp 跑同一个文件） | 47（47） | 46（46） |

Nemotron 的多步任务分数低，不是引擎算错：llama.cpp 跑同一个文件、同一套 14 个任务，做完 1 个，我们 3 个；对话模板在 32 个用例上与模型自带的逐字相同，采样参数就是官方给工具调用的那组。换英文提示词（2 / 14）、再开思考（3 / 14）也没有明显变化。它在问答上与 Qwen 接近。

Nemotron 的长对话起伏很大，也不是引擎算错。答错的那几遍，它在第二问没有去读文件，不调用工具就直接给出一个答案，之后每一问都这样。取出那一刻完整的提示词（13412 token）看第一个 token 的概率（温度 0.6）：去调用工具约 53%，直接回答约 42%；新旧两个注意力内核算出来相差不到 0.1 个百分点。这里只记录实测，不替用户决定用哪一个。

## 4. 验证快照

M2 Pro 16 GB，macOS 27，2026-12-25：

| 检查 | 结果 |
| :--- | :--- |
| 引擎测试（`ed5f04c`） | 286 项，0 失败，2 项跳过（Qwen3-0.6B q8_0 没有 ANE 图） |
| Rust 工作区、clippy、格式 | Rust 测试 220 项，0 失败；clippy 和格式通过 |
| Python 测试（评测、ANE 工具）、ruff、分层检查 | 评测 82 项、ANE 工具 74 项，全部通过；ruff 和分层检查通过 |
| 新的长上下文注意力，真实权重和文本 | 深度 3000 和 13300：首选 token 与完整 prefill 全部相同，KL 不超过 3e-5 |
| 回答对照（两个单元一起，与只用 GPU 比） | 两个模型都是 10 / 11，对错相同；Qwen 0 个、Nemotron 1 个措辞不同 |

| 速度（q4_k_m） | Qwen3.5-4B | llama.cpp | Nemotron-3-Nano-4B | llama.cpp |
| :--- | ---: | ---: | ---: | ---: |
| prefill 64 / 512 / 2048 token，tok/s | 432 / 706 / 914 | 425 / 472 / 464 | 488 / 603 / 913 | 318 / 364 / 362 |
| decode，空上下文 / 8192 token 之后，tok/s | 56.0 / 50.8 | 43.3 / 39.6 | 59.4 / 56.5 | 34.6 / 33.3 |
| 整段对话 `agent` / `chat` / `long`，秒 | 13.67 / 12.58 / 20.44 | — | 12.95 / 11.84 / 18.76 | — |

llama.cpp 是 b13151，只用 GPU，跑同一个 GGUF 文件。权重改成视图之后重测整段对话：Qwen 13.67 / 12.53 / 20.47 s，Nemotron 12.96 / 11.76 / 18.74 s，没有变化；Ling 5.29 / 4.80 / 7.79 s，还没有和 `main` 比过。Mellum 重测时系统内存不够，只测了速度，没有重做回答对照；上一次（`c397fc9`）是 10 / 11，与只用 GPU 相同。

## 5. 踩过的坑

- **为新模型改了共用的部分，却只测了新模型。** 全部测试通过，Mellum 却慢了 11%，到最后一轮评测才发现，只好在几十个提交里二分。现在 skill 要求改过共用部分就重测每个已安装的模型。
- **写好的测试没跑过，等于没有。** 两个加载检查的测试和一个数据类型清单的测试是别处写的，只编译过；完整跑一遍才发现测试本身写错了。
- **写坏的一次调用会自己繁殖。** Nemotron 有一次把参数名当标签，解析成了空参数。它留在历史里，被模型照抄了 28 次。假的客户端查不出来，真的 pi 才会。
- **评测要自己编译被测的程序。** 有一轮 pi 测的是旧的二进制，结果作废。
- **Nemotron 的图锁的内存比 Qwen 多约 900 MiB，原因没有找到。** 已排除测量误差、行分块、时间戳槽位、几个算子共用编码器。引擎按真实值记账，内存不够时只用 GPU，所以不影响启动。
- **先量，再改。** 长上下文变慢，起初以为是同一份缓存被重复读了 5 遍；改成只读一遍反而慢一半。逐核计时才看出时间花在 softmax 上：每个 key 都在 32 个 lane 上重复算同一个数。
- **GPU 名额被占时，服务端的单元测试也会一直等**，不只是端到端测试。

## 6. 下一步

1. 等框架会话修好 `9949d49` 的影响，再请用户决定要不要合并进 `main`；另外请用户决定，要不要把两个模型加进自己的 pi 配置。
2. 两个单元一起做 prefill 约 920 tok/s，估计的上限约 1250–1400。差距在两个单元互相等待的时间，见 ADR-015 ⑧。
3. 短提示词：48 个 token 与 64 个用时相同（约 140 ms），因为矩阵瓦片按 32 个 token 取整。agent 每一步的新增内容常常只有 30–60 个。
4. `k_attention_prefill` 仍然每个 query 头各读一遍缓存。上下文很长、追加很短时可以照 `k_attention_token_matrix` 的办法改。
5. Nemotron 的图为什么多锁约 900 MiB，见第 5 节。

## 7. 仓库之外

- 工作在分支 `feat/p7-qwen35-nemotron`（工作树 `.claude/worktrees/p7-models`）。没有合并进 `main`，没有推送，等用户决定。
- 模型在 `~/.sydrix/models/`，校准好的图在 `~/.sydrix/calib/`，GGUF 在 `~/.sydrix/hf-cache/`。没有动用户的 pi 配置。
