---
title: "交接：P5 的 Mellum 跑通并优化完一轮，接下来收尾和 Ling（2026-12-24）"
slug: "2026-12-24-p5-mellum-on-both-units"
source: "local"
status: "accepted"
updated: "2026-12-24"
tags: [handoff, p5, mellum, moe, ane, memory, pi, calibration, p6, next-steps]
summary: "Mellum2.1-12B Instruct 与 Thinking 都能在 16 GB 上用 GPU + ANE 跑，并接入 pi；一晚的优化让三段对话快 6–14%，速度目标没有达到（OKR 0.70）；decode 已接近带宽上限，prefill 还有空间但便宜的办法已试完；附提交清单、验证快照、注意事项、踩过的坑、P5 剩余两项测试和 P6 起点。"
---

# 交接：P5 的 Mellum 跑通并优化完一轮，接下来收尾和 Ling（2026-12-24）

> 接手时先读本文件。前序：[`2026-12-23-p4-complete.md`](2026-12-23-p4-complete.md)。本文件只记录写作时的状态，之后不改。

## 1. 一句话状态

Mellum2.1-12B 的 Instruct 和 Thinking 都能在 16 GB 上用 GPU + ANE 跑，并已接入 pi。开发计划里 P5 的退出标准都已满足（MTP 已搁置），是否算完成等用户确认。全部改动已提交到分支 `feat/p4-eval-and-profiles` 并推送；没有合并进 `main`，没有开 PR。

## 2. 做了什么

| 提交 | 内容 | 设计与数据 |
| :--- | :--- | :--- |
| `620bec7` | P4 的全部内容（上一份交接写作时还没提交） | [P4 报告](../../kb/decisions/bench-p4-hetero-m2pro.md) |
| `d467525` | Mellum：转换、滑动窗口注意力、MoE、权重运行时传入的 ANE 图、内存、校准第二版、评测第二版 | [ADR-013](../../kb/decisions/adr-013-evaluation-v2.md) 到 [ADR-016](../../kb/decisions/adr-016-memory-for-both-units.md) |
| `0753af4` | Gemma 4 E4B 移出范围 | [开发计划](../development-plan.md) P7 |
| `e48382c` | 模型的设置放在模型旁边（`card.toml`），并可单独调低内存最低线 | [ADR-007](../../kb/decisions/adr-007-memory-ledger-and-awareness.md) ② |
| `97cbeac` | decode 与 prefill 内核 | [ADR-017](../../kb/decisions/adr-017-less-waiting.md) ④⑤ |
| `b003399` | 权重在两轮之间保持常驻 | ADR-017 ③ |
| `c8bba2c` | ANE 等 GPU 时改为轮询 | ADR-017 ① |
| `91a84d8` | 按上文长度规划 prefill；开头 8 个 token 只用 GPU；`products.json` 第 3 版 | ADR-017 ②⑥⑦ |
| `95d5e0f` | 模型写坏的工具调用不再让任务中断 | 开发计划 §3.3 |
| `301d7e2` | Mellum 2.1 Thinking、pi 的配置 | [P5 OKR](../p5-okr.md)「打分」 |
| `a929df8` | ADR-017、OKR 打分、冷专家不放 SSD 的统计 | ADR-007 ⑦ |

### 速度（Instruct q4_k_m，M2 Pro 16 GB）

| | `d467525` | 现在 | 目标 |
| :--- | ---: | ---: | ---: |
| `chat` / `agent` / `long` 一遍 | 8.48 / 9.53 / 15.59 s | 7.64 / 8.93 / 13.40 s | 6.5 / 7.0 / 11.0 s，**都没有达到** |
| 每个 token 的中位数 | 11.75 / 12.57 / 13.34 ms | 10.49 / 11.13 / 11.51 ms | — |
| 任务题 | 44/48 | 45/48，与纯 GPU 错的题相同 | 不少于纯 GPU |

因 ANE 快多少（校准的验收）：`agent` 10.0%，`long` 18.1%，`chat` 没有差别，因为它的提示词太短。OKR 打分 0.70。

### 还剩多少空间

- **decode 接近上限。** 每个 token 读约 1.55 GB，带宽允许约 8.0 ms，现在用到 70–76%。最大的一块损失是注意力（约 5%）。再快要少读字节，不是靠内核。
- **prefill 离上限远，但便宜的办法已经试完。** 实测 880–1000 tok/s，GPU 与 ANE 的算力加起来允许 3747 tok/s。注意力全在 GPU 上；给 ANE 更多专家没有变快。要再快得重新设计分工，例如让 ANE 分担注意力。
- **MTP 仍然搁置。** 估算只让代码快约 8%、agent 快约 4%、中文慢约 2%：相邻 token 选中的专家大多不同，读取几乎不能共享。
- 试过而没有采用的做法列在 ADR-017，不要重做。

### pi 工具调用（真实的 pi，10 种任务各 3 遍）

Instruct 27/30，中位数 5.1 s；Thinking 29/30，中位数 11.5 s。格式错误 0 次。简单的活用 Instruct，要找原因的用 Thinking。

## 3. 代码位置

| 内容 | 位置 |
| :--- | :--- |
| 一次前向走多少 token、用哪组图 | `Session::next_pass`（`engine/src/runtime/session.cpp`）、`engine/src/runtime/pass_planner.*` |
| 权重运行时传入的图、两个单元的交接 | `engine/src/runtime/ane_products.*` |
| 权重常驻 | `engine/src/backends/metal/residency.*` |
| 单 token 注意力 | `engine/shaders/attention/k_attention_token.metal` |
| 模型卡 | 模型目录的 `card.toml`，否则 `configs/models/`（由 `crates/sydrix-server/build.rs` 编进程序） |
| 工具调用解析 | `crates/sydrix-chat/src/formats/qwen3.rs` |
| 校准 | `tools/ane/calibrate_products.py`，入口 `scripts/dev ane-calibrate <模型>` |
| pi 的配置模板 | `configs/pi/` |

## 4. 验证快照

- **引擎** 173 个用例：0 失败，2 跳过（0.6B q8_0 没有建 ANE 图）。**Rust** 101 个、**Python** 102 个全部通过，其中包括两个 Mellum 的冒烟问题。分层检查、clippy、ruff 通过。
- **分段提交**：每一段代码提交都单独取出来编译过，clippy、Rust 单元测试和校准工具的测试也通过；全套测试只在最后一段上跑。
- **校准**：两个 Mellum 都已装好第 3 版的 `products.json`，各约 18 分钟。
- **最终评测**：`.scratch/eval/20261224-040436-night2-forced/`。它临时去掉了「系统还剩多少内存」的检查（用户要求），期间系统压力一直正常。这项临时改动没有提交；正式的做法是 Mellum 的卡片把最低线调到 256 MiB。

## 5. 接手须知

- **一次只开一个 Mellum，也不要同时做很重的事。** 一边下载 7.8 GB 文件一边跑时，系统报了内存警告，其中一次换出了 541 MB。
- **接 pi 时要写明 `--ctx`**：Instruct 16384，Thinking 32768。不写时，内存紧就会自动缩短，比 pi 以为的短。
- **放宽内存最低线只对 Mellum**（用户 2026-12-24 决定）；其他模型仍是 1 GiB。
- **`products.json` 第 2 版不再读取**，遇到时引擎只用 GPU，要重新校准。改了内核也要重新校准，因为最佳分工会变。
- **ANE 图的编译缓存已经清掉**，下一次第一次启动会慢一些。
- **判断快慢只看校准后的整段对话**；质量看回答的意思和任务是否完成。不用 fp16 权重。
- `.scratch/` 不进 git：上面的原始记录只在这台机器上。
- ADR-014 到 ADR-017 的状态还是 `draft`，等用户确认。

## 6. 踩过的坑

### 系统和硬件：表面上看不出原因的

| 现象 | 真正的原因 | 现在的做法 |
| :--- | :--- | :--- |
| 长上下文的 prefill 比各个算子加起来慢 | ANE 空闲 5 ms 以上后，GPU 的完成通知要晚 7–10 ms 才到 | 每 50 µs 看一次事件，不等通知（ADR-017 ①） |
| 一开 ANE 就多锁定约 1 GiB，起初以为是 ANE 占的 | GPU 驱动把一个命令缓冲里的算子合并执行，为此锁定约 830 MiB，进程的账目里看不到；ANE 自己只有 47 MiB | prefill 的每个算子各用一个编码器，**并打时间戳**；只拆不打时间戳没有用（ADR-016 ①） |
| 两条命令队列比纯 GPU 还慢 | 一条队列还有活时，GPU 不会切到另一条，ANE 等着的短活排不上 | 一条队列，两块按固定次序轮流（ADR-015 ③） |
| 停几秒再问，偶尔多等 1–2 s | GPU 闲置几秒后，系统解除了模型内存的锁定，要重新锁定 8 GB | 权重保持常驻 180 s（ADR-017 ③） |
| ANE 的结果是错的，但全是正常的有限数 | 权重作为输入时，int8 乘法的输入或中间和太大（约 4096 / 8192）就静默算错，查有没有无穷大发现不了 | 每个 token 先归一化再送进 ANE（ADR-015 ②） |
| 第一次给 Mellum 校准，中途被看门狗停掉 | 系统为 ANE 图锁定的内存是图中权重的 3 倍以上 | 按实测的锁定量算，不按权重算（ADR-014 ⑦） |

### 评测：测到的不是想测的

- **内存不够时 ANE 会悄悄退回纯 GPU**，只有一条警告，看起来只像是引擎变慢了。验收时就遇到过：ANE 要 471 MiB，只剩 65 MiB。现在评测遇到「有图却一次没用」会直接报错。
- **相似度不能当 MoE 的门槛。** 纯 GPU 加 0.05% 的噪声，首选 token 就只有 98.84% 相同，因为微小误差会让 token 换专家。现在看回答的意思和任务是否完成。
- **很小的误差也可能被放大。** 「中国最长的河」答成黄河，与上下文开头那几个 token 由 ANE 计算有关：它们的状态经前缀缓存传给了之后所有对话。现在头 8 个 token 只用 GPU。
- **计划时间不能只看 token 数。** 注意力随上文变长，`long` 计划 6.4 s，实测 9–10 s。现在时间表带上文长度。
- **看起来合理的优化多半没有用。** 共用 KV 读取、合并归一化、给 ANE 更多专家，都是试过之后证伪的，没有进引擎。先用小试验量上限，再决定做不做。

### pi 和工具调用

- **坏掉的调用当成正文发出去，pi 会以为任务结束。** 要当成调用发出，pi 才会报错并让模型重写。
- **pi 默认在剩余不到 16384 token 时压缩历史**，而 Mellum 的窗口只有 16K，等于每一轮都压缩。要用 `configs/pi/settings.json`。

### 操作上的失误

- **并行跑多个模型，把整台机器卡死过。** 占 GPU 的任务一律排队。
- **一边下载 7.8 GB 一边做内存对比**，系统报警并换页，那一组数据作废，重跑了一次。做测量时不要有别的重活。
- **试验没跑完就先记了数字**（写了 0.80，实际 0.78），**估算当成实测**（一个专家估 3.3 MiB，实测约 4.0 MiB）。都已改正；记录里的估算值要写明是估算。

## 7. 下一步

1. **P5 收尾**
   - 用户自己在 pi 里试用。步骤见[开发计划](../development-plan.md) §3.3。
   - 还有两项没有在 Mellum 上测：`eval --ab` 能不能发现 1% 的变化（KR 4.2）；内存有压力时能不能在 1 秒内释放（KR 5.2）。
2. **P6：Ling-3.0-tiny**（7.9B，每个 token 激活 1.3B，官方 GGUF 的 Q4_K_M 约 4.8 GB；下载前要先问用户）
   - 可以复用：MoE 的内核、权重运行时传入的 ANE 图、校准、评测、模型卡。
   - 要新做：KDA 线性注意力、Gated MLA、sigmoid 路由与共享专家。
   - 最难的是循环状态：它不能按位置截断，多轮对话的回退要靠快照，前缀缓存也要跟着改。先为它写 ADR。
   - 它也是第一次检验「MoE 校准不写死模型」：目前只在 Mellum 上跑过。

## 8. 遗留项

- 没有写 `</think>` 就发出的工具调用，修好后没有再遇到，只有单元测试覆盖。
- Thinking 有时会想很久：一道绳子题用了 1500 token 还没有给出答案。
- Thinking 开了 32K 窗口，实际最长只跑到约 15K。
- `chat` 的 prefill 计划与实测差 12%（一共只有 0.66 s）。
- 两个 Mellum 的原始 GGUF 还在 `~/.sydrix/hf-cache`（15.6 GB），只有重新转换时才用得到；删不删等用户决定。
- P4 的遗留项里，与 Qwen3 有关的不再跟进（用户 2026-12-23 决定 Qwen3 只作回归测试）。
- 只在 M2 Pro 上实机验证过。
