---
title: "ANE 子图与切分校准的磁盘格式 v2"
slug: "ane-artifacts"
source: "local"
status: "accepted"
updated: "2026-12-23"
tags: [spec, ane, calibration, core-ml, core-ai, prefill]
summary: "prefill 时 GPU + ANE 切分 FFN 用的离线产物：目录布局、manifest.json 字段、图的输入输出约定、与 .sdx 的对应规则、校准记录 split-<bits>bit.json。由 scripts/dev ane-calibrate 生成，引擎只读。"
---

# ANE 子图与切分校准的磁盘格式 v2

> 实现：写入 `tools/ane/build_ffn.py`（Core AI 的图在 `coreai_ffn.py`）、`tools/ane/calibrate.py`；读取 `engine/src/format/ane_manifest.cpp`、`engine/src/runtime/ffn_offload.cpp`。设计理由见 [ADR-010](../kb/decisions/adr-010-p3-ane-prefill-split.md)。

## 1. 目录

```
<calib_dir>/ane/<.sdx 文件名去掉后缀>/
  <framework>-<weight_bits>bit/     coreml-8bit、coreml-4bit、coreai-8bit、coreai-4bit
    manifest.json
    l<层号>.mlmodelc                 Core ML；Core AI 是 l<层号>.aimodelc
  split-<weight_bits>bit.json       校准记录，引擎不读
```

`<calib_dir>` 默认是 `$SYDRIX_HOME/calib/<chip-id>/<model-id>`，可用 `sdx_load_options.calib_dir` 指定。

引擎按 `frameworks()`（`engine/src/backends/ane/frameworks.cpp`）的顺序查找所要位数的目录，取第一个「本机可用且与权重匹配」的：先 Core ML，后 Core AI。都没有就纯 GPU，不算错误；有但不能用时记一条警告。`calibrate.py --framework` 安装一个框架的图时会删掉另一个框架同位数的图，所以平时只有一份。

两个框架的图算的是同一个式子、用同一套查找表。区别：

| | Core ML | Core AI |
| :--- | :--- | :--- |
| 系统要求 | macOS 14 | macOS 27；生成要有 `coreai-build`（Xcode 27） |
| 由谁决定在哪个单元上跑 | 加载时由系统决定，引擎查 `MLComputePlan` | 生成时已定，只适用于一种芯片架构；引擎读 `.aimodelc` 里的 `main-<架构>.mlirb` 和各 `specialized_model_*.mpsgraph` |
| 首次加载 | 每张图不到 1 秒 | 每张图约 8 秒，之后走系统缓存 |

## 2. `manifest.json`

| 字段 | 含义 |
| :--- | :--- |
| `format`、`version` | `"sydrix-ane-ffn"`、`2`，不符即拒绝。`1` 的图会溢出成 NaN，需要重新校准 |
| `framework`、`weight_bits` | 必须与目录名一致 |
| `tokens` | 每次调用的 token 数，图只有这一个形状（目前 256） |
| `min_tokens` | 可省略。一块里至少有这么多 token 时切分才比纯 GPU 快，由校准实测；不足 `tokens` 的块照样运行整张图，多出的列没人读。省略时等于 `tokens`（只切整块） |
| `min_tokens_asleep` | 可省略，不小于 `min_tokens`。ANE 闲置满约 10 秒会休眠，唤醒要多花几十到一百多毫秒；休眠后，提示词**总共**至少有这么多 token 才值得叫醒它，由校准实测。省略时等于 2 × `tokens` |
| `hidden` | 通道数 |
| `units` | 每层 FFN 的**最后** `units` 个中间单元在图里；GPU 算其余的，所以 `intermediate - units` 必须是 256 的倍数（K-quant 超块）。可以等于 `intermediate`：整个 FFN 都在图里，GPU 只做格式转换 |
| `weight_bytes` | 图的权重总字节数（Core ML 是各 `weight.bin`，Core AI 是各 `*.weights`），计入内存账本；内存不够放全部图时，引擎按层平均，只加载放得下的最后几层 |
| `layers[]` | 按层号升序：`layer`、`file`（相对路径）、`sources`（`.sdx` 张量名 → xxh64） |

**对应规则**：`sources` 里每个哈希都要与 `.sdx` 头一致，且该层所有 `layers.<k>.ffn.*` 张量都要列出（图还用到 `ffn_norm`，也列在内）。换了模型、量化或重新转换后，旧图自动失效。

**哪些层出图**：`layers[]` 里没有的层整层走 GPU。前 `n_layers // 9` 层不出图，因为它们在 ANE 上误差最大，且会被后面每一层放大；最后一层也不出图，它只算需要输出的行。

## 3. 图的约定

- 计算 `y = down(silu(gate(x)) * up(x))`，只含该图的 `units` 个单元。结果与 GPU 的部分结果相加，即完整的 FFN 输出。
- 输入 `x`、输出 `y` 都是 `[1, hidden, 1, tokens]` 的 f16。
- 引擎给每张图准备两组输入输出面（`GraphSet` 的 slot 0 和 1），一次前向最多有两块 token 并排走，在每一层轮流用 ANE；同一时刻只有一次调用在跑。图本身不知道 slot。
- 必须全部在 ANE 上执行；框架实现加载时检查，有回落 CPU / GPU 的算子就拒绝。
- 权重是查找表：每 16 个输出通道一张 f16 表，8 bit 为 256 项，4 bit 为 16 项（`tools/ane/weight_table.py`）。
- **数值范围**：图内以 f16 计算。`up` 的权重乘以一个不大于 1 的 2 的幂，`down` 除以同一个数，使 `silu(gate(x)) * up(x)` 对任何输入都不超过 32768。上界由权重和 `ffn_norm` 推出：RMSNorm 之后向量长度不超过 √hidden。
- 输出中有非有限值时，引擎丢弃这一块的结果，改由 GPU 重算，并从此只用 GPU。

## 4. `split-<bits>bit.json`

`units`（0 = 不切，此时没有图目录）、`inter`、`searched`（`false` 表示用 `--units` 指定）、`samples[]`（每个实测点的 `units`、`chunk_s`、`ane_call_s`）、`model`（拟合后的 roofline 模型参数）。只供人查看和复现。
