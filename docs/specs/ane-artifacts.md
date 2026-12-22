---
title: "ANE 子图与切分校准的磁盘格式 v1"
slug: "ane-artifacts"
source: "local"
status: "accepted"
updated: "2026-12-22"
tags: [spec, ane, calibration, core-ml, core-ai, prefill]
summary: "prefill 时 GPU + ANE 切分 FFN 用的离线产物：目录布局、manifest.json 字段、图的输入输出约定、与 .sdx 的对应规则、校准记录 split-<bits>bit.json。由 scripts/dev ane-calibrate 生成，引擎只读。"
---

# ANE 子图与切分校准的磁盘格式 v1

> 实现：写入 `tools/ane/build_ffn.py`、`tools/ane/calibrate.py`；读取 `engine/src/format/ane_manifest.cpp`、`engine/src/runtime/ffn_offload.cpp`。设计理由见 [ADR-010](../kb/decisions/adr-010-p3-ane-prefill-split.md)。

## 1. 目录

```
<calib_dir>/ane/<.sdx 文件名去掉后缀>/
  <framework>-<weight_bits>bit/     coreml-8bit、coreml-4bit、将来的 coreai-8bit …
    manifest.json
    l<层号>.mlmodelc                 文件形式由框架决定
  split-<weight_bits>bit.json       校准记录，引擎不读
```

`<calib_dir>` 默认是 `$SYDRIX_HOME/calib/<chip-id>/<model-id>`，可用 `sdx_load_options.calib_dir` 指定。

引擎按 `frameworks()`（`engine/src/backends/ane/frameworks.cpp`）的顺序查找所要位数的目录，取第一个「本机可用且与权重匹配」的。都没有就纯 GPU，不算错误；有但不能用时记一条警告。

## 2. `manifest.json`

| 字段 | 含义 |
| :--- | :--- |
| `format`、`version` | `"sydrix-ane-ffn"`、`1`，不符即拒绝 |
| `framework`、`weight_bits` | 必须与目录名一致 |
| `tokens` | 每次调用的 token 数，图只有这一个形状（目前 256） |
| `hidden` | 通道数 |
| `units` | 每层 FFN 的**最后** `units` 个中间单元在图里；GPU 算其余的，所以 `intermediate - units` 必须是 256 的倍数（K-quant 超块） |
| `weight_bytes` | 图的权重总字节数，计入内存账本 |
| `layers[]` | 按层号升序：`layer`、`file`（相对路径）、`sources`（`.sdx` 张量名 → xxh64） |

**对应规则**：`sources` 里每个哈希都要与 `.sdx` 头一致，且该层所有 `layers.<k>.ffn.*` 张量都要列出。换了模型、量化或重新转换后，旧图自动失效。

最后一层不出图：它只算需要输出的行，始终走 GPU。

## 3. 图的约定

- 计算 `y = down(silu(gate(x)) * up(x))`，只含该图的 `units` 个单元。结果与 GPU 的部分结果相加，即完整的 FFN 输出。
- 输入 `x`、输出 `y` 都是 `[1, hidden, 1, tokens]` 的 f16。
- 必须全部在 ANE 上执行；框架实现加载时检查，有回落 CPU / GPU 的算子就拒绝。
- 权重：8 bit 为逐通道线性对称；4 bit 为每 16 通道一张 16 项的查找表。

## 4. `split-<bits>bit.json`

`units`（0 = 不切，此时没有图目录）、`inter`、`searched`（`false` 表示用 `--units` 指定）、`samples[]`（每个实测点的 `units`、`chunk_s`、`ane_call_s`）、`model`（拟合后的 roofline 模型参数）。只供人查看和复现。
