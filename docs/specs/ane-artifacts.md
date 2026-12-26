---
title: "ANE 图与校准结果的磁盘格式"
slug: "ane-artifacts"
source: "local"
status: "accepted"
updated: "2026-12-26"
tags: [spec, ane, calibration, core-ml, prefill, moe]
summary: "prefill 时交给 ANE 的图：不含权重，权重在运行时传入，任何模型都用同一种。目录布局、描述符字段 neural_engine（时间表、集合、图）、图的输入输出与数值约定、占用的内存。由 scripts/dev ane-calibrate 生成，引擎只读。"
---

# ANE 图与校准结果的磁盘格式

> 设计理由见 [ADR-015](../kb/decisions/adr-015-run-time-weights.md)，校准过程见 [ADR-014 ⑧](../kb/decisions/adr-014-calibration-v2.md)。写入 `tools/ane/calibrate_products.py`（图的算式在 `weightless.py`），读取 `engine/src/format/ane_products.cpp`，位置由 `engine/src/runtime/ane_products.cpp` 的 `find_products` 决定；`engine/src/runtime/pass_planner.cpp` 用其中的时间规划每次 prefill，`engine/src/runtime/ane_products.cpp` 运行图。
>
> 把权重写进图里的旧格式（`manifest.json`，ADR-010）和 Core AI 后端已于 2026-12-26 删除，引擎不再读它们。

## 1. 目录

```
<calib_dir>/
  <.sdx 文件名去掉后缀>.schedule.json    描述符，字段 neural_engine 见 §2
  ane/<.sdx 文件名去掉后缀>/
    <framework>-<weight_bits>bit/       目前只有 coreml-8bit
      *.mlmodelc                         图
    plan-products.json                   校准记录，引擎不读
```

`<calib_dir>` 默认是 `$SYDRIX_HOME/calib/<chip-id>/<model-id>`，可用 `sdx_load_options.calib_dir` 指定。没有图就纯 GPU，不算错误；有但不能用时记一条警告。

候选矩阵由 `Sdx.products()` 从 .sdx 的张量表找出（各层 `attn.*`，以及不是 MoE 的层的 `ffn.*`），不看架构的名字；没有专家的模型只有 `product`。

## 2. 描述符的 `neural_engine`

图不含权重，所以不记录来源张量，换一个形状相同的模型也能用。

| 字段 | 含义 |
| :--- | :--- |
| `framework`、`weight_bits` | 决定图在哪个目录；不是这次运行要的那种，就不用 |
| `alone_ms` | `[[tokens, ms], …]`，`tokens` 递增：纯 GPU 在上下文开头一次前向的实测时间。两点之间按直线取值，两端之外按最近两点的直线延长 |
| `context_ms` | 纯 GPU：前面每有 1000 个 token，每 1000 个新 token 多花的时间。只有注意力随上文变长，它全在 GPU 上 |
| `wake_ms` | ANE 空闲超过 10 s 后，第一次使用比平时多花的时间 |
| `exact_first_tokens` | 上下文开头只用 GPU 算的 token 数：之后所有 token 都会看它们，前缀缓存还会把它们交给别的对话（[ADR-017 ②](../kb/decisions/adr-017-less-waiting.md)） |
| `sets[]` | 按 `tokens` 不减；块大小相同、交出的工作不同的集合可以并存 |
| `about` | 可省略，引擎不读。校准时的 `model`、`chip`、`macos`、`engine`（commit）、`created`，以及 `prefill_s`：验收时每段对话的 prefill 秒数，评测用它判断校准是否过期（[ADR-013 ⑨](../kb/decisions/adr-013-evaluation-v2.md)） |

`sets[]` 的字段：

| 字段 | 含义 |
| :--- | :--- |
| `tokens` | 块的上限；一次前向是两块，最多 2 × `tokens` 个 token |
| `experts_head` | 0–8，单位是八分之一：GPU 先算完专家第一个乘积的这么多，再去算另一块 |
| `pass_ms` | `[[tokens, ms], …]`，`tokens` 递增且不超过 2 × 块的上限：用这个集合时在上下文开头一次前向的实测时间。比第一项更短的前向不用它 |
| `context_ms` | 同顶层的 `context_ms`，用这个集合时 |
| `graphs[]` | 这一档的图。整块乘积的列数不得小于 `tokens`。不同集合可以列出同一个文件，引擎只加载一次 |

引擎用这些时间把一个提示词分成几次前向，每次选一个集合或只用 GPU，使总时间最短；一次前向的时间 = 表中的时间 + `context_ms` × 新 token 数 × 前面的 token 数 / 10⁶。内存装不下所有集合时，在装得下的组合里取计划时间最短的一组，并在日志里写明。

`graphs[]` 共有的字段：`kind`、`tokens`（列数）、`file`（目录内的文件名，不含 `/`）、`bytes`（可省略：引擎自己的缓冲之外，图锁住的内存，实测）。

| `kind` | 其他字段 | 输入 | 输出 |
| :--- | :--- | :--- | :--- |
| `product` | `rows`、`cols`、`of`（可省略，默认等于 `rows`）、`groups`（可省略，默认 1） | `x` f16 [cols, tokens]，`w` int8 [rows, cols]，`w_scale` f16 [rows, 1] | `y` f16 [rows, tokens] |
| `experts` | `experts`、`hidden`、`inter`、`calls`（每块每层调用几次，每次是另外的专家）、`shrink`（输出除以它） | `x` f16 [experts, hidden, tokens]，`gate_up` int8 [experts, 2·inter, hidden]，`down` int8 [experts, hidden, inter]，以及各自的 `_scale` | `y` f16 [experts, hidden, tokens] |

`groups`：一张 ANE 张量最多 16384 个通道，行数更多的矩阵（Qwen3.5 的 `ffn.gate_up` 18432 行、Nemotron 的 `attn.proj` 17504 行）切成 `groups` 块，每块 `ceil(rows / groups)` 行，相叠放在 `w`、`w_scale`、`y` 里（`[groups, 块行数, …]`）；`x` 是 `[groups, cols, tokens]`，每块各有一份。解包时矩阵的第 `r` 行写到第 `r` 个通道，所以块只是同一块内存的分法；`rows` 不是 `groups` 的倍数时最后一块补的行永远是 0，结果不读。`cols` 超过 16384 的矩阵不做图。

`of`：矩阵一共有多少行。图算前 `rows` 行，GPU 在同一时间算其余的行，两边都不用等对方的输入（[ADR-015 ⑧](../kb/decisions/adr-015-run-time-weights.md)）。引擎按 `of`、`cols` 等于乘积的 `n`、`k` 找图。本身就是别的矩阵的一个窗口时（例如剪掉专家后的 FFN）不再切，整个由 GPU 算。

**以前的位置。** 描述符里没有 `neural_engine` 时，引擎读图旁边的 `products.json`：字段相同，另有 `format`（`"sydrix-ane-products"`）和 `version`（`5`；也读没有 `of` 的 `4` 和也没有 `groups` 的 `3`），没有 `weight_bits`。`scripts/dev ane-calibrate <模型> --adopt` 把它移进描述符，不用重测；移走以后，2026-12-25 之前的引擎就找不到它了。

## 3. 图的约定

- 输入输出都是 f16，除了 int8 的矩阵；一行一个通道。
- `w ≈ 输入 / 256 × scale`。图内必须先把每个 token 除以它的最大绝对值，最后乘回来，否则 ANE 会静默算错（ADR-015 ②）。
- 必须全部在 ANE 上执行：加载时查 `MLComputePlan`，有回落 CPU / GPU 的算子就拒绝。
- 图内的 SiLU 写成 `x/2 · (1 + tanh(x/2))`：ANE 自带的 SiLU 在 0 附近误差有几个 1e-3。
- 溢出时 ANE 输出非有限值，不会截断成一个看似正常的数（实测）。引擎检查每次输出，有非有限值就丢弃这一次前向、改由 GPU 重算，并从此只用 GPU，直到模型重新加载。
- 一次前向最多有两块 token 并排走，在每一层轮流用 ANE；同一时刻只有一次调用在跑。

## 4. 图占用的内存

系统为图锁定的内存不记在进程名下，只能看全系统的锁定页数。只要有一张图在用，**装进来的**图就全部被锁住，与用了几张无关；一段时间不用才解锁。所以校准实测锁定的字节数，写进每张图的 `bytes`，计入内存账本。M2 Pro、macOS 27.3 上，Mellum 的 9 张图（256–512 token）锁定 400 MiB，含引擎的缓冲约 261 MiB。

## 5. 校准记录

`plan-products.json` 保存校准的全部测量和选择，只供人查看和复现。其中 `seen` 是模型读真实文本时的 `busiest`（按每块的 token 数：最忙的专家、第二忙的专家……各得到多少份额，各层平均）和 `largest`（FFN 输出的最大绝对值）；图的列数和 `shrink` 由它们算出。
