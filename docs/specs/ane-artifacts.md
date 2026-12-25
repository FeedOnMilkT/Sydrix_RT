---
title: "ANE 子图与校准结果的磁盘格式 v3"
slug: "ane-artifacts"
source: "local"
status: "accepted"
updated: "2026-12-25"
tags: [spec, ane, calibration, core-ml, core-ai, prefill, moe]
summary: "prefill 时交给 ANE 的三类子图（QKV 投影、稠密 FFN 的一部分、MoE 的热专家）的离线产物：目录布局、manifest.json v3 字段、图的输入输出与数值约定、与 .sdx 的对应规则、校准记录 plan-<bits>bit.json。由 scripts/dev ane-calibrate 生成，引擎只读。另有 products.json（v5）：权重在运行时传入的图，任何模型都用它；行数超过一张张量的矩阵切成几块（groups），也可以只交出矩阵的前几行（of）。"
---

# ANE 子图与校准结果的磁盘格式 v3

> 实现：写入 `tools/ane/build_graphs.py`（算式在 `graphs.py`，Core AI 的图在 `coreai_ffn.py`）、`tools/ane/calibrate.py`；读取 `engine/src/format/ane_manifest.cpp`、`engine/src/runtime/ane_offload.cpp`。设计理由见 [ADR-010](../kb/decisions/adr-010-p3-ane-prefill-split.md)。

## 1. 目录

```
<calib_dir>/ane/<.sdx 文件名去掉后缀>/
  <framework>-<weight_bits>bit/     coreml-8bit、coreml-4bit、coreai-8bit、coreai-4bit
    manifest.json
    <part><层号>.mlmodelc            Core ML；Core AI 是 .aimodelc
  plan-<weight_bits>bit.json        校准记录，引擎不读
```

`<calib_dir>` 默认是 `$SYDRIX_HOME/calib/<chip-id>/<model-id>`，可用 `sdx_load_options.calib_dir` 指定。

引擎按 `frameworks()`（`engine/src/backends/ane/frameworks.cpp`）的顺序查找所要位数的目录，取第一个「本机可用且与权重匹配」的：先 Core ML，后 Core AI。都没有就纯 GPU，不算错误；有但不能用时记一条警告。`calibrate.py --framework` 安装一个框架的图时会删掉另一个框架同位数的图，所以平时只有一份。

两个框架的图算的是同一个式子、用同一套查找表。区别：

| | Core ML | Core AI |
| :--- | :--- | :--- |
| 系统要求 | macOS 14 | macOS 27；生成要有 `coreai-build`（Xcode 27） |
| 能算的部分 | `qkv`、`ffn`、`experts` | 只有 `ffn` |
| 由谁决定在哪个单元上跑 | 加载时由系统决定，引擎查 `MLComputePlan` | 生成时已定，只适用于一种芯片架构；引擎读 `.aimodelc` 里的 `main-<架构>.mlirb` 和各 `specialized_model_*.mpsgraph` |
| 首次加载 | 每张图不到 1 秒 | 每张图约 8 秒，之后走系统缓存 |

## 2. `manifest.json`

| 字段 | 含义 |
| :--- | :--- |
| `format`、`version` | `"sydrix-ane"`、`3`，不符即拒绝，需要重新校准 |
| `framework`、`weight_bits` | 必须与目录名一致。`weight_bits` 是第一张表的位数 |
| `tokens` | 每次调用的 token 数，图只有这一个形状：稠密模型 256，MoE 512 |
| `hidden` | 隐藏维 |
| `min_tokens_asleep` | 可省略，不小于各部分 `min_tokens` 的最小值。ANE 闲置满约 10 秒会休眠，唤醒要多花几十到一百多毫秒；休眠后，提示词**剩下的**至少有这么多 token 才值得叫醒它，由校准实测。省略时等于 2 × `tokens` |
| `fixed_bytes` | 可省略，默认 0。只要有一张图在用，系统就额外锁定这么多内存，与图数无关；由校准实测，计入内存账本 |
| `shares` | 每个部分一项，见 §2.1 |
| `graphs[]` | 见 §2.2。**顺序有意义**：最值得占内存的在前。内存不够放全部图时，引擎从头加载到放不下为止 |

### 2.1 `shares`

键是部分的名字，同一部分的所有图形状相同。

| 部分 | 图算什么 | 输入通道 | 输出通道 | 专有字段 |
| :--- | :--- | :--- | :--- | :--- |
| `qkv` | 融合的 QKV 投影，`attn_norm` 之后 | `hidden` | `outputs` | `outputs`：Q、K、V 三段宽度之和 |
| `ffn` | 稠密 FFN 的**最后** `units` 个中间单元 | `hidden` | `hidden` | `units`：GPU 算其余的，所以 `intermediate − units` 必须是 256 的倍数（K-quant 超块）；可以等于 `intermediate`，此时 GPU 只做格式转换 |
| `experts` | 若干个专家的输出，各乘以 token 对它的路由概率后相加 | `hidden + max_experts` | `hidden` | `units`：一个专家的中间单元数；`max_experts`：一张图最多几个专家 |

共有字段 `min_tokens`（2 到 2 × `tokens`，省略时等于 `tokens`）：一次前向（最多 2 × `tokens` 个 token，均分成两块）至少有这么多 token，这个部分才交给 ANE；更短的由 GPU 单独算，提示词末尾不足这个数的部分也一样。为检查精度而逐层停下的前向（tap）不看这个值，所有图都参与。

### 2.2 `graphs[]`

| 字段 | 含义 |
| :--- | :--- |
| `part`、`layer` | 每个部分每层最多一张图 |
| `experts` | 只有 `experts` 部分有：升序的专家编号，第 i 个读通道 `hidden + i` |
| `file` | 相对路径 |
| `tables` | 每张表的位数，如 `[8]` 或 `[8, 4]`；只供人查看 |
| `bytes` | 使用时系统为这张图锁定的内存（`fixed_bytes` 之外），计入内存账本。校准实测的倍数 × 权重字节数（Core ML 是 `weight.bin`，Core AI 是各 `*.weights`），倍数至少为 1，同一部分的图共用一个 |
| `sources` | `.sdx` 张量名 → xxh64 |

**对应规则**：`sources` 里每个哈希都要与 `.sdx` 头一致，且该层属于这个部分的所有张量都要列出（图还用到归一化层，也列在内）。换了模型、量化或重新转换后，旧图自动失效。

**哪些层没有图**：没有列出的层由 GPU 算。最后一层的 FFN 和专家从不出图，它们只算需要输出的行；其余由校准按「省的时间 / 占的内存 / 损失的精度」逐图决定。

## 3. 图的约定

- 输入 `x`、输出 `y` 是 `[1, 通道, 1, tokens]` 的 f16。`ffn` 和 `experts` 的结果加到 GPU 的部分结果上；`qkv` 的结果就是整个投影。
- `experts` 的概率通道：token 没有选中的专家写 0，图对所有 token 都算全部专家。这样不需要按 token 收集和分发，也不会丢 token。没有用到的通道写 0。
- 引擎给每个部分准备两组输入输出面（`GraphSet` 的 slot 0 和 1），一次前向最多有两块 token 并排走，在每一层轮流用 ANE；同一时刻只有一次调用在跑。图本身不知道 slot。
- 必须全部在 ANE 上执行；框架实现加载时检查，有回落 CPU / GPU 的算子就拒绝。
- **权重是查找表之和**：每 16 个输出通道一张 f16 表，8 bit 为 256 项，4 bit 为 16 项（`tools/ane/weight_table.py`）。第二张表编码第一张剩下的误差；内存是 1.5 倍，误差从约 8e-3 降到约 1.5e-3，KL 散度降到约 6%；ANE 的计算变多，只在 GPU 等 ANE 的时候（短提示词、小模型）才变慢。ANE 不接受 Core ML 的分块线性 int4 权重。
- **数值范围**：图内以 f16 计算，小于 6e-5 的乘积会丢失有效位，靠前的层因此会有约 1e-2 的误差。所以各处都乘以 2 的幂：
  - 输入放大到任何提示词都不会溢出为止，上界由权重和归一化层推出（RMSNorm 之后向量长度不超过 √hidden）。
  - 激活和输出没有实用的上界，按真实文本里出现过的最大值留 64 倍余量。文本必须包含提示词的开头：第一个 token 会让少数单元的激活大几千倍。
- **SiLU 写成 `x/2 · (1 + tanh(x/2))`**：ANE 自带的 SiLU 在 0 附近误差有几个 1e-3。
- 溢出时 ANE 输出非有限值，不会截断成一个看似正常的数（实测）。引擎检查每次输出，有非有限值就丢弃这一次前向、改由 GPU 重算，并从此只用 GPU。

## 4. 图占用的内存

系统为图锁定的内存比权重多，而且不记在进程名下，只能看全系统的锁定页数。只要有一张图在用，**装进来的**图就全部被锁住，与用了几张无关；一段时间不用才解锁。M2 Pro、macOS 27.3 上，GPU 同时跑模型时：

| 图 | 权重 | 锁定 |
| :--- | ---: | ---: |
| 4B 的 FFN，31 张，每次 256 token | 1468 MiB | 1597 MiB |
| 0.6B 的 FFN，27 张，256 token | 317 MiB | 468 MiB |
| Mellum 的专家，4 张 / 9 张 / 18 张，512 token | 125 / 275 / 424 MiB | 867 / 1078 / 1542 MiB |
| Mellum 的 QKV，28 张，512 token | 319 MiB | 854 MiB |
| Mellum，权重运行时传入（§6），9 张，256–512 token | 0 | 400 MiB，含引擎的缓冲约 261 MiB |

所以倍数不能写死，由校准用两组大小不同的图实测，拟合成「固定部分 + 倍数 × 权重」。已知的一个原因：512 token 的图单独运行时锁定约 2 倍权重，256 token 的约 1 倍；固定部分多半不是图占的，而是 GPU 驱动：两块交错时它把算子合并执行，为此锁定几百 MiB。§6 的路径已经避免（ADR-015），上表其余各行测于此之前。

## 5. `plan-<bits>bit.json`

校准的全部测量和选择，只供人查看和复现：`memory`、`locked-<部分>`（两组图的权重字节数和锁定字节数）、`routes`（MoE，每层每个专家得到的 token 份额）或 `units`（稠密，roofline 搜索的实测点）、`candidates[]`（每张图省的秒数、每种编码的大小和 KL 散度）、`tries[]`（试过的方案和精度）、`chosen[]`、`seconds`（各种长度的提示词，纯 GPU 与分担后）。

## 6. 权重在运行时传入的图：描述符的 `neural_engine`

> 设计理由见 [ADR-015](../kb/decisions/adr-015-run-time-weights.md)。校准过程见 [ADR-014 ⑧](../kb/decisions/adr-014-calibration-v2.md)。写入 `tools/ane/calibrate_products.py`（图的算式在 `weightless.py`），读取 `engine/src/format/ane_products.cpp`，位置由 `engine/src/runtime/ane_products.cpp` 的 `find_products` 决定；`engine/src/runtime/pass_planner.cpp` 用其中的时间规划每次 prefill，`engine/src/runtime/ane_products.cpp` 运行图。任何模型都用这一种：候选矩阵由 `Sdx.products()` 从 .sdx 的张量表找出（各层 `attn.*`，以及不是 MoE 的层的 `ffn.*`），不看架构的名字；没有专家的模型只有 `product`。

图在 `<framework>-<weight_bits>bit/`，说明写在模型的[描述符](schedule.md)里，字段 `neural_engine`；同时有 `manifest.json` 时只用这一种。目前只有 Core ML、8 bit。图不含权重，所以不记录来源张量，换一个形状相同的模型也能用。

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

数值约定：`w ≈ 输入 / 256 × scale`。图内必须先把每个 token 除以它的最大绝对值，最后乘回来，否则 ANE 会静默算错（ADR-015 ②）。

**以前的位置。** 描述符里没有 `neural_engine` 时，引擎读图旁边的 `products.json`：字段相同，另有 `format`（`"sydrix-ane-products"`）和 `version`（`5`；也读没有 `of` 的 `4` 和也没有 `groups` 的 `3`），没有 `weight_bits`。`scripts/dev ane-calibrate <模型> --adopt` 把它移进描述符，不用重测；移走以后，2026-12-25 之前的引擎就找不到它了。

校准记录是上一级的 `plan-products.json`，引擎不读。其中 `seen` 是模型读真实文本时的 `busiest`（按每块的 token 数：最忙的专家、第二忙的专家……各得到多少份额，各层平均）和 `largest`（FFN 输出的最大绝对值）；图的列数和 `shrink` 由它们算出。
