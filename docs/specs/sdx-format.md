---
title: ".sdx 权重文件格式 v1"
slug: "sdx-format"
source: "local"
status: "accepted"
updated: "2026-12-31"
tags: [spec, sdx, weight-format, mmap]
summary: "Sydrix 自有权重格式 v1：16 字节前导 + JSON 头 + 64 KiB 对齐的张量数据区，mmap 零拷贝；JSON 头字段、张量条目、dtype（f32/f16/q8_0/q5_0/q4_k/q5_k/q6_k）平面排布与读取校验已于 P1.0 定稿，GGUF 来源的 dtype 随实现增补（ADR-002）；无人使用的自定义仿射格式 q8g128/q4g64 已于 P2 删除（ADR-006）；`metadata.requantized` 记录显式的有损二次量化（§2.7）。参考 BaseRT .base v1。"
---

# `.sdx` 权重文件格式 v1

> 实现：写入 `crates/sydrix-format/src/sdx.rs`（`write_streaming`，由 `sydrix convert`、`sydrix requantize` 和 `sydrix add-mtp` 调用）；读取 `engine/src/format/sdx_file.cpp`（`inspect_sdx` 只查前导，`read_sdx_header` 按 §2.6 解析并校验 JSON 头）。跨语言往返测试：`crates/sydrix/tests/cross_language.rs`。

## 1. 布局（全部小端）

| 偏移 | 长度 | 内容 |
| :--- | :--- | :--- |
| 0 | 4 | 魔数 `SYDX` |
| 4 | 4 | `u32 format_version`，当前为 `1` |
| 8 | 8 | `u64 header_len`：JSON 头的字节数 |
| 16 | `header_len` | UTF-8 JSON 头，必须是对象（紧凑格式，键顺序稳定） |
| … | 填 0 | 补齐到 `data_offset = align_up(16 + header_len, 65536)` |
| `data_offset` | 剩余 | 张量数据区：每个张量的偏移都相对 `data_offset`，且至少 256 字节对齐 |

64 KiB 对齐的作用：页对齐（4 KiB / 16 KiB）后可以直接 `mmap` 并用 `newBuffer(bytesNoCopy)` 交给 GPU，也方便以后给 ANE 做 IOSurface 视图。

## 2. JSON 头（P1 定稿，2026-12-09）

### 2.1 示例（Qwen3-0.6B，q4_k，节选）

```json
{
  "format": "sdx",
  "model_id": "qwen3-0.6b",
  "converter": {"name": "sydrix-convert", "version": "0.1.0"},
  "source": {"kind": "hf", "id": "Qwen/Qwen3-0.6B", "revision": "<40 位 commit sha>"},
  "arch": { "...": "ArchDescriptor，见 arch-descriptor.md" },
  "tokenizer": {"embedded": false, "files": ["tokenizer.json", "tokenizer_config.json"]},
  "tensors": [
    {"name": "tok_embd", "dtype": "q4_k",  "shape": [151936, 1024], "layout": "row_major",
     "offset": 0, "bytes": 87515136, "xxh64": "0123456789abcdef"},
    {"name": "layers.0.attn_norm", "dtype": "f32", "shape": [1024], "layout": "row_major",
     "offset": 87515136, "bytes": 4096, "xxh64": "…"}
  ],
  "metadata": {}
}
```

### 2.2 顶层字段

| 字段 | 类型 | 必填 | 说明 |
| :--- | :--- | :--- | :--- |
| `format` | string | ✅ | 固定为 `"sdx"` |
| `model_id` | string | ✅ | Sydrix 模型 ID（[development-conventions.md](../dev/development-conventions.md) §4 命名：`<family>-<size>[-<variant>]`，全小写），不含量化标识。C ABI `sdx_model_info.model_id` 取这里 |
| `converter` | object | ✅ | `{"name": string, "version": string}` |
| `source` | object | ✅ | `{"kind": "hf", "id": string, "revision": string \| null, "file"?: string}`。模型权重统一从 Hugging Face 获取：`id` 是 HF repo id（如 `Qwen/Qwen3-0.6B`），`revision` 是下载时的 HF commit sha（从无法确定 sha 的本地目录转换时为 `null`）。`file` 可选：权重来自仓库里的单个文件时（GGUF，一个仓库每种量化一个文件）记录文件名，如 `Qwen3-0.6B-Q8_0.gguf`（ADR-002）。v1 只有 `"hf"`，其他来源以后按 §3 新增取值。只用于溯源，引擎不据此分支 |
| `arch` | object | ✅ | ArchDescriptor（[arch-descriptor.md](arch-descriptor.md)）。格式层只检查它是对象，内容由加载期 §6 校验 |
| `tokenizer` | object | ✅ | v1 只允许 `{"embedded": false, "files": [string, ...]}`：分词器不进 `.sdx`，转换器把 `files` 里列出的文件原样复制到 `.sdx` 所在目录，Rust 前端从那里读取。引擎不读这个字段 |
| `tensors` | array | ✅ | 张量条目，见 §2.3 |
| `metadata` | object | ✅ | 自由键值，可为空对象。引擎忽略。`sydrix-convert` 写入：`quant`（源 GGUF 的量化类型名，如 `"Q8_0"`、`"Q4_K_M"`；只转换量化模型，ADR-004）；分词器文件不是从 `source` 那个仓库复制来时，`tokenizer_source: {"id", "revision"}` 记录实际来源（GGUF 仓库通常不带 `tokenizer.json`，转换器从原 HF 仓库取）；`sydrix requantize` 写出的文件另有 `requantized`，见 §2.7；`sydrix add-mtp` 写出的文件另有 `mtp_source: {"file"}`，是 MTP 块所在的 GGUF 的文件名：除了追加 `mtp.*` 张量和 `arch.heads`，它和原来的文件相同 |

### 2.3 张量条目

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `name` | string | 规范名（[arch-descriptor.md](arch-descriptor.md) §5），整个文件内唯一 |
| `dtype` | string | 见 §2.4 |
| `shape` | int 数组 | 逻辑形状，2 维张量写成 `[out, in]`；每一维 ≥ 1 |
| `layout` | string | 物理布局。v1 只有 `"row_major"`（各 dtype 的具体排布见 §2.4）。P2 的内核 tile 交织以**新增取值**的方式加入，读取方遇到不认识的取值返回 `SDX_ERR_UNSUPPORTED` |
| `offset` | int | 相对 `data_offset` 的字节偏移，256 的倍数 |
| `bytes` | int | 张量占用的字节数，必须等于按 §2.4 由 `dtype` + `shape` 算出的值 |
| `xxh64` | string | 对 `[offset, offset + bytes)` 这段字节算的 XXH64（seed 0），16 位小写十六进制。转换器总是写；引擎只在 `SDX_LOAD_VERIFY_CHECKSUMS` 时校验 |

`tensors` 按 `offset` 升序排列，区间互不重叠；张量之间的空隙填 0。

### 2.4 dtype 与 `row_major` 排布

记 `align256(x) = align_up(x, 256)`，`N` 为元素总数；2 维张量 `shape = [out, in]`，行主序（一行是一个输出通道的 `in` 个权重）。

| dtype | 允许的维数 | 排布与字节数 |
| :--- | :--- | :--- |
| `f32` | 1、2 | IEEE binary32，`bytes = 4N` |
| `f16` | 1、2 | IEEE binary16，`bytes = 2N` |
| `q8_0` | 2，且 `in % 32 == 0` | GGUF / llama.cpp 的 `Q8_0`，**对称**，每行沿 `in` 每 32 个一组。两个平面：① `qs`：`int8 [out][in]`，偏移 0；② `scales`：`f16 [out][in/32]`，偏移 `S = align256(out·in)`。`bytes = S + out·(in/32)·2`。反量化 `w = scale · q`。与 `block_q8_0`（`f16 d` + `int8 qs[32]`）逐位对应，转换只拆平面、不改数值 |
| `q5_0` | 2，且 `in % 32 == 0` | GGUF / llama.cpp 的 `Q5_0`，**对称**，每行沿 `in` 每 32 个一组。三个平面：① `qs`：每组 16 字节（偏移 0），字节 `l`（`l = 0..15`）的低 4 位是元素 `l`、高 4 位是元素 `16 + l` 的低 4 位；② `qh`：每组 4 字节（偏移 `H = align256(out·(in/32)·16)`），小端 `u32`，第 `i` 位是元素 `i` 的第 5 位；③ `scales`：`f16 [out][in/32]`（偏移 `S = H + align256(out·(in/32)·4)`）。`bytes = S + out·(in/32)·2`。反量化 `w = scale · (q − 16)`，`q ∈ [0, 31]`。与 `block_q5_0`（`f16 d` + `u8 qh[4]` + `u8 qs[16]`）逐位对应 |
| `q4_k` | 2，且 `in % 256 == 0` | GGUF / llama.cpp 的 `Q4_K`，**非对称**，每行沿 `in` 每 256 个一个超块（8 个 32 元子块）。三个平面，每个超块依次贡献：① `qs`：128 字节（偏移 0），即 `block_q4_K.qs` 原样：第 `c` 个 64 元段（`c = 0..3`）占 32 字节，字节 `32c + l` 的低 4 位是元素 `64c + l`、高 4 位是元素 `64c + 32 + l`；② `scales`：12 字节（偏移 `S = align256(out·(in/256)·128)`），即 `block_q4_K.scales` 原样（8 个 6 位 scale + 8 个 6 位 min 的打包，解法同 llama.cpp `get_scale_min_k4`）；③ `dm`：`f16 d, dmin` 共 4 字节（偏移 `D = S + align256(out·(in/256)·12)`）。`bytes = D + out·(in/256)·4`。反量化 `w = (d · sc) · q − (dmin · m)`，`q ∈ [0, 15]`，`sc`、`m` 是元素所在子块的 6 位值 |
| `q5_k` | 2，且 `in % 256 == 0` | GGUF / llama.cpp 的 `Q5_K`，**非对称**，即 `q4_k` 加一个第 5 位的平面。四个平面，每个超块依次贡献：① `qs`：128 字节（偏移 0），元素的低 4 位，排法同 `q4_k`；② `qh`：32 字节（偏移 `H = align256(out·(in/256)·128)`），字节 `l`（`l = 0..31`）的第 `j` 位（`j = 0..7`）是元素 `32j + l` 的第 5 位；③ `scales`：12 字节（偏移 `S = H + align256(out·(in/256)·32)`），同 `q4_k`；④ `dm`：`f16 d, dmin` 共 4 字节（偏移 `D = S + align256(out·(in/256)·12)`）。`bytes = D + out·(in/256)·4`。都是 `block_q5_K` 对应字段原样。反量化 `w = (d · sc) · q − (dmin · m)`，`q ∈ [0, 31]` |
| `q6_k` | 2，且 `in % 256 == 0` | GGUF / llama.cpp 的 `Q6_K`，**对称**，每行沿 `in` 每 256 个一个超块（16 个 16 元子块）。四个平面，每个超块依次贡献：① `ql`：128 字节（偏移 0）；② `qh`：64 字节（偏移 `H = align256(out·(in/256)·128)`）；③ `scales`：16 个 `int8`（偏移 `S = H + align256(out·(in/256)·64)`）；④ `d`：`f16` 2 字节（偏移 `D = S + align256(out·(in/256)·16)`）。`bytes = D + out·(in/256)·2`。`ql`、`qh`、`scales` 都是 `block_q6_K` 对应字段原样：超块分两个 128 元半块 `h`，半块内 `l = 0..31` 的 `ql[64h + l]`、`ql[64h + 32 + l]`、`qh[32h + l]` 合出元素 `128h + l`、`+32`、`+64`、`+96` 的 6 位值 `q`（低 4 位依次取前者低位、后者低位、前者高位、后者高位，高 2 位依次取 `qh` 的第 0–1、2–3、4–5、6–7 位）。反量化 `w = (d · sc) · (q − 32)`，`sc = scales[元素序号 / 16]` |

- 用平面而不是交错块（如 llama.cpp 的 `block_q8_0`）：每个平面都 256 字节对齐，GPU 内核可以做对齐的向量化读取；需要更适合某个内核的排布时，用新的 `layout` 取值表达。
- **1 维张量（norm 权重、偏置）一律 `f32`**：体积可忽略，省掉精度问题。
- `tok_embd` 可以量化；`tie_embeddings: true` 时它同时充当输出层。
- 量化 dtype 的平面统一这样排：每行切成若干组（`q8_0` / `q5_0` 32、`q4_k` / `q5_k` / `q6_k` 256），每组给每个平面贡献固定字节数，平面 0 从偏移 0 开始，后一个平面从前一个平面末尾向上取整到 256 处开始。这些 GGUF dtype 的大张量和 GGUF 文件里一样大（`q8_0` 每 32 个 34 字节、`q5_0` 每 32 个 22 字节、`q4_k` 每 256 个 144 字节、`q5_k` 每 256 个 176 字节、`q6_k` 每 256 个 210 字节），小张量多出的只是平面间的对齐填充。
- 源自 GGUF 的 dtype（`q8_0`、`q5_0`、`q4_k`、`q5_k`、`q6_k`）沿用 llama.cpp 的名字转小写（ADR-002 Q4），反量化结果与 GGUF 文件逐位相同。原先为自行量化预留的仿射格式 `q8g128` / `q4g64` 从未有转换器路径，已于 P2 删除（ADR-006）；真有只发布 bf16 的目标模型时，另写 ADR 重新加入。
- `f16` 矩阵只来自量化 GGUF 里留成 `F16` 的张量，按位照搬；不从 bf16 / f32 浮点模型转换（ADR-004）。

### 2.5 转换器的职责与确定性

- 张量名使用规范名，不保留原始框架的名字。
- 转换期完成：QKV 融合、gate+up 融合、量化。HF 的 `Linear.weight` 本来就是 `[out, in]`，`row_major` 下不需要转置。
- 输入只有 HF 上的量化 GGUF（ADR-004）。每个张量保留源文件里的类型（ADR-002 Q2、Q5），只做平面重排；1 维张量转成 `f32`（无损）。GGML 的维度顺序是 `ne[0] = in`，转换器换成 `[out, in]`。融合张量的各来源类型不同时（如 Q4_K_M 里 Q、K 是 `Q4_K`、V 是 `Q6_K`），不为凑成同一类型而重新量化，而是按行切成分段 `<名字>.part0`、`.part1`…（[arch-descriptor.md](arch-descriptor.md) §5），每段各自 dtype。矩阵类型目前支持 `Q8_0`、`Q5_0`、`Q4_K`、`Q5_K`、`Q6_K`、`F16`；`BF16` / `F32` 矩阵（浮点模型）和其他 GGUF 类型报错，唯一例外是 MoE 的 `ffn.router`，它在 GGUF 里不量化，按 `f32` 照搬。
- MoE 的专家张量在 GGUF 里是 3 维 `[n_experts, out, in]`（gate、up、down 各一个），转换器按专家交织成 2 维矩阵：每个专家的 gate 行后面接它的 up 行（[arch-descriptor.md](arch-descriptor.md) §5）。只搬动整行，不改数值。
- 转换器无损；有损的二次量化是另一个显式步骤（§2.7）。
- 输出**可复现**：同样的输入和转换器版本产生逐字节相同的文件。JSON 头用紧凑格式、键按字典序，不写时间戳等易变字段。

### 2.7 二次量化（`sydrix requantize`，有损）

转换器是无损的（§2.5）。唯一的例外是一个显式、单独的步骤：`sydrix requantize` 读一个已转换的 `.sdx`，把名字匹配模式、dtype 等于 `from` 的张量重新量化成 `to`，写成**新文件**；其他张量逐字节照搬（`xxh64` 不变），头部除 `tensors`（偏移按 §2.3 重新排布）和 `metadata.requantized` 外原样保留，`metadata.quant` 仍是原 GGUF 的量化类型名。目前只有 `q8_0` → `q5_0`。它不覆盖已有的文件，写到同目录的临时文件、完成后才改名。

`metadata.requantized` 是数组，每做一步追加一项（对结果再做一步时，旧的项保留）：

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `from`、`to` | string | dtype 名 |
| `pattern` | string | 张量名模式：按 `.` 分成几段，`*` 代表一段里的任意字符，不跨段 |
| `tensors` | string 数组 | 实际改动的张量名 |
| `source_file` | string | 这一步的输入文件名（不含目录） |
| `rule` | string | 量化规则：`"least-squares scale search"` |

不认识这个键的读取方照常工作：引擎只要求 `metadata` 是对象（§2.6），其余忽略；新文件的张量表满足 §2.3、§2.4。

`q8_0` → `q5_0`：分组不变（沿 `in` 每 32 个，组 `g` 还是组 `g`）。每组在 `±amax / k`（`k` 取 13 到 17，步长 0.5）里试若干个 scale，对每个按整数重新做最小二乘拟合，再按存储的 f16 scale 评估，取平方误差最小的；llama.cpp 的 `quantize_row_q5_0_ref`（`max / -16`）的结果也是候选之一，所以每个组的误差都不大于它。全零的组得到 scale 0、`q = 16`。结果不依赖线程数。

### 2.6 读取方校验（格式层）

在 [arch-descriptor.md](arch-descriptor.md) §6 的结构校验之前，读取方先做下列检查：

1. 头部是合法 JSON 对象，`format == "sdx"`，§2.2 的必填字段齐全且类型正确 → 否则 `SDX_ERR_FORMAT`。
2. 每个张量：`dtype`、`layout` 是已知取值 → 否则 `SDX_ERR_UNSUPPORTED`；维数和整除条件满足 §2.4、`bytes` 与计算值相等、`offset` 是 256 的倍数 → 否则 `SDX_ERR_FORMAT`。
3. 张量名唯一；按 `offset` 升序且不重叠；`data_offset + offset + bytes` 不超过文件大小 → 否则 `SDX_ERR_FORMAT`。
4. `xxh64` 只在调用方要求时校验，不匹配返回 `SDX_ERR_FORMAT`。

## 3. 兼容性规则

- 只增不改：新增字段不需要升版本；改变既有字段的含义或二进制布局时，`format_version` 加 1。
- 读取方遇到未知版本返回 `SDX_ERR_UNSUPPORTED`，遇到格式错误返回 `SDX_ERR_FORMAT`。
