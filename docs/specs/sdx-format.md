---
title: ".sdx 权重文件格式 v1"
slug: "sdx-format"
source: "local"
status: "accepted"
updated: "2026-12-09"
tags: [spec, sdx, weight-format, mmap]
summary: "Sydrix 自有权重格式 v1：16 字节前导 + JSON 头 + 64 KiB 对齐的张量数据区，mmap 零拷贝；JSON 头字段、张量条目、dtype（f32/f16/q8g128/q4g64）平面排布与读取校验已于 P1.0 定稿。参考 BaseRT .base v1。"
---

# `.sdx` 权重文件格式 v1

> 实现：写入 `crates/sydrix-convert/src/sdx.rs`（`write_streaming`，由 `sydrix convert` 调用）；读取 `engine/src/format/sdx_file.cpp`（`inspect_sdx` 只查前导，`read_sdx_header` 按 §2.6 解析并校验 JSON 头）。跨语言往返测试：`crates/sydrix/tests/cross_language.rs`。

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

### 2.1 示例（Qwen3-0.6B，q4g64，节选）

```json
{
  "format": "sdx",
  "model_id": "qwen3-0.6b",
  "converter": {"name": "sydrix-convert", "version": "0.1.0"},
  "source": {"kind": "hf", "id": "Qwen/Qwen3-0.6B", "revision": "<40 位 commit sha>"},
  "arch": { "...": "ArchDescriptor，见 arch-descriptor.md" },
  "tokenizer": {"embedded": false, "files": ["tokenizer.json", "tokenizer_config.json"]},
  "tensors": [
    {"name": "tok_embd", "dtype": "q4g64", "shape": [151936, 1024], "layout": "row_major",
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
| `source` | object | ✅ | `{"kind": "hf", "id": string, "revision": string \| null}`。模型权重统一从 Hugging Face 获取：`id` 是 HF repo id（如 `Qwen/Qwen3-0.6B`），`revision` 是下载时的 HF commit sha（从无法确定 sha 的本地目录转换时为 `null`）。v1 只有 `"hf"`，其他来源以后按 §3 新增取值。只用于溯源，引擎不据此分支 |
| `arch` | object | ✅ | ArchDescriptor（[arch-descriptor.md](arch-descriptor.md)）。格式层只检查它是对象，内容由加载期 §6 校验 |
| `tokenizer` | object | ✅ | v1 只允许 `{"embedded": false, "files": [string, ...]}`：分词器不进 `.sdx`，转换器把 `files` 里列出的文件原样复制到 `.sdx` 所在目录，Rust 前端从那里读取。引擎不读这个字段 |
| `tensors` | array | ✅ | 张量条目，见 §2.3 |
| `metadata` | object | ✅ | 自由键值，可为空对象。引擎忽略；转换器可写量化配置等说明 |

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
| `q8g128` | 2，且 `in % 128 == 0` | **对称**，每行沿 `in` 每 128 个一组。两个平面：① `qs`：`int8 [out][in]`，偏移 0；② `scales`：`f16 [out][in/128]`，偏移 `S = align256(out·in)`。`bytes = S + out·(in/128)·2`。反量化 `w = scale · q` |
| `q4g64` | 2，且 `in % 64 == 0` | **非对称**，每行沿 `in` 每 64 个一组。三个平面：① `qs`：`uint8 [out][in/2]`，偏移 0，元素 `2j` 在低 4 位、`2j+1` 在高 4 位；② `scales`：`f16 [out][in/64]`，偏移 `S = align256(out·in/2)`；③ `biases`：`f16 [out][in/64]`，偏移 `B = S + align256(out·(in/64)·2)`。`bytes = B + out·(in/64)·2`。反量化 `w = scale · q + bias`，`q ∈ [0, 15]` |

- 用平面而不是交错块（如 llama.cpp 的 `block_q8_0`）：每个平面都 256 字节对齐，GPU 内核可以做对齐的向量化读取；需要更适合某个内核的排布时，用新的 `layout` 取值表达。
- **1 维张量（norm 权重、偏置）一律 `f32`**：体积可忽略，省掉精度问题。
- `tok_embd` 可以量化；`tie_embeddings: true` 时它同时充当输出层。
- 参考量化方法（转换器实现，不属于格式本身）：`q8g128` 取 `scale = max|w| / 127`、`q = round(w / scale)`；`q4g64` 取 `bias = min(w)`、`scale = (max(w) − min(w)) / 15`、`q = round((w − bias) / scale)`。全零组 `scale = 0`。
- bf16 源权重转 `f16` 时，转换器检查数值范围，超出 `±65504` 直接报错，不静默截断；落入 f16 subnormal 区间或被舍入成 0 的数量会在转换报告里打印（Qwen3-0.6B：0.199% 成为 subnormal，573 个刷成 0；正常范围内的值逐位不变）。

### 2.5 转换器的职责与确定性

- 张量名使用规范名，不保留原始框架的名字。
- 转换期完成：QKV 融合、gate+up 融合、量化。HF 的 `Linear.weight` 本来就是 `[out, in]`，`row_major` 下不需要转置。
- 输出**可复现**：同样的输入和转换器版本产生逐字节相同的文件。JSON 头用紧凑格式、键按字典序，不写时间戳等易变字段。

### 2.6 读取方校验（格式层）

在 [arch-descriptor.md](arch-descriptor.md) §6 的结构校验之前，读取方先做下列检查：

1. 头部是合法 JSON 对象，`format == "sdx"`，§2.2 的必填字段齐全且类型正确 → 否则 `SDX_ERR_FORMAT`。
2. 每个张量：`dtype`、`layout` 是已知取值 → 否则 `SDX_ERR_UNSUPPORTED`；维数和整除条件满足 §2.4、`bytes` 与计算值相等、`offset` 是 256 的倍数 → 否则 `SDX_ERR_FORMAT`。
3. 张量名唯一；按 `offset` 升序且不重叠；`data_offset + offset + bytes` 不超过文件大小 → 否则 `SDX_ERR_FORMAT`。
4. `xxh64` 只在调用方要求时校验，不匹配返回 `SDX_ERR_FORMAT`。

## 3. 兼容性规则

- 只增不改：新增字段不需要升版本；改变既有字段的含义或二进制布局时，`format_version` 加 1。
- 读取方遇到未知版本返回 `SDX_ERR_UNSUPPORTED`，遇到格式错误返回 `SDX_ERR_FORMAT`。
