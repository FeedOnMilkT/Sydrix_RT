---
title: ".sdx 权重文件格式 v1"
slug: "sdx-format"
source: "local"
status: "accepted"
updated: "2026-12-07"
tags: [spec, sdx, weight-format, mmap]
summary: "Sydrix 自有权重格式 v1：16 字节前导 + JSON 头 + 64 KiB 对齐的张量数据区，mmap 零拷贝；参考 BaseRT .base v1。"
---

# `.sdx` 权重文件格式 v1

> 实现：写入 `crates/sydrix-convert/src/sdx.rs`，读取 `engine/src/format/sdx_file.cpp`。跨语言往返测试：`crates/sydrix/tests/cross_language.rs`。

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

## 2. JSON 头（P1 定稿字段，当前为草案）

```json
{
  "format": "sdx",
  "converter": {"name": "sydrix-convert", "version": "0.1.0"},
  "source": {"kind": "hf", "id": "Qwen/Qwen3-0.6B", "revision": "<sha>"},
  "arch": { "...": "见 arch-descriptor.md" },
  "tokenizer": {"embedded": false},
  "tensors": [
    {"name": "layers.0.attn.qkv", "dtype": "q4g64", "shape": [4096, 1024],
     "offset": 0, "bytes": 2359296, "layout": "row_major_tile8x8", "xxh64": "…"}
  ],
  "metadata": {}
}
```

- 张量名使用**规范名**（由转换器从 HF 名映射过来），不保留原始框架的名字。
- 转换期完成：转置、QKV 融合、gate+up 融合、内核 tile 交织、量化（`f16`、`q8g128` 对称、`q4g64` 非对称）。
- 每个张量带 `xxh64` 校验（P1 实现）。

## 3. 兼容性规则

- 只增不改：新增字段不需要升版本；改变既有字段的含义或二进制布局时，`format_version` 加 1。
- 读取方遇到未知版本返回 `SDX_ERR_UNSUPPORTED`，遇到格式错误返回 `SDX_ERR_FORMAT`。
