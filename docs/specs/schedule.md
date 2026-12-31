---
title: "调度描述符的磁盘格式 v1"
slug: "schedule"
source: "local"
status: "draft"
updated: "2026-12-25"
tags: [spec, calibration, gpu, schedule]
summary: "每个「模型 × 量化 × 芯片」一份 <.sdx 文件名>.schedule.json，写明 GPU 内核怎样派发（矩阵按形状、注意力、MoE、逐元素内核、前向各一节）和 ANE 分走哪些工作。GPU 部分由 scripts/dev tune-gpu 写，ANE 部分由 scripts/dev ane-calibrate 写，引擎在加载时读一次。只影响速度，不影响结果；缺了、旧了、坏了都退回默认值。"
---

# 调度描述符的磁盘格式 v1

> 实现：写入 `tools/bench/kernels/tune_gpu.py`（`sections`）和 `tools/ane/calibrate_products.py`（`neural_engine`），两者都经过 `tools/bench/schedule_file.py`，只换自己的部分；读取 `engine/src/format/schedule.cpp`（文件和参数的检查）、`engine/src/runtime/model_source.cpp`（在哪里找）。各节的参数由用它的模块自己声明：`elementwise` 和 `matmul` 在 `kernels.cpp`，`passes` 在 `gpu_forward.cpp`，其余在 `ops_<家族>.cpp`。设计理由见 ADR-024。

## 1. 位置

`<calib_dir>/<.sdx 文件名去掉后缀>.schedule.json`。`<calib_dir>` 默认是 `$SYDRIX_HOME/calib/<chip-id>/<model-id>`。ANE 的图在同一个目录的 `ane/` 下（[ane-artifacts.md](ane-artifacts.md)）。

## 2. 内容

```json
{
 "format": "sydrix-schedule", "version": 1,
 "for": {"model": "mellum2.1-12b-instruct", "file": "q4_k_m.sdx", "chip": "apple-m2-pro-16gc"},
 "measured": {"created": "…", "macos": "27.3", "engine": "<提交>", "numbers": ["…"]},
 "sections": {
  "elementwise": {"threads": 256},
  "matmul": [{"dtype": "q5_0", "rows": 2304, "cols": 896, "groups": 1, "use": "expert_down",
              "rows_per_sg": 8, "sgs_per_tg": 2, "gemm_min_rows": 4}],
  "attention": {"decode_max_rows": 8, "decode_keys_per_sg": 16, "decode_min_sgs": 8,
                "decode_max_sgs": 32, "matrix_min_keys": 2048, "matrix_sgs": 128,
                "prefill_min_rows": 9},
  "moe": {"sort_min_rows": 16},
  "passes": {"side_by_side": 0, "prefill_ms": [[64, 132.4], [128, 195.2], [256, 320.1], [512, 579.2]]}
 },
 "neural_engine": {"framework": "coreml", "weight_bits": 8, "alone_ms": ["…"],
                   "context_ms": "…", "wake_ms": "…", "exact_first_tokens": 8, "sets": ["…"],
                   "about": {"…": "…"}}
}
```

引擎读 `format`、`version`、`sections` 和 `neural_engine`；`for`、`measured` 和 `neural_engine.about` 是给人和评测看的。`sections` 是 GPU 怎样干活，`neural_engine` 是 ANE 分走什么；没有后者就只用 GPU。它的字段见 [ane-artifacts.md §2](ane-artifacts.md)。

- **节名就是模块名。** 一个模型只有它用到的节：没有专家的模型没有 `moe`。
- **`matmul` 的一条适用于哪些矩阵，由它写出的 `dtype`、`rows`、`cols`、`groups`、`use` 决定**，没写的不限制。几条都适用时，后面的覆盖前面的。`tune-gpu` 写的文件里每个矩阵恰好一条，字段写全。
- `rows` 和 `cols` 都是 0 的一条，是 ANE 分走一部分行以后留给 GPU 的那些：形状要到 ANE 校准之后才知道，所以只按数据类型记。
- `use`：`dense`、`expert_gate_up`、`expert_down`。
- `matmul` 的 `gemm_min_rows` 和 `few_min_rows`：行数（一次前向的 token 数）从 `gemm_min_rows` 起用 32 个 token 一块的 GEMM；`few_min_rows`（默认 3，只对 `dense` 有效，没写就取默认值）起到 8 行为止用专为少量 token 做的一块（每个 simdgroup 32 行权重乘 8 个 token，权重只读一遍），在这个范围内它优先于前两者。写成很大的数就关掉它。
- `matmul` 的 `rows_per_sg_x3`、`rows_per_sg_x4`（只对 `dense` 有效，没写就取默认值）：3 个和 4 个 token 的前向（输入是 half，权重只读一遍）里，GEMV 每个 simdgroup 算几行。只有各 Block 都声明能接 3 到 4 行 half 输入时才用（`BlockFootprint::half_input_rows`，有专家层的模型不声明）。
- `passes.side_by_side`：1 表示一个 token 的前向里，一个矩阵的几部分并排跑，代价是其他算子之间各要一道屏障。
- `passes.prefill_ms`：`[[tokens, ms], …]`，`tokens` 递增。纯 GPU 在上下文开头、整个前向是一块时的用时。会话据此算出第一块多大：一层的用时不超过命令缓冲时限的八成，时限取自当时的档位。没有这张表，第一块是 64 个 token，量到用时以后再放大。之后仍然按实际用时调整。
- **先 GPU，后 ANE。** ANE 校准时引擎按 `sections` 干活，所以 `tune-gpu` 要先跑；它改了参数以后，`neural_engine` 里的时间就旧了，工具会提醒重跑 `ane-calibrate`。

## 3. 候选清单

校准工具要量什么，由引擎给出：`sydrix_kernel_profile --write-schedule <文件>` 写出 `{"sections": …, "trials": […]}`，`sections` 是这个模型用到的全部参数，`trials` 是各模块用 `format::Params` 声明的试法。

| 字段 | 含义 |
| :--- | :--- |
| `section`、`where` | 改哪一节；`matmul` 里改名字和值都与 `where` 相同的所有条目 |
| `names` | 一起改的参数 |
| `find: "fastest"` | `candidates` 的每一项给出 `names` 的全部值；在 `context` 个 token 的上下文后面 decode，取最快的。有 `rows` 时量的是一次 `rows` 个 token 的前向（每个 token 要 logits），没有就是一个 token |
| `find: "times"` | 不找最快的，只量：`candidates` 里每个 token 数的一次前向要多久，写成 `[[tokens, ms], …]`。取决于其他所有参数，所以最后量 |
| `find: "threshold"` | `candidates` 是从小到大的规模：`size` 为 `rows` 时是一次前向的 token 数，为 `context` 时是上下文长度。找从哪个规模起，另一种做法更快 |

**搜索只提名，改不改由复测决定**：搜索时最快的候选和原来的值交替着跑，4 到 12 对，直到变化的 99% 区间单侧不超过 0.3%（或变化的四分之一）；99% 确定更快、平均至少快 0.3% 才改。停下来的条件是区间够窄，不是「有了结论」，否则会把噪声当成差别。算法和标准都与整段对话的配对测速相同（`tools/eval/ab.py` 的 `paired_change`）。

**一次测约 0.9 秒，每种矩阵都量。** 噪声取决于测多久：Ling 一次只 decode 24 个 token（0.17 秒）时，配对的误差是 1.8%，128 个 token 时是 0.3%，所以 token 数按模型的速度定。也不按字节数跳过小矩阵：Ling 的 q5_0 矩阵只占 0.1% 的字节，却占 1.7% 的时间，跳过它让回答慢了约 0.8%。

以前的规则（快 1% 以上，复测 3 次取中位数，小于 8% 字节的矩阵不量）两头都不对：Qwen3.5-4B 稳定快 0.97% 的 `side_by_side` 被挡掉，而只看一次的时候，两个结构完全相同的 Mellum 得出过相反的切换点（4097 和 1536）。

`tune-gpu --only <参数名>` 只量这一个，从引擎的默认值开始，其他值不动。引擎后来新增的参数用它补量。

没有试法的参数保持默认值写进文件，例如 `moe.sort_min_rows`：它取决于真实文本里专家的分布，不能用编造的 token 量。

## 4. 缺了、旧了、坏了

| 情况 | 引擎怎么做 |
| :--- | :--- |
| 没有文件，或少一个参数 | 用默认值（M2 Pro 16 核上测的） |
| `format` 或 `version` 不对，不是 JSON | 整份不用，记一条警告 |
| 有引擎不认识的参数或节，或数值超出内核、这块 GPU 的范围 | 整份不用，记一条警告 |
| `sections` 有错，但 `neural_engine` 没有 | GPU 用默认值，ANE 照旧 |
| `neural_engine` 缺字段或超出范围，图不在，或位宽、框架不是要的那种 | 只用 GPU；前两种记一条警告 |
| `matmul` 的一条对不上任何矩阵 | 这条不起作用 |
| 通过 `LoadOptions::schedule` 直接给的描述符有错 | 拒绝加载：这是测试和测速工具用的，写错了要立刻知道 |

不核对权重的哈希：这些参数只取决于形状，形状对不上的自然不起作用。
