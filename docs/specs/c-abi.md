---
title: "Sydrix C ABI"
slug: "c-abi"
source: "local"
status: "accepted"
updated: "2026-12-10"
tags: [spec, c-abi, ffi]
summary: "C++ 引擎与 Rust 前端之间唯一的跨语言边界：设计规则、版本规则、P0 已实现函数与 P1 签名（模型加载、会话、prefill/decode、采样、调控、统计，P1.3–1.5 已实现）及当前实现限制。"
---

# Sydrix C ABI

> 头文件：`engine/include/sydrix/sydrix.h`（实现以头文件为准，本文件是它的设计说明）。Rust 侧：`crates/sydrix-sys`（原始声明）+ `crates/sydrix`（安全封装）。
> 状态：**accepted**（P0 定稿）。§3 是 P0 实现的函数；§4 的签名已在 P1.3–1.5 全部实现（实现现状与限制见 §4.7）。P1 实现时如需改动，在同一次提交里先改本文件。

## 1. 规则

1. 只用 C 类型；对象一律是不透明句柄（`sdx_runtime*`、`sdx_model*`、`sdx_session*`），由对应的 `*_destroy` 释放，`*_destroy(NULL)` 是空操作。
2. 所有传入传出的结构体都以 `uint32_t struct_size` 开头。调用方必须先用 `*_init()` 填默认值（它会写好 `struct_size`）。引擎按调用方给的 `struct_size` 读写，**旧调用方 + 新引擎**可以共存：新增字段只追加在末尾。
3. 返回 `sdx_status`；失败时 `sdx_last_error()` 返回本线程最近一次失败的信息。绝不跨边界抛异常，C++ 侧所有入口都要兜住异常并转成 `SDX_ERR_INTERNAL`。
4. 计算单元用位掩码 `SDX_UNIT_CPU | SDX_UNIT_GPU | SDX_UNIT_ANE`；资源档位 `sdx_profile` 在创建 runtime 时确定，之后只能通过 `sdx_runtime_set_pacing` 做细调。
5. 引擎返回的字符串（`sdx_version_string`、`sdx_last_error`）归引擎所有：前者永久有效，后者在同一线程下一次调用 Sydrix 函数之前有效。
6. 输出缓冲区由调用方分配，引擎不在 ABI 上返回需要调用方 `free` 的内存。

### 1.1 线程模型

- `sdx_runtime` 可以跨线程共享，但同一时刻只能有一个线程调用以它为参数的函数（前端负责串行化，`sydrix-server` 本来就把请求串行化）。
- 一个 `sdx_session` 同一时刻只能被一个线程使用；不同 session 可以在不同线程，但它们共享同一套计算单元，引擎内部排队。
- 引擎内部的线程（ANE 调度线程、CPU 工作线程）对调用方不可见。

### 1.2 版本规则

- `SDX_ABI_VERSION` 是一个整数。**任何**不兼容改动（删函数、改签名、改已有字段的含义或位置、改枚举值）都要加 1。只追加字段或函数不加版本。
- Rust 侧 `sydrix-sys` 在编译期常量里记录自己期望的版本，`Runtime::new` 启动时和 `sdx_abi_version()` 比较，不相等就拒绝运行。
- P1 结束前接口视为不稳定，允许改动，但每次改动都要同步本文件并加版本号。

## 2. 公共类型

| 类型 | 说明 |
| :--- | :--- |
| `sdx_status` | `SDX_OK=0`、`INVALID_ARGUMENT=1`、`IO=2`、`FORMAT=3`、`UNSUPPORTED=4`、`DEVICE=5`、`INTERNAL=6`；P1 追加 `OUT_OF_MEMORY=7`、`CONTEXT_FULL=8` |
| `sdx_profile` | `SDX_PROFILE_DEDICATED=0`、`SDX_PROFILE_COMPANION=1`（含义见 development-plan.md §6） |
| `SDX_UNIT_*` | `CPU=1<<0`、`GPU=1<<1`、`ANE=1<<2`、`ALL` |

## 3. P0 已实现

| 函数 | 作用 |
| :--- | :--- |
| `uint32_t sdx_abi_version(void)` / `const char* sdx_version_string(void)` | 版本 |
| `void sdx_runtime_config_init(sdx_runtime_config*)` | 默认值：dedicated、全部单元、内置 metallib 路径 |
| `sdx_status sdx_runtime_create(const sdx_runtime_config*, sdx_runtime**)` / `void sdx_runtime_destroy(sdx_runtime*)` | 创建和销毁 runtime；探测 CPU/GPU/ANE |
| `sdx_status sdx_runtime_device_info(const sdx_runtime*, sdx_device_info*)` | GPU 名称、统一内存、GPU 推荐工作集、P/E 核数、ANE 核数、可用单元 |
| `sdx_status sdx_runtime_selftest(sdx_runtime*)` | GPU 冒烟内核 `k_add_f32`；没有 metallib 时返回 `UNSUPPORTED` |
| `sdx_status sdx_file_inspect(const char* path, sdx_file_info*)` | 校验 `.sdx` 前导（[sdx-format.md](sdx-format.md) §1） |
| `const char* sdx_last_error(void)` | 线程局部错误信息，永不为 NULL |

结构体布局（Rust 侧有 `size_of` 断言守护）：

```c
typedef struct sdx_runtime_config {      /* 32 bytes */
  uint32_t struct_size;
  sdx_profile profile;
  uint32_t allowed_units;       /* SDX_UNIT_* mask; units not present on the machine are ignored */
  const char* metallib_path;    /* NULL = built-in default path */
  uint32_t memory_wait_seconds; /* 0 = use $SYDRIX_MEMORY_WAIT or fail immediately (ADR-007 ⑥) */
} sdx_runtime_config;

typedef struct sdx_device_info {         /* 104 bytes */
  uint32_t struct_size;
  char gpu_name[64];
  uint64_t unified_memory_bytes;
  uint64_t gpu_recommended_working_set_bytes;
  uint32_t cpu_performance_cores, cpu_efficiency_cores;
  uint32_t ane_cores;        /* 0 if the Neural Engine is not reachable through Core ML */
  uint32_t available_units;  /* SDX_UNIT_* mask, intersected with allowed_units */
} sdx_device_info;

typedef struct sdx_file_info {           /* 32 bytes */
  uint32_t struct_size, format_version;
  uint64_t header_bytes, data_offset, file_bytes;
} sdx_file_info;
```

## 4. P1 定稿签名

### 4.1 日志

```c
typedef enum sdx_log_level { SDX_LOG_DEBUG = 0, SDX_LOG_INFO = 1, SDX_LOG_WARN = 2, SDX_LOG_ERROR = 3 } sdx_log_level;
typedef void (*sdx_log_fn)(sdx_log_level level, const char* message, void* user);

/* Process-wide. NULL restores the default (stderr, WARN and above). The callback may be called
 * from engine-internal threads and must be thread-safe. */
void sdx_set_log_callback(sdx_log_fn fn, void* user, sdx_log_level min_level);
```

### 4.2 模型

```c
typedef struct sdx_model sdx_model;

typedef struct sdx_load_options {
  uint32_t struct_size;
  uint32_t flags;          /* SDX_LOAD_VERIFY_CHECKSUMS = 1u << 0 (xxh64 of every tensor, slow) */
  const char* calib_dir;   /* NULL = $SYDRIX_HOME/calib/<chip-id>/<model-id>/ ; missing => GPU-only plan */
} sdx_load_options;

typedef struct sdx_model_info {
  uint32_t struct_size;
  char model_id[128];      /* .sdx header "model_id" (sdx-format.md §2.2), NUL-terminated, truncated */
  uint32_t vocab_size;
  uint32_t n_layers;
  uint32_t context_length; /* trained maximum, from the ArchDescriptor */
  uint32_t placed_units;   /* SDX_UNIT_* actually used by the loaded PlacementPlan */
  uint64_t weight_bytes;   /* mapped weight bytes */
} sdx_model_info;

void sdx_load_options_init(sdx_load_options* options);
sdx_status sdx_model_load(sdx_runtime* runtime, const char* sdx_path,
                          const sdx_load_options* options /* NULL = defaults */, sdx_model** out_model);
void sdx_model_destroy(sdx_model* model);   /* all its sessions must be destroyed first */
sdx_status sdx_model_info_get(const sdx_model* model, sdx_model_info* out_info);
```

加载期完成：mmap、校验 ArchDescriptor（`validate()`）、读取 roofline 与代价表、生成并固定 PlacementPlan 和 ExecutionPlan。运行期不再搜索放置。

### 4.3 会话（一段对话的 KV/状态）

```c
typedef struct sdx_session sdx_session;

typedef enum sdx_kv_dtype { SDX_KV_DEFAULT = 0, SDX_KV_F16 = 1, SDX_KV_Q8 = 2 } sdx_kv_dtype;

typedef struct sdx_session_options {
  uint32_t struct_size;
  uint32_t max_context;    /* 0 = min(model context_length, what fits) */
  sdx_kv_dtype kv_dtype;   /* DEFAULT = profile decides (dedicated f16, companion q8) */
  uint32_t flags;          /* SDX_SESSION_CLAMP_CONTEXT = 1u << 0 */
} sdx_session_options;

void sdx_session_options_init(sdx_session_options* options);
sdx_status sdx_session_create(sdx_model* model, const sdx_session_options* options, sdx_session** out_session);
void sdx_session_destroy(sdx_session* session);

/* Appends tokens to the context and runs the forward pass; the logits of the last token are kept
 * for the next decode call. The engine chunks internally (prefill buckets); the caller may also
 * split a long prompt to stay responsive. SDX_ERR_CONTEXT_FULL leaves the session unchanged. */
sdx_status sdx_session_prefill(sdx_session* session, const int32_t* tokens, size_t n_tokens);

/* Samples ONE token from the pending logits, appends it and runs its forward pass.
 * allowed_mask: NULL = unconstrained; otherwise a bitmap of ceil(vocab_size / 32) words,
 * bit (t % 32) of word (t / 32) set = token t allowed (computed by sydrix-guide). */
sdx_status sdx_session_decode(sdx_session* session, const sdx_sampling* sampling,
                              const uint32_t* allowed_mask, size_t mask_words, int32_t* out_token);

/* Prefix KV reuse: keep the first keep_tokens tokens, drop the rest (keep_tokens <= n_tokens). */
sdx_status sdx_session_truncate(sdx_session* session, size_t keep_tokens);
size_t sdx_session_n_tokens(const sdx_session* session);
size_t sdx_session_max_context(const sdx_session* session);
```

- 每次 `decode` 只出一个 token：约束解码的 mask 每一步都变，前端也需要逐 token 流式输出。MTP / 投机解码在 P5 追加 `sdx_session_decode_n`，不改本函数。
- 停止条件（EOS、停止串、最大长度）完全由前端判断；取消就是不再调用。
- 前缀复用：前端比较新请求与 session 里已有的 token 序列，求最长公共前缀后 `truncate`，再 `prefill` 剩余部分。

### 4.4 采样

```c
typedef struct sdx_sampling {
  uint32_t struct_size;
  float temperature;          /* 0 = greedy (argmax), other fields ignored */
  float top_p;                /* 1 = off */
  uint32_t top_k;             /* 0 = off */
  float min_p;                /* 0 = off */
  float repetition_penalty;   /* 1 = off; applied over the session's tokens */
  uint64_t seed;              /* per-call RNG seed; same seed + same state = same token */
} sdx_sampling;

void sdx_sampling_init(sdx_sampling* sampling);  /* greedy */
```

mask 先于温度和截断应用。处理顺序：mask → 重复惩罚（HF 式，history 中每个不同 token 只罚一次）→ `temperature == 0` 时取 argmax（并列取最小 id），否则温度 → top-k → top-p → min-p → 用 `seed` 初始化的 splitmix64 抽样。

D5 原定在 GPU 上采样。P1 先在 CPU 上对共享内存中的 logits 采样（零拷贝，不分配内存）；移到 GPU 与 P2 的性能工作一起做，接口不变。

### 4.5 资源调控、内存感知与统计（ABI v2，ADR-007）

```c
typedef enum sdx_memory_pressure {
  SDX_PRESSURE_NORMAL = 0, SDX_PRESSURE_WARN = 1, SDX_PRESSURE_CRITICAL = 2
} sdx_memory_pressure;

typedef enum sdx_watchdog_level {
  SDX_WATCHDOG_L0_NORMAL = 0, SDX_WATCHDOG_L1_TIGHTEN = 1,
  SDX_WATCHDOG_L2_THROTTLE = 2, SDX_WATCHDOG_L3_RELEASE = 3
} sdx_watchdog_level;

typedef struct sdx_memory_plan {
  uint32_t struct_size;
  uint32_t max_context, fit_context, model_context_length;
  uint64_t weight_bytes, state_bytes, state_bytes_per_token, activations_bytes, total_bytes;
  uint64_t available_bytes, profile_budget_bytes, system_reclaimable_bytes, headroom_bytes;
  uint32_t fits;
  uint32_t pressure_level;
} sdx_memory_plan;

void sdx_memory_plan_init(sdx_memory_plan* plan);
sdx_status sdx_memory_estimate(const sdx_runtime* runtime, const char* sdx_path,
                               const sdx_session_options* options, sdx_memory_plan* out_plan);

typedef struct sdx_pacing {
  uint32_t struct_size;
  uint32_t max_command_buffer_us;  /* 0 = profile default (dedicated 50000, companion 4000) */
  uint32_t gpu_duty_cycle_pct;     /* 100 = no throttling */
  uint64_t memory_budget_bytes;    /* 0 = profile default */
} sdx_pacing;

typedef struct sdx_stats {
  uint32_t struct_size;
  uint64_t prefill_tokens, decode_tokens;
  double prefill_seconds, decode_seconds;
  uint64_t resident_bytes;         /* weights + KV/state + scratch currently resident */
  double unit_busy_fraction[3];    /* [cpu, gpu, ane], since the last stats reset */
  uint64_t weights_bytes, state_bytes, activations_bytes, staging_bytes, peak_resident_bytes;
  uint64_t memory_budget_bytes, available_bytes, system_reclaimable_bytes, headroom_bytes;
  uint64_t swap_used_bytes;
  uint32_t pressure_level;         /* sdx_memory_pressure */
  uint32_t watchdog_level;         /* sdx_watchdog_level */
  char watchdog_reason[64];
  uint64_t max_cb_gpu_us;          /* peak single CB GPU time since last reset */
  uint64_t command_buffer_count;   /* CBs committed since last reset */
  double cb_gap_seconds;           /* sum of GPU gaps between split CBs */
} sdx_stats;

void sdx_pacing_init(sdx_pacing* pacing);
sdx_status sdx_runtime_set_pacing(sdx_runtime* runtime, const sdx_pacing* pacing);
sdx_status sdx_runtime_stats(const sdx_runtime* runtime, sdx_stats* out_stats, int reset);

typedef void (*sdx_memory_fn)(sdx_watchdog_level level, sdx_memory_pressure pressure,
                              const char* reason, void* user);
void sdx_set_memory_callback(sdx_runtime* runtime, sdx_memory_fn fn, void* user);
```

### 4.6 状态码补充

| 码 | 何时返回 |
| :--- | :--- |
| `SDX_ERR_OUT_OF_MEMORY = 7` | 超出档位内存预算或系统内存不足 |
| `SDX_ERR_CONTEXT_FULL = 8` | `prefill`/`decode` 会超过 session 的 `max_context`；session 不变 |
| `SDX_ERR_MEMORY_PRESSURE = 9` | 内存压力看门狗触发 L2 暂停超时或 L3 主动中止并释放 StatePool（ADR-007 ④） |

### 4.7 P1 实现现状与限制

| 项 | 现状 |
| :--- | :--- |
| 放置 | 只用 GPU；`placed_units` 恒为 `SDX_UNIT_GPU`，`calib_dir` 暂被忽略（P3 起生效） |
| 权重 | 2-D 张量支持 `f16`、`q8_0`、`q4_k`、`q6_k`（后三种来自 GGUF，P1.6），其他 dtype 返回 `UNSUPPORTED`；同一模型里各张量可以不同，融合矩阵可以按行分段（[arch-descriptor.md](arch-descriptor.md) §5）；整个 `.sdx` 文件 mmap 后零拷贝包成一个 Metal buffer |
| 激活 / KV | 激活 f32，KV cache f16；`SDX_KV_Q8` 返回 `UNSUPPORTED`，`SDX_KV_DEFAULT` 在两个档位都是 f16 |
| 内存预算 | dedicated 为 GPU 推荐工作集的 90%，companion 为 7 GiB，`sdx_pacing.memory_budget_bytes` 可覆盖；模型或 KV 超预算返回 `OUT_OF_MEMORY` |
| `max_context = 0` | 取 `min(context_length, 预算扣除已驻留字节和 scratch 后能放下的 token 数)`；显式值大于 `context_length` 返回 `INVALID_ARGUMENT` |
| `truncate` | 截断后待用 logits 失效；下一次 `decode` 会先重算最后一个保留 token（KV 写入相同值） |
| `sdx_pacing` | 校验后保存；节流与命令缓冲时长上限从 P4 起生效 |
| `sdx_stats` | `unit_busy_fraction` 只统计 GPU（命令缓冲的 GPU 时间 / 墙钟时间）；CPU、ANE 为 0 |
| 零分配 | 解码路径上引擎自身不做堆分配（测试按调用方镜像区分统计）；Metal 驱动内部每个命令缓冲仍有少量分配，不在我们控制内 |
| 结构体布局 | `sydrix_capi.cpp` 的 `static_assert` 与 `crates/sydrix-sys` 的测试检查同一组大小 |

## 5. 不在 ABI 里的东西

分词、chat template、工具调用、HTTP、模型下载与转换——都在 Rust 侧（development-plan.md §3.1）。引擎只认 token id。
