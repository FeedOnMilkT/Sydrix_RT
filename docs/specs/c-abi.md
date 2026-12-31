---
title: "Sydrix C ABI"
slug: "c-abi"
source: "local"
status: "accepted"
updated: "2027-01-01"
tags: [spec, c-abi, ffi]
summary: "C++ 引擎与 Rust 前端之间唯一的跨语言边界：设计规则、版本规则、P0 已实现函数与 P1 签名（模型加载、会话、prefill/decode、采样、调控、统计，P1.3–1.5 已实现）、v3 的多 token sdx_session_generate（GPU 采样、两级流水线）、v5 的内存改动（估算带加载选项、统计分项含 Neural Engine、sdx_session_release）、v6 的拒收与首个 token 的 mask（让工具调用守住格式）、草稿（投机解码）及当前实现限制。"
---

# Sydrix C ABI

> 头文件：`engine/include/sydrix/sydrix.h`（实现以头文件为准，本文件是它的设计说明）。Rust 侧：`crates/sydrix-sys`（原始声明）+ `crates/sydrix`（安全封装）。
> 状态：**accepted**（P0 定稿）。§3 是 P0 实现的函数；§4 的签名已在 P1.3–1.5 全部实现（实现现状与限制见 §4.7）；§4.3.1 是 ABI v3 新增的 `sdx_session_generate`；v6 给它加了拒收；§4.3.2 和 §4.5 是 ABI v5 的内存改动；v7 去掉了 `SDX_ANE_INT4` 和 `sdx_model_info.shared_layers`（权重写进图里的旧 ANE 路径已删除）。P1 实现时如需改动，在同一次提交里先改本文件。

## 1. 规则

1. 只用 C 类型；对象一律是不透明句柄（`sdx_runtime*`、`sdx_model*`、`sdx_session*`），由对应的 `*_destroy` 释放，`*_destroy(NULL)` 是空操作。
2. 所有传入传出的结构体都以 `uint32_t struct_size` 开头。调用方必须先用 `*_init()` 填默认值（它会写好 `struct_size`）。引擎按调用方给的 `struct_size` 读写，**旧调用方 + 新引擎**可以共存：新增字段只追加在末尾。
3. 返回 `sdx_status`；失败时 `sdx_last_error()` 返回本线程最近一次失败的信息。绝不跨边界抛异常，C++ 侧所有入口都要兜住异常并转成 `SDX_ERR_INTERNAL`。
4. 计算单元用位掩码 `SDX_UNIT_CPU | SDX_UNIT_GPU | SDX_UNIT_ANE`；资源档位 `sdx_profile` 在创建 runtime 时确定，之后只能通过 `sdx_runtime_set_pacing` 做细调。
5. 引擎返回的字符串（`sdx_version_string`、`sdx_chip_id`、`sdx_last_error`）归引擎所有：前两个永久有效，最后一个在同一线程下一次调用 Sydrix 函数之前有效。
6. 输出缓冲区由调用方分配，引擎不在 ABI 上返回需要调用方 `free` 的内存。

### 1.1 线程模型

- `sdx_runtime` 可以跨线程共享，但同一时刻只能有一个线程调用以它为参数的函数（前端负责串行化，`sydrix-server` 本来就把请求串行化）。
- 一个 `sdx_session` 同一时刻只能被一个线程使用；不同 session 可以在不同线程，但它们共享同一套计算单元，引擎内部排队。
- 引擎内部的线程（ANE 调度线程、CPU 工作线程）对调用方不可见。

### 1.2 版本规则

- `SDX_ABI_VERSION` 是一个整数。**任何**不兼容改动（删函数、改签名、改已有字段的含义或位置、改枚举值）都要加 1。只追加字段或函数不加版本。
- Rust 侧 `sydrix-sys` 在编译期常量里记录自己期望的版本，`Runtime::new` 启动时和 `sdx_abi_version()` 比较，不相等就拒绝运行。
- P1 结束前接口视为不稳定，允许改动，但每次改动都要同步本文件并加版本号。
- **v5（ADR-020）**：`sdx_memory_estimate` 多一个 `load_options` 参数（改了签名）；`sdx_stats` 里 `staging_bytes` 改为 `neural_engine_bytes`（改了字段含义）；`sdx_memory_plan` 末尾追加 `neural_engine_bytes`；追加函数 `sdx_session_release`。
- **v6（ADR-022）**：`on_token` 的返回值 2 从“停止”变成“拒收”（改了含义），新的结束原因 `SDX_FINISH_REFUSED`；`sdx_generate_options` 末尾追加 `first_mask`、`first_mask_words`。
- **v8（ADR-009、ADR-018）**：`sdx_session_state_info` 多一个 `out_carry_bytes` 参数（改了签名），有循环层的模型不再返回 `UNSUPPORTED`；追加函数 `sdx_session_carry_export`、`sdx_session_carry_import`、`sdx_session_kept`。

## 2. 公共类型

| 类型 | 说明 |
| :--- | :--- |
| `sdx_status` | `SDX_OK=0`、`INVALID_ARGUMENT=1`、`IO=2`、`FORMAT=3`、`UNSUPPORTED=4`、`DEVICE=5`、`INTERNAL=6`；P1 追加 `OUT_OF_MEMORY=7`、`CONTEXT_FULL=8`；ADR-007 追加 `MEMORY_PRESSURE=9` |
| `sdx_profile` | `SDX_PROFILE_DEDICATED=0`、`SDX_PROFILE_COMPANION=1`（含义见[配置指南](../guide/configuration.zh-CN.md#资源档位)） |
| `SDX_UNIT_*` | `CPU=1<<0`、`GPU=1<<1`、`ANE=1<<2`、`ALL` |

## 3. P0 已实现

| 函数 | 作用 |
| :--- | :--- |
| `uint32_t sdx_abi_version(void)` / `const char* sdx_version_string(void)` | 版本 |
| `const char* sdx_chip_id(void)` | 本机芯片 ID，如 `apple-m2-pro-16gc`；校准目录和基准基线用它命名。永不为 NULL |
| `void sdx_runtime_config_init(sdx_runtime_config*)` | 默认值：dedicated、全部单元、内置 metallib 路径 |
| `sdx_status sdx_runtime_create(const sdx_runtime_config*, sdx_runtime**)` / `void sdx_runtime_destroy(sdx_runtime*)` | 创建和销毁 runtime；探测 CPU/GPU/ANE |
| `sdx_status sdx_runtime_device_info(const sdx_runtime*, sdx_device_info*)` | GPU 名称、统一内存、GPU 推荐工作集、P/E 核数、ANE 核数、可用单元 |
| `sdx_status sdx_runtime_selftest(sdx_runtime*)` | GPU 冒烟内核 `k_add_f32`；引擎的内核在这里不能运行时返回 `UNSUPPORTED`：没有 metallib，或 GPU 没有 simdgroup 矩阵运算（早于 M1 的，以及虚拟机里的 Apple Paravirtual device）。`sdx_model_load` 出于同样的原因拒绝 |
| `sdx_status sdx_file_inspect(const char* path, sdx_file_info*)` | 校验 `.sdx` 前导（[sdx-format.md](sdx-format.md) §1） |
| `const char* sdx_last_error(void)` | 线程局部错误信息，永不为 NULL |

结构体布局（Rust 侧有 `size_of` 断言守护）：

```c
typedef struct sdx_runtime_config {      /* 40 bytes */
  uint32_t struct_size;
  sdx_profile profile;
  uint32_t allowed_units;       /* SDX_UNIT_* mask; units not present on the machine are ignored */
  const char* metallib_path;    /* NULL = built-in default path */
  uint32_t memory_wait_seconds; /* 0 = use $SYDRIX_MEMORY_WAIT or fail immediately (ADR-007 ⑥) */
  uint32_t min_headroom_mib;    /* 模型需要时最少给系统留多少；0 = 按档位。只能调低（ADR-007 ②） */
  uint32_t squeeze_mib;         /* 内存不够时，加载模型前最多从闲置程序挤出多少；0 = 不挤（ADR-007 ②） */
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

typedef enum sdx_ane_weights {   /* weights that the Neural Engine gets for its matrix products */
  SDX_ANE_DEFAULT = 0,          /* INT8 */
  SDX_ANE_INT8 = 1, SDX_ANE_OFF = 2
} sdx_ane_weights;

typedef struct sdx_load_options {
  uint32_t struct_size;
  uint32_t flags;          /* SDX_LOAD_VERIFY_CHECKSUMS = 1u << 0 (xxh64 of every tensor, slow),
                              SDX_LOAD_DRAFT_HEAD = 1u << 1 (§4.3.3) */
  const char* calib_dir;   /* NULL = $SYDRIX_HOME/calib/<chip-id>/<model-id>/ ; missing => GPU-only plan */
  uint32_t ane_weights;    /* sdx_ane_weights; unknown values are INVALID_ARGUMENT */
  uint32_t reserved;       /* 0 */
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
  sdx_kv_dtype kv_dtype;   /* DEFAULT = f16 on both profiles; SDX_KV_Q8 is UNSUPPORTED for now */
  uint32_t flags;          /* SDX_SESSION_CLAMP_CONTEXT = 1u << 0, SDX_SESSION_DRAFTS = 1u << 1 */
} sdx_session_options;

void sdx_session_options_init(sdx_session_options* options);
sdx_status sdx_session_create(sdx_model* model, const sdx_session_options* options, sdx_session** out_session);
void sdx_session_destroy(sdx_session* session);

/* Appends tokens to the context and runs the forward pass; the logits of the last token are kept
 * for the next decode call. The engine chunks internally (prefill buckets); the caller may also
 * split a long prompt to stay responsive. SDX_ERR_CONTEXT_FULL leaves the session unchanged. */
sdx_status sdx_session_prefill(sdx_session* session, const int32_t* tokens, size_t n_tokens);

/* The same, but it can be given up: go_on (NULL = always go on) returns 0 for no. */
typedef int (*sdx_go_on_fn)(void* user);
sdx_status sdx_session_prefill_while(sdx_session* session, const int32_t* tokens, size_t n_tokens,
                                     sdx_go_on_fn go_on, void* user, size_t* out_n_tokens);

/* Samples ONE token from the pending logits, appends it and runs its forward pass.
 * allowed_mask: NULL = unconstrained; otherwise a bitmap of ceil(vocab_size / 32) words,
 * bit (t % 32) of word (t / 32) set = token t allowed (computed by sydrix-guide). */
sdx_status sdx_session_decode(sdx_session* session, const sdx_sampling* sampling,
                              const uint32_t* allowed_mask, size_t mask_words, int32_t* out_token);

/* Prefix KV reuse: keep the first keep_tokens tokens, drop the rest (keep_tokens <= n_tokens). */
sdx_status sdx_session_truncate(sdx_session* session, size_t keep_tokens, size_t* out_kept);
size_t sdx_session_n_tokens(const sdx_session* session);
size_t sdx_session_max_context(const sdx_session* session);
```

- 每次 `decode` 只出一个 token，mask 可以每一步都不同。要一次生成多个 token 用 §4.3.1 的 `sdx_session_generate`；它也能让文字守住语法，而且不必每一步都算 mask。
- `decode` 路径上的停止条件（EOS、停止串、最大长度）完全由前端判断；取消就是不再调用。`generate` 路径见 §4.3.1。
- **中途放弃 prefill** 用 `sdx_session_prefill_while`（追加的函数，版本号不变）。引擎在每次前向之前问一次 `go_on`；和神经引擎合跑的一次前向可能要几秒，所以每层之间也问。一旦回答 0，就不再问，返回 `SDX_OK`：已经跑完的前向留在上下文里，跑到一半的那一次作废。`*out_n_tokens` 是留下的 token 数，出错时也会写，不能为 `NULL`。少于 `n_tokens` 时可以接着 `prefill` 剩下的，或 `truncate` 之后换别的；直接 `decode` 会先重算最后一个 token 的 logits。
- `go_on` 在调用线程上执行，不能回调同一个 session，也不能让异常或 panic 穿过它。不要用“在外面把提示词切成小块”代替它：有循环层的模型把每次 `prefill` 的末尾当作可以退回的位置，数量有限，切块会把有用的位置挤掉。
- 前缀复用：前端比较新请求与 session 里已有的 token 序列，求最长公共前缀后 `truncate`，再从 `*out_kept` 开始 `prefill` 剩余部分。`*out_kept` 可能小于要求的长度，不能假定两者相等。有循环层的模型只能退回到留有状态的位置，每次 `prefill` 的末尾就是这样的位置；提示词末尾往往已经写了回复的开头（`<think>`），下一轮用户消息到来时模板会改写它，所以前端先 `prefill` 到用户消息的末尾，再 `prefill` 剩下的部分。
- `*out_kept` 是实际保留的 token 数。有循环层的模型退到这之前最近的保留点，例如上一个提示词的末尾（ADR-018）；其他模型是 `keep_tokens`，或者 0。模型有滑动窗口层时，引擎只保留这些层最近的一段状态（ADR-016），退得太远就只能从头开始。从曾经的最大长度往回 1024 个 token 以内总能保留。`out_kept` 不能为 `NULL`。

### 4.3.0 状态的导出与导入（ADR-009；v4 加了 `out_window`、`out_whole`、`whole`；v8 加了循环状态）

```c
sdx_status sdx_session_state_info(const sdx_session* session, uint64_t* out_bytes_per_token,
                                  uint64_t* out_layout_id, uint32_t* out_window,
                                  uint64_t* out_carry_bytes);
sdx_status sdx_session_state_export(const sdx_session* session, size_t first, size_t n, void* dst,
                                    size_t dst_bytes, int32_t* out_whole);
sdx_status sdx_session_state_import(sdx_session* session, const int32_t* tokens, size_t n,
                                    const void* src, size_t src_bytes, int32_t whole);
sdx_status sdx_session_carry_export(const sdx_session* session, size_t n_tokens, uint64_t offset,
                                    void* dst, size_t bytes);                               /* v8 */
sdx_status sdx_session_carry_import(sdx_session* session, uint64_t offset, const void* src,
                                    size_t bytes);                                          /* v8 */
sdx_status sdx_session_kept(const sdx_session* session, size_t keep_tokens, size_t* out_kept);  /* v8 */
```

- 把 token 区间 `[first, first + n)` 的状态复制成一段连续字节，或把这样一段接到上下文末尾。引擎只复制，不知道文件、配额和闲置；策略在 `sydrix-session-store` 和服务端。
- 缓冲大小必须等于 `n * bytes_per_token`。一段只能按导出时的 `n` 整段导入，前面的上下文也必须相同；换了模型文件或 `layout_id` 不同都不能导入（由调用方检查）。
- 循环层的状态不能按 token 拆开（ADR-018），所以另有一对函数。`*out_carry_bytes` 是它的大小，0 表示模型没有循环层。不为 0 时，要在 n 个 token 之后继续，除了这 n 个 token 的状态，还要有恰好第 n 个 token 处的循环状态。
- `sdx_session_carry_export` 复制第 n 个 token 处的循环状态的 `[offset, offset + bytes)`，每次复制多少由调用方定。session 已经没有那一处的状态时返回 `INVALID_ARGUMENT`；还有没有，用 `sdx_session_kept` 问：`kept(n)` 等于 n 就是有。
- `sdx_session_carry_import` 接到当前上下文的末尾，从 `offset` 0 开始依次导入，中间不能有缺口。最后一个字节到了才算数，在那之前 `prefill` 和 `decode` 返回 `INVALID_ARGUMENT`；中途 `truncate` 或再导入 token，就要从头开始。导入之后至少再 `prefill` 一个 token：直接 `decode` 需要最后一个 token 之前的状态，session 里没有，引擎只能把全部 token 重算一遍（结果仍然正确）。
- `sdx_session_kept` 返回 `sdx_session_truncate` 会保留多少个 token，但不改变 session。
- 导入不跑前向，之后没有待用 logits：下一次 `decode` 重算最后一个 token，和 `truncate` 之后一样。上下文放不下时返回 `SDX_ERR_CONTEXT_FULL`，session 不变。
- 滑动窗口层可能已经丢掉较早的状态：`*out_whole` 为 0 表示这一段不完整，缺的部分填 0；导入时把它原样交给 `whole`。要在 n 个 token 之后继续，最后 `*out_window` 个 token 的状态必须完整（0 表示总是完整），否则 `prefill` 和 `decode` 返回 `INVALID_ARGUMENT`，只能继续导入或 `truncate`。
- 只能在两次调用之间使用（session 本来就不能并发），生成循环里没有与它有关的代码。

### 4.3.1 多 token 生成（ABI v3，ADR-008 ⑤；v6 加了拒收和首个 token 的 mask，ADR-022）

```c
typedef enum sdx_finish_reason {
  SDX_FINISH_MAX_TOKENS = 0, SDX_FINISH_STOP_TOKEN = 1, SDX_FINISH_CONTEXT_FULL = 2,
  SDX_FINISH_CALLBACK = 3, SDX_FINISH_MEMORY_PRESSURE = 4, SDX_FINISH_REFUSED = 5  /* v6 */
} sdx_finish_reason;

typedef enum sdx_token_verdict {        /* v6 */
  SDX_TOKEN_GO_ON = 0, SDX_TOKEN_STOP = 1, SDX_TOKEN_REFUSE = 2
} sdx_token_verdict;

/* Returns an sdx_token_verdict. */
typedef int (*sdx_token_fn)(int32_t token, void* user);

typedef struct sdx_generate_options {   /* 64 bytes */
  uint32_t struct_size;
  uint32_t max_tokens;          /* 0 generates nothing */
  const sdx_sampling* sampling; /* NULL = greedy */
  const int32_t* stop_tokens;   /* NULL only when n_stop_tokens == 0 */
  size_t n_stop_tokens;
  sdx_token_fn on_token;        /* NULL = none */
  void* user;
  const uint32_t* first_mask;   /* v6: which tokens may come first; NULL = any */
  size_t first_mask_words;
} sdx_generate_options;

void sdx_generate_options_init(sdx_generate_options* options);  /* max_tokens = UINT32_MAX */
sdx_status sdx_session_generate(sdx_session* session, const sdx_generate_options* options,
                                uint32_t* out_n_tokens, sdx_finish_reason* out_reason);
```

- **语义**：反复“从待用 logits 采样一个 token、交给 `on_token`、追加到上下文、跑它的前向”，直到下面某个原因出现。每个采出的 token（**包括停止 token**）触发一次 `on_token`。结束原因按优先级：回调拒收 > 停止 token 在集合里 > 回调要求停止 > 已接受 `max_tokens` 个 > 上下文已满（下一个 token 会超过 `max_context`）。`SDX_FINISH_MEMORY_PRESSURE` 是看门狗 L3（或状态此前已被释放）：session 的状态已释放、历史清空，已接受的 token 数照常返回。
- **等价性**：返回后的历史、KV 和待用 logits 与连续调用同样次数的 `sdx_session_decode` 完全一致，之后继续 `decode`、`prefill`、`truncate` 都和 `decode` 建出来的 session 没有区别。
- **返回值**：上下文满、内存压力是结束原因，状态码为 `SDX_OK`；参数错误（`sampling` 非法、`stop_tokens` 为 NULL 而数量非 0、`struct_size` 过小）为 `SDX_ERR_INVALID_ARGUMENT`，没有预填内容时同 `decode`。`out_n_tokens` / `out_reason` 可为 NULL，非 NULL 时无论成败都会写入（失败时是出错前已接受的 token 数）。
- **回调**：在调用线程上执行，不得再调用本 session，也不得让异常 / panic 穿过它（Rust 封装会捕获 panic、停止、返回后重新抛出）。
- **采样**：贪心，以及 temperature + `top_k` ∈ [1, 64] + top-p + min-p，在 GPU 上执行；两步在飞：第 t + 1 步在第 t 步完成前就已编码提交，读取第 t 步在 GPU 上采出的 token，回调与编码下一步重叠。结束时已经在跑的那一步被丢弃（不进历史）。其余组合（`temperature > 0` 且 `top_k` 为 0 或 > 64、`repetition_penalty != 1`）在内部回到 CPU 采样器，逐步同步，结果与 `decode` 相同。GPU 路径的抽样与 CPU 一致（同样的顺序与规则，最小 id 赢并列，随机数来自 `step_seed(seed, 位置)`）；GPU 用 f32 而 CPU 用 f64 算概率，只有累计概率落在 top-p / min-p / 抽样边界几个 ulp 之内时才可能选出不同的 token。
- **拒收（v6）**：`on_token` 返回 `SDX_TOKEN_REFUSE` 时，这个 token 不算数：不进上下文，不计入 `out_n_tokens`，生成以 `SDX_FINISH_REFUSED` 结束，session 和没有采过它一样。要让文字守住一种语法，就拒收不合语法的 token，算出此处哪些合法，再以它为 `first_mask` 调用一次；不是贪心时还要换一个 `seed`。这样每个 token 的概率和每一步都用 mask 相同，而没有拒收时不多花任何时间（ADR-022）。
- **`first_mask`（v6）**：只管这次调用的第一个 token，格式同 `sdx_session_decode` 的 `allowed_mask`。这个 token 在 CPU 上采样，之后照常走 GPU。
- **拒收的开销**：流水线里已经在跑的下一步作废，待用 logits 还在，不重算。有循环层的模型例外：一次回复里第一次拒收时，之前的循环状态可能已被下一步覆盖，引擎从最近的保留点重算。带 `first_mask` 的调用会多留一个状态，之后的拒收就不用重算。
- 给 session 挂了 tap 或 profiler（仅内部测试）时也走逐步同步路径。
- **看门狗与统计**：每步之间按 `decode` 的规则查看门狗（L1 companion 让步、L2 降速、L3 释放并以 `MEMORY_PRESSURE` 返回），命令缓冲时长上限照常生效。`decode_tokens` 按被接受的 token 计，`decode_seconds` 是整个循环的墙钟时间（含回调），`gpu_seconds`、命令缓冲数与最大时长含被丢弃的那一步。
- **草稿**：session 带 `SDX_SESSION_DRAFTS` 时，一次前向可以接受多个 token，回调仍按 token 逐个触发，见 §4.3.3。

### 4.3.2 释放会话的状态（ABI v5，ADR-020 ⑦）

```c
sdx_status sdx_session_release(sdx_session* session);
```

- 一次放掉会话的状态（KV、激活、待用 logits）和 ANE 的图，模型仍然加载。这和生成途中到 L3 时引擎自己做的是同一件事：`sdx_session_generate` 以 `SDX_FINISH_MEMORY_PRESSURE` 返回之前，引擎已经调用过同一个内部入口。前端在**空闲**时遇到 L3（`sdx_set_memory_callback`），就在丢掉会话之前调用它，这样两条路径留下的是同一个状态。权重放不放仍由前端按档位（`sdx_host_policy`）决定。
- 之后历史为空，`sdx_session_n_tokens` 返回 0；需要状态的调用（`prefill`、`decode`、`state_export`、`state_import`）返回 `SDX_ERR_MEMORY_PRESSURE`，`generate` 返回 `SDX_OK`、0 个 token、`SDX_FINISH_MEMORY_PRESSURE`。要继续就销毁这个会话再建一个新的；新会话建好后，ANE 的图在内存够时按原来的数量重新加载，**不重新加载模型**。图坏了（引擎已经弃用）则不会恢复，直到模型重新加载。
- 调用两次没有问题，第二次什么也不做。`session` 为 `NULL` 返回 `SDX_ERR_INVALID_ARGUMENT`。和其他会话函数一样，只能在没有别的线程使用这个会话时调用，所以不能在 `generate` 的回调里调用；引擎自己的释放发生在引擎线程上，看门狗线程只发信号。

### 4.3.3 草稿（投机解码，ADR-025；追加的标志和函数，版本号不变）

```c
#define SDX_SESSION_DRAFTS (1u << 1)
sdx_status sdx_session_drafts(const sdx_session* session, uint64_t* out_passes, uint64_t* out_tried,
                              uint64_t* out_right);
```

- 带这个标志的 session，`sdx_session_generate` 会猜接下来的 token：找最后 3 个 token 上一次出现的地方，抄后面的最多 2 个，和已知的那个 token 一起跑一次前向，再逐个核对。适合重复上文的文字，例如改代码、按读到的内容写文件。猜不猜、猜几个，由这个 session 里猜中的比例和 GPU 实测的耗时决定，不合算就不猜。`decode` 和 `prefill` 不受影响。
- **MTP 块**（ADR-026）：加载时带 `SDX_LOAD_DRAFT_HEAD`、文件里又有 MTP 块（arch-descriptor.md §4.1）时，抄不到或抄得不够准的地方由它来猜，最多也是 2 个。它的权重和主干一起映射、计入 `weight_bytes`，没带标志时不映射。它只看自己跑过的最近 1024 个 token，不看提示词；只在词表的前 131072 个 token 里选。它的状态不导出，`state_export` 的格式不变。文件里没有 MTP 块时忽略这个标志。
- **文字不变**：每个位置都用自己的 logits 和自己的随机数（`step_seed(seed, 位置)`）照常采样，猜测只决定哪些位置一起算。只有一种例外：两个候选几乎并列时，一次算几个 token 的舍入不同，可能选中另一个，和换一种 prefill 分块一样。
- **语义不变**：停止 token、拒收、回调停止、`max_tokens`、上下文上限和内存压力都按 token 判断，返回之后的历史、状态和待用 logits 与没有猜过一样。一次拒收不会让有循环层的模型重算提示词。
- **哪些模型能用**：猜错之后要能退回。KV 缓存会被覆盖，不用退；循环层要由 Block 提供退回的办法（`gated_delta_net`、`kda` 有，`mamba2` 没有）；前向 2 到 3 个 token 时权重也必须只读一遍（有专家层的模型不行）。不能用的模型忽略这个标志，不报错。
- 走逐步同步路径时（见上）不猜。
- 多用的内存都在创建 session 时分配并计入 `fixed_bytes()`，`sdx_memory_estimate` 看同一个标志。
- `sdx_session_drafts` 给出 session 创建以来 `generate` 的前向次数、猜过的 token 数和猜中的数量；没有这个标志时都是 0。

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
sdx_status sdx_sampling_check(const sdx_sampling* sampling);
```

`sdx_sampling_check` 用 `decode` 和 `generate` 的同一套规则检查取值，不合格时返回 `SDX_ERR_INVALID_ARGUMENT`，`sdx_last_error` 写明是哪一项、允许什么范围。它不需要 runtime，所以前端可以在加载模型之前拒绝一个请求，也不必把规则抄一遍。

mask 先于温度和截断应用。处理顺序：mask → 重复惩罚（HF 式，history 中每个不同 token 只罚一次）→ `temperature == 0` 时取 argmax（并列取最小 id），否则温度 → top-k → top-p → min-p → 用 `seed` 初始化的 splitmix64 抽样。

`sdx_session_decode` 在 CPU 上对共享内存中的 logits 采样（零拷贝，不分配内存），它是参考实现；`sdx_session_generate`（§4.3.1）在 GPU 上采样，规则相同。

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
  uint64_t neural_engine_bytes;   /* v5 */
} sdx_memory_plan;

/* total_bytes = weights + state + activations + neural_engine，四项就是全部。
   neural_engine_bytes：模型和会话都就位之后，ANE 的图会占多少，没有图或放不下为 0。它是可选的，
   不影响 fits：fits 只回答模型不可缺的部分（权重和会话）放不放得下。
   system_reclaimable_bytes（这里和 sdx_stats 里相同）：空闲 + 文件缓存 + purgeable，见 ADR-007 ②。
   headroom_bytes：留给系统的内存。sdx_memory_plan 里是加载这个模型时会留的量，模型大时会缩小
   （ADR-007 ②「保底线随模型缩小」）；sdx_stats 里是当前生效的量 */
void sdx_memory_plan_init(sdx_memory_plan* plan);
sdx_status sdx_memory_estimate(const sdx_runtime* runtime, const char* sdx_path,
                               const sdx_load_options* load_options /* NULL = defaults */,
                               const sdx_session_options* options, sdx_memory_plan* out_plan);

typedef struct sdx_pacing {
  uint32_t struct_size;
  uint32_t max_command_buffer_us;  /* 0 = profile default (dedicated 50000, companion 4000) */
  uint32_t gpu_duty_cycle_pct;     /* 0 = profile default, 100 = no limit */
  uint64_t memory_budget_bytes;    /* 0 = profile default */
} sdx_pacing;

typedef struct sdx_stats {
  uint32_t struct_size;
  uint64_t prefill_tokens, decode_tokens;
  double prefill_seconds, decode_seconds;
  uint64_t resident_bytes;         /* weights + state + activations + neural engine, as held now */
  double unit_busy_fraction[3];    /* [cpu, gpu, ane], since the last stats reset */
  uint64_t weights_bytes, state_bytes, activations_bytes, neural_engine_bytes, peak_resident_bytes;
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

typedef struct sdx_host_policy {
  uint32_t struct_size;
  uint32_t release_model_on_pressure; /* at SDX_WATCHDOG_L3_RELEASE free the model as well */
  uint32_t idle_release_seconds;      /* free session and model after this long idle, 0 = never */
} sdx_host_policy;
sdx_status sdx_runtime_host_policy(const sdx_runtime* runtime, sdx_host_policy* out_policy);

typedef void (*sdx_memory_fn)(sdx_watchdog_level level, sdx_memory_pressure pressure,
                              const char* reason, void* user);
void sdx_set_memory_callback(sdx_runtime* runtime, sdx_memory_fn fn, void* user);
```

- **估算和加载看同一份东西**（v5）：`sdx_memory_estimate` 和 `sdx_model_load` 都从文件头和校准目录建出同一份计划，所以传给估算的 `load_options` 必须是之后传给 `sdx_model_load` 的那份：`ane_weights` 和 `calib_dir` 决定哪些 ANE 的图算数。`load_options` 为 `NULL` 等于 `sdx_load_options_init` 的默认值（int8 的图），和 `sdx_model_load(…, NULL, …)` 一致；`struct_size` 过小或 `ane_weights` 未知返回 `SDX_ERR_INVALID_ARGUMENT`，和 `sdx_model_load` 同。
- **分项对得上账**（v5）：估算的 `weight_bytes`、`state_bytes`、`activations_bytes`、`neural_engine_bytes` 等于之后加载模型并建出会话时账本里的对应项，差 0 字节；`sdx_stats` 里 `weights_bytes + state_bytes + activations_bytes + neural_engine_bytes == resident_bytes`。`neural_engine_bytes` 是系统为 ANE 的图锁定的内存，不出现在本进程的内存占用里，但账本照样记。`staging_bytes` 在 v5 之前恒为 0，从未使用，v5 里它的位置改作 `neural_engine_bytes`。

### 4.6 状态码补充

| 码 | 何时返回 |
| :--- | :--- |
| `SDX_ERR_OUT_OF_MEMORY = 7` | 超出档位内存预算或系统内存不足 |
| `SDX_ERR_CONTEXT_FULL = 8` | `prefill`/`decode` 会超过 session 的 `max_context`；session 不变 |
| `SDX_ERR_MEMORY_PRESSURE = 9` | 内存压力看门狗触发 L2 暂停超时或 L3 主动中止并释放 StatePool（ADR-007 ④）；会话的状态已被释放（引擎自己释放，或调用了 `sdx_session_release`）之后，需要状态的调用也返回它 |

### 4.7 P1 实现现状与限制

| 项 | 现状 |
| :--- | :--- |
| 放置 | Decode 只用 GPU。`calib_dir` 里有 ANE 图（[ane-artifacts.md](ane-artifacts.md)）时，第一个会话的状态分配完后，剩下的内存放得下的那几组图参与 prefill，`placed_units` 从那时起含 `SDX_UNIT_ANE`；没有图、图不匹配、内存不够放下所要的上下文、或会话的状态被释放（L3，或 `sdx_session_release`）之后，都退回纯 GPU，`placed_units` 随之改变，下一个会话在内存够时把放掉的图原样加载回来，不重新加载模型；ANE 出错的图不再恢复，直到模型重新加载。用哪个框架驱动 ANE 不经过 ABI |
| 权重 | 2-D 张量支持 `f16`、`q8_0`、`q4_k`、`q6_k`（后三种来自 GGUF，P1.6），其他 dtype 返回 `UNSUPPORTED`；同一模型里各张量可以不同，融合矩阵可以按行分段（[arch-descriptor.md](arch-descriptor.md) §5）；整个 `.sdx` 文件 mmap 后零拷贝包成一个 Metal buffer |
| 激活 / KV | 激活 f32，只有一次前向一两个 token（各 Block 都声明能接时到四个，有专家层的模型不到）时 matmul 的输入是 half（ADR-008 ②）；KV cache f16；`SDX_KV_Q8` 返回 `UNSUPPORTED`，`SDX_KV_DEFAULT` 在两个档位都是 f16 |
| 内存预算 | dedicated 为 GPU 推荐工作集的 90%，companion 为物理内存的 7/16（16 GB 机器上是 7 GiB），`sdx_pacing.memory_budget_bytes` 可覆盖；模型或 KV 超预算返回 `OUT_OF_MEMORY` |
| `max_context = 0` | 取 `min(context_length, 预算扣除已驻留字节和 scratch 后能放下的 token 数)`；显式值大于 `context_length` 返回 `INVALID_ARGUMENT` |
| `truncate` | 可能保留 0 个 token（§4.3）；截断后待用 logits 失效；下一次 `decode` 会先重算最后一个保留 token（KV 写入相同值） |
| `sdx_pacing` | 命令缓冲时长上限和 GPU 占空比都已生效，0 用档位默认值（ADR-012） |
| `sdx_host_policy` | 档位里引擎自己做不了的部分：模型和会话归调用方所有，由调用方释放。引擎只给数字，不检查是否照做 |
| `sdx_stats` | `unit_busy_fraction`：GPU 为命令缓冲的 GPU 时间 / 墙钟时间，ANE 为图调用时间 / 墙钟时间；CPU 为 0 |
| `generate` | 每步一个 GPU 采样前向，两步在飞；GPU 采样内核 `engine/shaders/sampling/k_sample.metal`；`logits` 为 `generate` 多留两行交替用的缓冲（v6 起，拒收时上一步的 logits 还在），另有 token 槽和候选暂存，都由 StatePool 分配并计入 `fixed_bytes()`；在 GPU 上采样但没有挂 tap / profiler 时不逐步同步 |
| 零分配 | 解码路径（`decode`、`generate` 的两条路径）上引擎自身不做堆分配（测试按调用方镜像区分统计）；Metal 驱动内部每个命令缓冲仍有少量分配，不在我们控制内 |
| 结构体布局 | `sydrix_capi.cpp` 的 `static_assert` 与 `crates/sydrix-sys` 的测试检查同一组大小；`sdx_generate_options` 为 64 字节（v6），`sdx_memory_plan` 为 104 字节（v5），`sdx_stats` 仍为 248 字节 |

## 5. 不在 ABI 里的东西

分词、chat template、工具调用、HTTP、模型下载与转换——都在 Rust 侧。引擎只认 token id。
