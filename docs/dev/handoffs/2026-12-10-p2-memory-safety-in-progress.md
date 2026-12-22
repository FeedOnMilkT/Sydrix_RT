---
title: "交接：P2.0–P2.2 完成，ADR-007 防卡死做到 M1 中途（2026-12-10）"
slug: "2026-12-10-p2-memory-safety-in-progress"
source: "local"
status: "accepted"
updated: "2026-12-10"
tags: [handoff, p2, memory, adr-007, refactor, bench, next-steps]
summary: "2026-12-10 第二次会话交接：P2.0 调研笔记、P2.1 B（MetalOps + Block，逐位不变）、P2.2 A′（dtype 单表、删 q8g128/q4g64、跨语言 e2e）、P2.3 bench 工具、Qwen3-1.7B 已完成并验证；8B dense 撤下并删除文件。笔记本整机卡死一次，查明原因后写了 ADR-007（防卡死，accepted）：M0 完成并验证，M1 代码已写完但尚未编译。全部改动未提交。"
---

# 交接：P2.0–P2.2 完成，ADR-007 防卡死做到 M1 中途（2026-12-10）

> 接手时先读本文件，再按需打开链接的文档。计划与规范以 [`development-plan.md`](../development-plan.md)、[`development-conventions.md`](../development-conventions.md) 为准；本文件只记录写作时的状态，之后不改。

## 1. 一句话状态

**P2.0–P2.2 完成并验证；ADR-007（防卡死）M0 完成，M1 写到一半。** 下一步：M1 编译、测试通过，然后按顺序做 M2–M6，全部完成后再开始 P2.4 的性能工作（[ADR-007](../../kb/decisions/adr-007-memory-ledger-and-awareness.md) 实施顺序）。**所有改动都还没有提交**（用户没要求提交），HEAD 仍是 `ae28105`。

## 2. 仓库与环境

| 项 | 状态 |
| :--- | :--- |
| 提交 | 无新提交，工作区约 70 个文件改动 / 新增（`git status`）。建议提交时按块拆分：① P2.0–P2.3（调研笔记、B、A′、bench、1.7B、文档）② M0 ③ M1（编译、测试通过后）。提交前先问用户。 |
| 机器 | Apple M2 Pro 16 GB。用户日常开着 VS Code、Chrome、飞书、微信、Claude，合计约 7 GB |
| 构建 | 引擎：`cmake --build --preset dev && ./build/dev/engine/sydrix_engine_tests`（含真实模型 golden，约 5 分钟）；Rust：`PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH" cargo test --workspace`；clang-format 用 `xcrun --find clang-format` |
| 模型 | `~/.sydrix/models/` 下有 `qwen3-0.6b/{q8_0,q4_k_m}`、`qwen3-1.7b/q4_k_m`（新）、`qwen3-4b/{q8_0,q4_k_m}`。**8B 已按用户要求删除**（模型目录、GGUF blob、HF 快照）。没有下载 MLX 格式权重 |
| 对照工具 | llama.cpp `b13151`（commit `f7c9e791`）构建在 `~/.sydrix/tools/llama.cpp/b13151/build/bin/llama-bench`；mlx-lm 0.32.2 装进了 `tools/` 的 uv 环境 |
| 残留 | `.scratch/experiments/20261210-ref-src/`（llama.cpp、MLX 源码浅克隆）、`.scratch/experiments/20261210-bitcheck/`（对拍日志），都可以删 |

## 3. 本次做了什么（位置索引）

### P2.0 调研与决定
- [ADR-006](../../kb/decisions/adr-006-p2-scope-and-decisions.md) 记录 P2 的范围、6 个 MoE / MTP 接缝、验收口径（带宽 ≥ 75% 只看 4B q4_k_m，**不上 8B dense**），以及调研后对 P2.4 的修正：
  - 先按内核测有效带宽；
  - decode attention 先在单遍内加宽并行，split-K 按阈值实测后再开；
  - 投机解码只留接口；
  - bench 加 Q4_0 作对照。
- 四篇笔记在 `docs/kb/thesis/notes/` 下：flash-attention-and-flash-decoding、llama-cpp-metal-kernels、mlx-metal-kernels、apple-silicon-inference-optimizations。笔记里的数字多经转述，进入设计前要回源码核对。

### P2.1 B：前向拆成算子层 + Block
- `engine/src/backends/metal/ops.{hpp,cpp}`：`MetalOps` 每次前向一个，栈上对象，持有那次前向的命令缓冲。`Kernels` 一次加载。
- `engine/src/blocks/block.hpp`：单一 `Block` 基类（`kind / footprint / bind / encode`），`BlockFootprint`，`WeightBinder`，`BlockIo`。`GqaBlock`、`DenseSwigluBlock` 自己绑定权重。`registry.cpp` 用两张表按 kind 建 Block。
- `runtime/weight_ref.hpp`、`runtime/chip_profile.hpp`（最小，只有 `elementwise_threads`）。StatePool 每层一块 state buffer，所有 Block 共用一块 scratch。`GpuForward` 只剩层循环。
- **验证：** 在改前、改后两个 worktree 跑 golden，6 组 prefill 的 logits 和全部 tap 的 FNV 哈希完全相同；零分配测试通过；decode 时 Metal 框架内的分配从 384 次降到 288 次。实施记录写在 [ADR-005](../../kb/decisions/adr-005-structure-consolidation.md)「实施记录」一节。

### P2.2 A′：dtype 单表
- C++ 测试侧：`engine/tests/reference/dtype_codec.{hpp,cpp}`，缺行时编译失败。
- Rust：`sydrix_format::sdx::DTYPES`，加上 `sydrix_convert` 的 `GGUF_DTYPES`。
- `engine_e2e.rs` 从 1 个用例扩到 5 个（q8_0 / q4_k / q6_k / f16 / 混合，平面尺寸都不是 256 的倍数），做过变异检验。
- 删除 q8g128 / q4g64，[sdx-format.md](../../specs/sdx-format.md) 已同步。

### P2.3 bench 工具（基线还没测）
- `crates/sydrix-cli/src/bench.rs`（`sydrix bench`，带宽模型只在 `decode_bytes()` 一处）。
- `tools/bench/run_bench.py`、`tools/bench/compare/build_llama_cpp.sh`，入口是 `scripts/dev bench` / `bench-deps`。
- 写 bench 的 agent 留下的说明：
  - llama-bench 的 tg 用 `-p 0`，Metal 下没验证过，报错就改成 `-p 1`；
  - mlx_lm.benchmark 不支持上下文深度参数；
  - 端到端冒烟命令是 `scripts/dev bench qwen3-0.6b --quant q4_k_m -p 128 -n 16 -d 0 -r 1 --warmup 0 --topic smoke`，因为当时 GPU 被占用一直没跑通。
- **基线要等 M5（GPU 排队）完成后、在机器空闲时测。**

### Qwen3-1.7B
- `configs/models/qwen3-1.7b.toml`，已在 `card.rs` 注册，来源 `unsloth/Qwen3-1.7B-GGUF`（官方 GGUF 仓库没有 Q4_K_M）。冒烟 5/5 通过。

### 验证快照（M0 之前）
- 引擎测试 45/45 通过；`cargo fmt --check`、`clippy -D warnings`、`cargo test --workspace` 全部通过（smoke 覆盖 0.6B / 1.7B / 4B）。

## 4. 整机卡死事件与 ADR-007

**发生了什么。** 16:40–16:52 之间同时在跑：两个 worktree 的对拍构建与测试、一个 agent 的 8B 冒烟、另一个 agent 的 llama-bench。系统日志显示：
- 可用内存一度降到约 22 MB（1431 页）；
- 内核杀掉近千个空闲进程；
- swap 用到 9.1 / 10 GB。

**实验结论。** `.scratch` 下的 swift 探针显示：GPU 读过的 no-copy buffer 会被整块 wire，空闲约 10 秒后才释放。另一条卡死路径是 P1 的 prefill，一个 512 token 的命令缓冲在 4B 上要跑约 7.9 秒。

**ADR-007（accepted）。** [adr-007-memory-ledger-and-awareness.md](../../kb/decisions/adr-007-memory-ledger-and-awareness.md)，开发计划里登记为 P2.M。M0–M6 依次是：
- M0：档位透传；
- M1：账本；
- M2：按系统余量与保底线准入，加估算接口；
- M3：看门狗 L1–L3；
- M4：命令缓冲时长上限；
- M5：全机 GPU 重任务槽与 `gpu-stop`；
- M6：stress 验收。

**工作纪律（已写入 Claude 记忆）。** 这台机器上同一时间只允许一个加载模型或 GPU 重的任务，subagent 也一样；不用 8B 及以上的 dense 模型。

### M0（完成并验证）
- `WorkerOptions { profile, max_context }`，按档位取卡片上下文的逻辑收在 `worker.rs` 一处，Runtime 用正确的档位创建。CLI 里重复的 `chat::Profile` 已删，`CardProfiles::get(profile)` 是新加的。
- 所有卡片统一为 dedicated 16K、companion 8K。
- **验证：** clippy 通过；companion 下 4B q8_0 开 `--ctx 30000` 返回 `OutOfMemory ... at most 21432`，开 20000 正常运行。M0 之后没有再跑 `cargo test --workspace`。

### M1（代码已写，**没编译过**）
- 新增 `engine/src/runtime/memory.{hpp,cpp}`：`MemCategory`、`Reservation`（只能移动，析构即归还）、`MemoryLedger`（加锁；`reserve` / `available` / `usage` / `describe`）、`format_bytes`。
- `Runtime` 持有 `ledger_`，`set_pacing` 时同步预算；`add/sub_resident` 已删；C ABI 的 `resident_bytes` 改为读 `memory().usage().total`。
- `Model` 加载前先 `reserve(kWeights)`；Reservation 声明在 `file_` 之前，保证映射解除后才释放。
- `StatePool::create(gpu, ledger, …)` 先预留 activations 和 state，再分配。新增 `fixed_bytes`、`state_bytes`、`fit_context`；`scratch_bytes` 删除，`bytes_` 删除。
- `Session::create` 用 `fit_context` 求上下文，超额时报出分项明细和「at most N positions fit」。
- `MetalDevice::current_allocated_bytes()`。
- 新测试 `engine/tests/test_memory.cpp`（已加进 CMake）：账本单元测试；账本与 Metal 实际分配对账（每个 buffer 允许 16 KiB 页取整）；预算截短与拒绝；超预算的模型在映射前就被拒绝。
- **已知待办：**
  1. 先编译，修编译错误。
  2. test_memory 里有一行 `CHECK(ledger.usage().of(kState) == rt->memory().usage().of(kState))` 是自己和自己比较，删掉。
  3. 「Metal 实际分配 ≥ 账本」这条断言能否成立要实测：`currentAllocatedSize` 可能包含驱动内部分配，必要时只检查「差值 ≤ 页取整加一个小常数」。
  4. 跑全量引擎测试，确认零分配和 golden 仍然通过：账本加锁不应引入堆分配，decode 路径也不会调用 `reserve`。
  5. `cargo test --workspace`。

## 5. 下一步（按顺序）

1. **完成 M1**（见上面的待办）。
2. **M2：**
   - `SystemMemory::probe()`：用 `host_statistics64` 取 free + inactive + speculative + purgeable；注意 macOS 上没有 `os_proc_available_memory`。
   - 保底线：dedicated 取 max(2 GiB, 12% RAM)，companion 取 max(4 GiB, 25% RAM)。
   - `MemoryLedger::available()` 取档位余量和系统余量中较小的一个；探测源要可注入，方便测试。
   - `sdx_memory_estimate` C ABI，`sydrix mem`，扩展 `sdx_stats`。
3. **M3：** `MemoryWatchdog` 线程。每 250 ms 采样，并监听 `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`；读 sysctl `kern.memorystatus_vm_pressure_level` 和 `vm.swapusage`。按 L1 / L2 / L3 分级响应，带 5 s 滞回；server 返回 503；新增 `finish_reason = "memory_pressure"`。
4. **M4：** 在 MetalOps 的层边界切分命令缓冲（`split_point()`），时长上限 dedicated 50 ms、companion 4 ms；prefill 块大小按实测自适应，第一块 64 个 token。
5. **M5：** 用 `$SYDRIX_HOME/run/memory.json` 加 `flock` 做全机登记；GPU 重任务槽；`SYDRIX_MEMORY_WAIT` 等待模式（测试、smoke、bench 默认 600 s）；`scripts/dev gpu-stop`。
6. **M6：** `tools/bench/stress`，用交互探针、swap 增量和「气球」进程逐场景验收（ADR-007 的验收表）。
7. 然后在空闲机器上测 P1 基线（`scripts/dev bench`），开始 P2.4。

## 6. 踩过的坑

- zsh 的内建 `log` 会挡住系统命令，查系统日志要写 `/usr/bin/log show ...`。macOS 没有 `timeout` 命令。
- 全系统的 wired 计数噪声很大（其他应用会波动），判断某个 buffer 是否被 wire 要多次重复实验，或者改用按进程的统计。
- `sydrix` 的 debug 构建第一次运行 4B 时，prefill 几个 token 也要 3–4 秒。这是冷 mmap 缺页加管线编译的开销，不能当作性能数据。

## 7. 待用户决定

- 什么时候提交、怎么拆分提交。
- 是否下载 MLX 格式权重做 mlx-lm 对照（没下载）。
