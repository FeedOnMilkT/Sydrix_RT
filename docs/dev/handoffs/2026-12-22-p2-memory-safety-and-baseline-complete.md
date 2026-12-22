---
title: "交接：ADR-007 防卡死 M0–M6 与 P1 基线完成，准备进入 P2.4（2026-12-22）"
slug: "2026-12-22-p2-memory-safety-and-baseline-complete"
source: "local"
status: "accepted"
updated: "2026-12-22"
tags: [handoff, p2, memory, adr-007, stress, baseline, bench, next-steps]
summary: "2026-12-22 会话交接：ADR-007（M0–M6）全部实现并通过 5/5 实机压力验收（修复了 LockedState 缺少移动构造、惰性 mmap 权重二次花费、首块未校准 CB 切分 3 个实测问题）；P2.3 三款模型（0.6B/1.7B/4B q4_k_m）P1 基线已采集并写入 tools/bench/baselines/；C++ 57/57 + Rust 52/52 全部通过。下一步：拆分提交（待用户确认），然后进入 P2.4 GPU 性能优化。"
---

# 交接：ADR-007 防卡死 M0–M6 与 P1 基线完成，准备进入 P2.4（2026-12-22）

> 接手时先读本文件，再按需打开链接的文档。前序状态见 [`2026-12-10-p2-memory-safety-in-progress.md`](2026-12-10-p2-memory-safety-in-progress.md)。计划与规范以 [`development-plan.md`](../development-plan.md)、[`development-conventions.md`](../development-conventions.md) 为准；本文件只记录写作时的状态，之后不改。

## 1. 一句话状态

**P2.0–P2.3 + ADR-007（M0–M6）全部完成并实机验收通过；P1 基线已落盘。** 下一步：按用户确认拆分提交工作区改动，然后按 [ADR-006](../../kb/decisions/adr-006-p2-scope-and-decisions.md) 启动 **P2.4 GPU 性能优化**。**所有改动尚未提交**，HEAD 仍是 `ae28105`。

## 2. 仓库与环境

| 项 | 状态 |
| :--- | :--- |
| 提交 | HEAD 仍是 `ae28105`，工作区累积了 P2.0–P2.3 与 ADR-007（M0–M6）+ 3 份 P1 基线 JSON。建议拆分提交：① P2.0–P2.3（调研笔记、B、A′、bench 工具、1.7B、P1 基线）② ADR-007 M0–M6（C ABI v2 + 记账/准入/看门狗/CB 时长上限/全机协调/stress 工具）。提交前先问用户。 |
| 构建与测试 | 引擎：`cmake --build --preset dev && ./build/dev/engine/sydrix_engine_tests`（支持按子串过滤单测，如 `./build/dev/engine/sydrix_engine_tests memory`）；Rust：`PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH" cargo test --workspace`；压力验收：`scripts/dev stress --model qwen3-4b --quant q4_k_m --skip-build`；GPU 槽查询/止损：`scripts/dev gpu-status` / `scripts/dev gpu-stop`。 |
| 机器与模型 | Apple M2 Pro 16 GB；`~/.sydrix/models/` 有 `qwen3-0.6b/{q8_0,q4_k_m}`、`qwen3-1.7b/q4_k_m`、`qwen3-4b/{q8_0,q4_k_m}`；`llama-bench` 在 `~/.sydrix/tools/llama.cpp/b13151/build/bin/llama-bench`。 |
| 工作纪律 | 同机同时只允许一个模型/GPU 重任务（现已由 M5 `MachineCoordinator` 跨进程强制串行）；不用 8B 及以上 dense 模型。 |

## 3. 本次完成了什么（ADR-007 M1–M6 + P1 基线）

### M1：统一记账（完成并验证）
- 修正 `engine/tests/test_memory.cpp`（合成模型 `context_length`、删除自比较、按 Metal 对小 buffer 走驱动 suballocator 的行为校准 ±16 KiB/buffer 容差）；`engine/tests/test_main.cpp` 增加可选子串过滤参数。

### M2：系统余量准入、`sdx_memory_estimate` 与 `sydrix mem`
- `engine/src/runtime/memory.{hpp,cpp}`：
  - `SystemMemory::probe()`：读取 `hw.memsize`、`host_statistics64`（按 `<mach/vm_statistics.h>` 注释用 `free_count + inactive_count + purgeable_count`，避免 `free_count` 与 `speculative_count` 重复计页）、`vm.swapusage`、`kern.memorystatus_vm_pressure_level`、`task_vm_info.phys_footprint`。
  - 保底线：dedicated `max(2 GiB, 12% RAM)`，companion `max(4 GiB, 25% RAM)`；`warn`/`critical` 压力否决一切增长。
  - **关键修复**：准入扣除本进程尚未进入 `phys_footprint` 的惰性预留 `self_uncommitted = max(0, ledger.total - phys_footprint)`，避免 `Model::load` 后紧接着 `Session::create` 二次花费同一块 `system_reclaimable`。
- C ABI 升至 `SDX_ABI_VERSION = 2`（同步更新 `engine/include/sydrix/sydrix.h`、`engine/src/capi/sydrix_capi.cpp`、`docs/specs/c-abi.md`、`crates/sydrix-sys`、`crates/sydrix`）：
  - 新增 `sdx_memory_estimate`（仅读 `.sdx` 头、零分配）、`sdx_session_max_context`、`SDX_SESSION_CLAMP_CONTEXT`（卡片默认上下文自动截短并打 warning）、扩展 `sdx_stats`（248 字节，含分项占用、系统余量、swap、压力/看门狗状态、峰值 CB 时长与 CB 间隙）。
- `crates/sydrix-cli/src/main.rs` 新增 `sydrix mem [model] [--quant Q] [--ctx N]`；`crates/sydrix-server/src/worker.rs` 默认上下文启用截短并回传实际 `max_context`。

### M3：MemoryWatchdog（L1–L3）与 server 503
- `engine/src/runtime/watchdog.{hpp,cpp}`：250 ms 轮询 + macOS `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` 即时唤醒；L1/L2/L3 立即升级、5 s 逐级退回滞回；稳态轮询与热路径原子读取 **零堆分配**（固定 `char[64]` + `shared_ptr` 探测函数）。
- 新增 `SDX_ERR_MEMORY_PRESSURE = 9`、`sdx_set_memory_callback`；`Session` 实现 L1 companion 让步、L2 prefill 暂停/decode 降速、L3 立即中止并调用 `release_state()` 释放 `StatePool`。
- `crates/sydrix-server/src/{worker.rs,api.rs}` & `crates/sydrix-cli/src/chat.rs`：新增 `finish_reason = "memory_pressure"`、L3 丢弃 `Session`（companion 同时卸载 `Model` 权重）、L2/L3 时 `/v1/chat/completions` 返回 `503 Service Unavailable` + `Retry-After: 5`。

### M4：命令缓冲时长上限与自适应 prefill
- `engine/src/backends/metal/{ops,gpu_forward}.{hpp,cpp}`：新增 `MetalOps::split_point()`（128 槽栈数组，零堆分配，单次 `sync()` 仅等最后一个 CB，统计 `max_cb_gpu_seconds`、`cb_gap_seconds`、`cb_count` 与 `Impacting Interactivity`）。
- `engine/src/runtime/session.{hpp,cpp}`：dedicated 默认 50 ms / companion 默认 4 ms；prefill 首块保守 64 token 且未校准首块按 1 层/CB 切分，之后按每层实测耗时自适应块大小与 `layers_per_cb`；超 10× 或 `Impacting Interactivity` 时块减半并告警。
- `crates/sydrix-cli/src/bench.rs` 输出 JSON 新增 `max_cb_gpu_us`、`command_buffer_count`、`cb_gap_seconds`。

### M5：全机 GPU 重任务协调与 `gpu-stop`
- `engine/src/runtime/coordinator.{hpp,cpp}`：通过 `$SYDRIX_HOME/run/memory.json` + `memory.lock`（`flock`）登记全机进程并独占唯一 GPU 重任务槽（`kill(pid, 0)` 自动清理死进程、同 PID 可重入、跨 PID 互斥；`LockedState` move-only）。
- 支持 `SYDRIX_MEMORY_WAIT` 与 `sdx_runtime_config.memory_wait_seconds`（引擎测试/`smoke`/`bench` 默认 600 s，`run`/`serve` 默认 0 s）。
- `tools/bench/gpu_slot.py`、`tools/bench/run_bench.py`（`llama-bench` / `mlx-lm` 外部对照前先占槽）、`scripts/dev gpu-status` & `scripts/dev gpu-stop`。

### M6：`tools/bench/stress/` 与 5/5 实机验收
- 新增 `tools/bench/stress/{CMakeLists.txt,probe.cpp,balloon.py,run_stress.py}` 与 `scripts/dev stress`（`sydrix_stress_probe` 独立进程：16 ms Metal blit 延迟 + 1 ms 定时器抖动 + 250 ms swap/压力采样）。
- 实机验收结果（`qwen3-4b:q4_k_m`，dedicated，日志在 `.scratch/bench/20261222-stress/`）：
  - `single`：PASS（自动截短 ctx 16384→5622，`swap_delta = 0.0 MB`，压力 `normal`，GPU 探针 `p99 = 2.50 ms / max = 4.04 ms`）
  - `balloon`：PASS（气球在半保底线安全停涨，看门狗进 L1，`swap_delta = 0.0 MB`，GPU 探针 `p99 = 2.38 ms / max = 3.65 ms`）
  - `prefill-2048`：PASS（峰值单 CB **`44.9 ms`** < 50 ms 上限，`swap_delta = 0.0 MB`，GPU 探针 `p99 = 25.68 ms / max = 37.67 ms`）
  - `two-procs`：PASS（两进程均退出 0，`max_concurrent_gpu_slots = 1`，第 2 进程排队 1.2 s）
  - `moe-7gb`：PASS（叠加 3 GiB 合成预留后按保底线干净拒绝，`swap_delta = 0.0 MB`）

## 4. P1 基线数据（2026-12-22，M2 Pro 16-core GPU，Release）

对照本机 `llama.cpp b13151`（Metal + FA，raw 输出在 `.scratch/bench/20261222-p1-baseline-*`）：

| 模型（`q4_k_m`） | `pp512` (t/s) | vs llama | `tg128@d0` (t/s) | vs llama | 有效带宽 (GB/s) | `tg128@d1024` (t/s) | 基线文件 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `qwen3-0.6b` | 512.7 | 0.154× | 65.85 | 0.315× | 26.2 | 16.97 | `tools/bench/baselines/bench-qwen3-0.6b-q4_k_m-apple-m2-pro-16gc.json` |
| `qwen3-1.7b` | 176.0 | 0.141× | 31.03 | 0.287× | 34.4 | 13.22 | `tools/bench/baselines/bench-qwen3-1.7b-q4_k_m-apple-m2-pro-16gc.json` |
| `qwen3-4b` | 66.5 | 0.138× | 14.49 | 0.289× | 36.2 | 8.31 | `tools/bench/baselines/bench-qwen3-4b-q4_k_m-apple-m2-pro-16gc.json` |

> **P2 退出门槛（4B `q4_k_m`，见 ADR-006）**：`tg128@d0 ≥ 144 GB/s`（75% roofline）且 `≥ 1.1× llama.cpp (55.1 t/s)`；`pp512 ≥ 0.9× llama.cpp (433.5 t/s)`；`0.6B`/`1.7B` 同样 `tg128@d0 ≥ 1.1× llama.cpp`（230 / 119 t/s）。

## 5. 验证快照

- **C++ 引擎**：`./build/dev/engine/sydrix_engine_tests` **57/57 通过**（含 0.6B `q8_0`/`q4_k_m` golden、零堆分配解码 `0 engine heap allocations`、M1–M5 全套单测）。
- **Rust & Python**：`cargo fmt --all --check`、`cargo clippy --workspace --all-targets -- -D warnings`、`ruff check tools/` 全过；Rust 单测 + 跨语言 e2e 52/52 通过；`sydrix smoke qwen3-4b --quant q4_k_m` 5/5 通过（注意 `smoke_models.rs` 全跑需本机可用内存 > 4.1 GiB 才能装下 `4b:q8_0`）。

## 6. 下一步（P2.4 GPU 性能优化）

1. （可选，先问用户）拆分提交工作区里的 `P2.0–P2.3` 与 `ADR-007 M0–M6`。
2. 按 [ADR-006](../../kb/decisions/adr-006-p2-scope-and-decisions.md) 启动 **P2.4**：
   - 先逐 kernel 测有效带宽，核对 `docs/kb/thesis/notes/` 里引用的 llama.cpp / MLX 源码细节；
   - 重写 **decode GEMV**（按 dtype 抽共享反量化内循环，为 P5 MoE Indexed GEMV 留接缝；补 `Q4_0` 作对照）；
   - 优化 **decode attention**（单遍内加宽并行，实测阈值后再开 Flash-Decoding split-K，预留滑动窗口起点）；
   - **GPU 采样** + 新增多 token 的 `sdx_session_generate`（为投机解码留口子）；
   - **算子融合**（目标每层 dispatch 从 ~14 降到 6–7）；
   - **simdgroup_matrix GEMM + FlashAttention-2 prefill**（保留 M=2–8 小 M 路径，阈值进 `ChipProfile`）。
3. **P2.5 验收**：跑齐 0.6B / 1.7B / 4B 对照基准，写 `docs/kb/decisions/bench-p2-gpu-m2pro.md` 并更新基线。
