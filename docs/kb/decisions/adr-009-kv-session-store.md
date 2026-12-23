---
title: "ADR-009: 闲置会话的 KV 存到 SSD（与推理运行时解耦）"
slug: "adr-009-kv-session-store"
source: "local"
status: "accepted"
updated: "2026-12-23"
tags: [adr, p4, kv-cache, ssd, session-persistence, memory-pressure, privacy]
summary: "已实现（2026-12-23）。只在请求之间存取整段 KV，生成 token 时不做任何判断；引擎只提供两个无策略的原语（导出 / 导入一段 KV），何时存、存多少、淘汰谁由 Rust 侧的独立模块在单独线程上决定；早写晚丢；默认关闭。含文件格式、接口、实现时的改动和验收结果。"
---

# ADR-009：闲置会话的 KV 存到 SSD

> 已在 P4 实现，与设计不同的地方和实测见文末「实现记录」。依据见调研 [`kv-cache-ssd-offload.md`](../thesis/notes/kv-cache-ssd-offload.md)。标「估算」的数字尚未在引擎里实测。

## 背景

- 会话的 KV 目前只在内存里。看门狗到 L3 时直接丢弃，下次请求要重新 prefill。
- 4B 模型、4K 上下文：KV 共 0.60 GB；重新 prefill ≥ 8.8 s，从 SSD 读回约 0.19 s（估算，按本机实测 3.2 GB/s）。
- 用户的要求：可以动态控制，但不能拖慢推理，要与推理运行时解耦。

## 决策

### ① 时机：P4，不提前

- 它不提升单会话的解码速度，P3（ANE 与放置）也不依赖它。
- 它的触发信号来自 P4 的资源调控器，先做会返工。
- 要赶在 P5 之前：12B MoE 权重约 7 GB，留给 KV 的内存最紧。

### ② 只在请求之间存取，生成时零开销

**生成循环里不加任何代码**，连一个 `if` 都没有。存取只发生在这些时刻：

| 时刻 | 动作 |
| :--- | :--- |
| 一次请求结束后，会话闲置满 2 s | 把新增的 KV 追加写盘 |
| 看门狗升到 L1，且没有请求在跑 | 立即写，不等 2 s |
| 看门狗升到 L3 | **不写盘**，直接释放内存；已写好的部分以后可以读回 |
| 新请求到来，内存里没有可用前缀 | 查盘上有没有更长的公共前缀，有就读回，再 prefill 剩下的 |

- L3 时才写来不及：1–2 GB 要写约 1 s，而且此时系统正缺内存。所以是「早写、晚丢」。
- 新请求到来时如果正在写盘，写线程在当前段（4B 为 4.7 MB，约 3 ms，估算）写完后停下，请求随即开始。写了一半的内容按 ④ 的规则仍然有效。

### ③ 分层：引擎给原语，策略在外面

```
sydrix-server   工作线程：请求之间发消息，不等结果（恢复除外）
     │
SessionStore    新 Rust crate：何时写、写多少、淘汰、文件格式、配额、清除
     │          自己的 I/O 线程；读写时不占 GPU
     │ C ABI
libsydrix       两个无策略原语：导出 / 导入 [first, first + n) 的 KV
```

- 引擎不知道文件、配额、闲置这些概念，也不知道有 SSD。
- 不启用时不创建 I/O 线程，也不打开任何文件。
- 换策略、换存储位置（如外接盘），或整个去掉，都不改引擎。

C ABI（以 [`c-abi.md`](../../specs/c-abi.md) §4.3.0 为准；v4 起每段还带「完整」标记，见 [ADR-016](adr-016-memory-for-both-units.md) ⑤）：

```c
/* Bytes of one token's state; layout_id changes whenever dtype or layout does. */
sdx_status sdx_session_state_info(const sdx_session*, uint64_t* bytes_per_token,
                                  uint64_t* layout_id);
/* Copies the state of tokens [first, first + n). The session must be idle. */
sdx_status sdx_session_state_export(const sdx_session*, size_t first, size_t n,
                                    void* dst, size_t dst_bytes);
/* Appends n tokens whose state was exported; no forward pass runs. */
sdx_status sdx_session_state_import(sdx_session*, const int32_t* tokens, size_t n,
                                    const void* src, size_t src_bytes);
```

- **用复制，不暴露内部指针。** KV 按「层 × 头」交错存放，新增 token 的数据分散在各处，本来就要重排成连续块。每次一段（32 个 token），额外内存固定，计入 `MemoryLedger`。
- 导出要求会话空闲，由工作线程保证：它是会话唯一的使用者，写盘期间把会话借给 I/O 线程，收到新请求再要回来。Rust 的所有权规则能在编译期防止同时使用。
- 导入后没有待用的 logits，下一步重算最后一个 token。这与现有的 `truncate` 语义相同，不需要新逻辑。

### ④ 文件：只追加，坏了就重算

位置 `$SYDRIX_HOME/cache/sessions/<id>/`，每个会话两个文件：

- `state.bin`：每 32 个 token 一段（4B 为 4.7 MB），每段内按层连续。只追加。
- `index.json`：格式版本、模型文件标识（`.sdx` 头部哈希 + 大小）、`layout_id`、token 序列、每段的 xxh64。每写完一批段后，先写临时文件再改名替换。

规则：

- **`index.json` 里登记过的段才算有效。** 写到一半被打断，多余的字节会被下一次写入覆盖。
- 模型、格式版本或 `layout_id` 有一项不符，就删除重算；某一段校验失败，只用它之前的段。
- 会话被截断后继续（用户改了上文）：只保留公共前缀覆盖的完整段，从那里重新追加。
- 读写用 `pread` / `pwrite` + `F_NOCACHE`，不占用系统的文件缓存。不用 `mmap`：缺页时机不可控，会和「省内存」的目的冲突。
- 不调用 `F_FULLFSYNC`。断电丢失的只是缓存，校验能发现。

### ⑤ 省写入

- 预计重算不到 1 s 的会话不写（4B 约 460 token）。判断依据是本机最近测得的 prefill 速度，不写死 token 数，换机器自动适应。
- 只写整段（32 token），尾巴留给重算。
- 配额默认 8 GB，超过后按最近使用淘汰。磁盘剩余不足 20 GB 时不写，并在日志里提示一次。
- 估算写入量：每天新增 20 万 token ≈ 29 GB，一年约 11 TB。上线后在 `stats` 里给出累计写入量，由实测决定要不要再收紧。

### ⑥ 隐私

KV 能近似还原对话内容，**落盘等同于保存聊天记录**：

- **默认关闭**，由用户在启动参数里打开。
- 目录 0700，文件 0600；加入 Time Machine 排除。
- `sydrix cache clear` 一键清除，`sydrix cache list` 查看占用。
- 不做加密：文件与聊天记录同等敏感，依赖 FileVault。文档里写明。

## 不做的事

- **解码中换出（KVSwap 式）**：每个 token 都要读全部历史，4K 上下文上限约 5 tok/s（现在 58）；选择性读取有精度损失，与「和 HF 逐 token 一致」冲突。
- **按层边读边算**：能再省一部分恢复时间，但要让 I/O 插进前向过程，违反 ②。0.19 s 已经够短。
- **KV 量化后再存**：有损。等 P4 的 KV 精度分档完成后再评估。
- **MoE / SSM 的特殊状态**：P5、P6 引入时再决定是否存；`layout_id` 已为它们留了位置。

## 分步（P4 内）

1. 引擎：三个 ABI 函数 + 合成模型测试（导出再导入，后续 token 与不中断时完全一致）。
2. `crates/sydrix-session-store`：文件格式、校验、配额与淘汰。用假的导出 / 导入实现测试，不需要 GPU。
3. 接入工作线程：闲置写、L1 提前写、请求到来时恢复。
4. CLI：开关、`cache list`、`cache clear`；`stats` 增加写入量和命中次数。

## 验收

| 项 | 标准 |
| :--- | :--- |
| 正确性 | 恢复后的续写与未换出时逐 token 一致（0.6B golden，q8_0 与 q4_k_m） |
| **生成零开销** | 开启与关闭时 tg128@d0 相差在测量误差内（< 1%）；生成循环的源码无改动 |
| 恢复 | 4B、4K 会话 < 0.5 s |
| 新请求被写盘拖延 | < 20 ms |
| 内存 | 存取期间额外占用 ≤ 16 MB，swap 不增长 |
| L3 释放 | 仍在 1 s 内 |
| 健壮性 | 任意位置截断或损坏文件：不崩溃、不输出错误结果，退回重算 |
| 关闭时 | 不产生文件，不创建线程 |

## 何时重新考虑

- 实测恢复时间 > 0.5 s，或开启后解码变慢超过 1%。
- 单个会话的 KV 就放不进内存（比如长上下文 + 12B MoE），此时再评估解码中换出。

## 实现记录（2026-12-23）

代码：引擎 `engine/src/runtime/session_state.cpp`；存储 `crates/sydrix-session-store`；时机与恢复 `crates/sydrix-server/src/cache.rs` 和 `worker.rs`；命令行 `--session-cache`、`--session-cache-size`、`sydrix cache list|clear`。

与上文设计不同的地方：

| 设计 | 实现 | 原因 |
| :--- | :--- | :--- |
| 写盘期间把会话借给 I/O 线程 | 引擎线程自己导出一段到缓冲，I/O 线程只写盘 | 新请求不用等会话还回来，最多等一次内存复制 |
| （未提到）看门狗升级时引擎线程可能正在空等 | 等级变化时唤醒引擎线程（`Job::Watchdog`） | 否则闲置时的 L1 不会提前写，L3 要等下一个请求才释放 |
| （未提到）何时续写旧条目 | 公共前缀 ≥ 该条目的一半就续写，否则新建 | 避免一个很短的共同开头（系统提示）毁掉另一段长对话 |
| `stats` 里给出累计写入量 | 记在存储目录里，由 `sydrix cache list` 显示 | 引擎不知道有 SSD，`sdx_stats` 不该出现它 |
| 额外内存计入 `MemoryLedger` | 不计入：最多两段缓冲（4B 约 9.4 MB），写完即释放 | 缓冲在 Rust 侧，低于 16 MB 的验收线 |
| 每段的 xxh64 只算状态 | 链式：每段的哈希还包含本段 token 和前一段的哈希 | 索引里的 token 坏了一位仍是合法 JSON，会把别的 token 的状态当成自己的（随机损坏测试发现） |
| Time Machine 排除 | 直接设置扩展属性，不调用 `tmutil` | `tmutil` 在繁忙时一次要 11 s |

实测（M2 Pro 16 GB，macOS 27.3.1，机器上有系统后台任务，时间偏保守）：

| 项 | 标准 | 结果 |
| :--- | :--- | :--- |
| 正确性 | 0.6B 两种量化逐 token 一致 | 通过（`crates/sydrix-server/tests/session_cache.rs`，新进程从盘上恢复） |
| 恢复 | 4B、4K < 0.5 s | 4192 token 用 266 ms（同一段首次 prefill 约 10.5 s） |
| 新请求被写盘拖延 | < 20 ms | 写盘中 180 ms，闲置后同一请求 199 ms，单次对比看不出拖延 |
| 健壮性 | 截断或损坏时退回重算 | 通过：10 类随机损坏共 1000 例，0 次错误状态、0 次崩溃（`crates/sydrix-session-store/src/tests.rs`，约 2 s）；真实模型中段翻转一位，答案不变 |
| 写入量 | — | 4224 token 写 0.58 GiB |
| 生成零开销 | tg128 变化 < 1% | 0.6B +0.14% ± 0.18%，4B +0.26% ± 0.55%（±为标准误） |
| 内存 | 额外 ≤ 16 MB | 写盘期间的占用没有高于写盘前（4B） |
| L3 释放 | 1 s（系统收回 1.5 s） | 生成途中触发：0.30 s / 1.08 s |
| 关闭时 | 不产生文件和线程 | `cache: None` 时不创建存储对象；代码检查，没有单独测 |

已知限制，出现前不加机制：磁盘读取挂死（如拔掉外置盘）时恢复会一直等；一次写失败后，本进程不再写盘，重启后恢复。

