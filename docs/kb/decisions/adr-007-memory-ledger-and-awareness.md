---
title: "ADR-007：不让整机卡死——内存记账、准入、压力看门狗与 GPU 时间片"
slug: "adr-007-memory-ledger-and-awareness"
source: "local"
status: "accepted"
updated: "2026-12-24"
tags: [adr, memory, gpu, resource-governor, companion, c-abi, p2]
summary: "硬目标：引擎在任何档位下都不能把整机拖到卡死。两条卡死机制都要管住：内存超量（GPU 用到的权重和 KV 是 wired、换不出去，压力全落到前台应用和 WindowServer 上）和 GPU 被长命令缓冲独占（P1 的 prefill 一个命令缓冲跑数秒）。手段：统一记账 + 按系统实际余量和保底线准入 + 每 250 ms 采样的压力 / 换页看门狗、分级降级到释放内存 + 命令缓冲时长上限 + 全机 GPU 重任务排队。附带修复 companion 预算从未生效的缺陷。"
---

# ADR-007：不让整机卡死——内存记账、准入、压力看门狗与 GPU 时间片

## 背景

开发机是 16 GB 的 M2 Pro 笔记本。2026-12-10 做 P2 实验时整机卡死过一次。事后查到的情况如下。

**现场证据**
- 系统日志：16:50 前后，内核报告的可用内存降到 1431 页 × 16 KB ≈ 22 MB，基本为零。16:40–16:52 之间，内核为了腾内存杀掉近千个空闲进程（`memorystatus: killing_idle_process`）。全天共 1163 次，14:50 前后另有一次较小的高峰。没有发现 GPU 层面的「Impacting Interactivity」事件。
- swap 已用 9.1 GB，总共 10 GB。机器刚经历过严重换页。
- 平时开着的应用本来就占约 7 GB：VS Code 插件进程 2.9 GB、WindowServer 0.9 GB、飞书、Chrome、微信、Claude 等。
- 当时同时在跑：一个 agent 的 8B 冒烟（权重 5 GB）、另一个 agent 的 llama-bench、我的引擎测试和两轮逐位对拍。

**两条卡死机制**

1. **内存超量，而且超出的部分换不出去。** 实验（单进程，mmap 进来的 2.4 GB 权重包成 no-copy buffer）显示：GPU 读过的 buffer 会被成块 wire，持续使用期间一直保持 wired，空闲约 10 秒后才被系统回收；只包装不读则不会 wire。所以推理时权重和 KV 实际上是钉在内存里的。总量超过 RAM 时，换页压力全部落到前台应用和 WindowServer 上，界面就卡住了。wire 的粒度是整个 buffer 还是只有碰到的页，全系统计数噪声太大，这次没测出来。
2. **GPU 被长命令缓冲独占。** P1 的 prefill 一次前向处理 512 个 token，全部放在一个命令缓冲里。4B 的 prefill 约 65 tok/s，一个块就要约 7.9 秒。这期间 WindowServer 很难拿到 GPU，即使内存充足，屏幕也像死了一样。几个进程同时提交长命令缓冲，情况更糟。

**现有代码的三个缺口**
- **companion 预算从未生效。** `crates/sydrix-server/src/worker.rs` 一律用 `RuntimeOptions::default()`（dedicated）创建 Runtime。实测在 companion 下，4B q8_0 开 30000 上下文能加载成功；按 7 GiB 预算算，最多只能开约 21.9K。
- **预算是静态的。** dedicated 取 `recommendedMaxWorkingSetSize` 的 90%，本机约 10.6 GiB，不看机器上别的进程占了多少。加上已经开着的约 7 GB 应用，必然超出 16 GB。
- **记账靠手写加减，也没有任何运行时反馈。** `add_resident` / `sub_resident` 只有两处调用，引擎不知道系统处于什么状态。

## 目标（按优先级）

1. **硬目标：不卡死。** 只要引擎在跑，前台应用的交互就不能出现秒级停顿。这条在测试里用指标检验（见「验收」）。
2. **装不下就不开始。** 错误信息写清楚分项占用，以及怎样才能装下。
3. **时刻知道两件事：** 自己占了多少；系统在不换页的前提下还剩多少。
4. **多个 Sydrix 进程排队**，不一起把机器拖进换页。

## 决策

### ① 统一记账：MemoryLedger + Reservation

账本放在 `engine/src/resource/memory.hpp`，由 Runtime 持有。分 4 个类别：weights、state（KV 等）、activations、neural engine（ANE 的图和缓冲）。原来的 staging 从来没有用过，2026-12-24 去掉。

- **先预留、后分配。** 任何 Metal buffer 分配前，先 `reserve(类别, 字节, 用途)` 拿到 Reservation。Reservation 只能移动，析构时把字节还给账本。Model 持有权重的 Reservation，StatePool 持有 state 和 activations 的。
- **删除手写加减。** `add_resident` / `sub_resident` 去掉。
- **自检对账。** debug 构建与测试里，把账本总额和实际分配对账：`MTLDevice.currentAllocatedSize` 加上映射的权重字节。

### ② 准入：保住系统的底线

（后来的做法见 [ADR-020](adr-020-memory-structure.md) ③：准入由 `MemoryLedger::grant()` 一次完成。）

能不能分配，看两个上限中较小的那个：

```
可用 = min( 档位上限 − 本进程已记账,
            系统可回收余量 − 其他 Sydrix 进程未兑现的预留 − 保底线 )
```

- **系统可回收余量（2026-12-22 修订）：** `host_statistics64(HOST_VM_INFO64)` 里的空闲 + 文件缓存（不论是否活跃）+ purgeable，也就是不压缩、不换页就能拿到的内存。只在 `resource::reclaimable_pages()` 定义一次，压测探针也用它。`os_proc_available_memory` 在 macOS 上不可用，所以不用它。
- **未兑现的预留：** 已记账但系统还没交出的部分，准入时要再扣掉，防止同一块内存发两次。系统已交出的，要么出现在进程占用里，要么由持有者用 `Reservation::mark_taken()` 标记。后者用于 GPU 用过的权重和 ANE 的副本，它们从不出现在进程占用里。权重的标记有期限：系统解除锁定后，它们回到文件缓存，重新算进可回收余量（[ADR-020](adr-020-memory-structure.md)）。
- **保底线：** 留给系统和前台应用的余量。dedicated 默认 max(2 GiB, 12% RAM)，companion 默认 max(4 GiB, 25% RAM)。以后从 ChipProfile 读，可以覆盖。保底线是「不卡死」的第一道闸：只要准入守住它，前台应用增长时，先被挤压的是系统的页缓存，不是 swap。
- **保底线随模型缩小（2026-12-23 修订）：** 固定的 2 GiB 会拒绝机器其实跑得动的大模型。Mellum 12B q4_k_m 的权重是 7.8 GiB，系统可回收 9.2 GiB，只差 0.6 GiB 就被拒。现在分两类：
  - **必需的**（权重、临时缓冲、最短 4096 token 的上下文；或者调用方明确要求且不许截短的上下文）可以动用保底线。`MemoryLedger::make_room()` 按这些字节数和当时的可回收内存算出能留多少，介于最低线和完整保底线之间。
  - **可选的**（更长的上下文、ANE 的权重副本）只能用保底线之外的部分。内存紧时，上下文变短、ANE 副本不加载，模型照常运行。
  - **例外（2026-12-23）：** 不含权重的 ANE 图（[ADR-015](adr-015-run-time-weights.md)）也可以动用保底线，同样不低于最低线。它只有几百 MiB，不随模型变大；不放开的话，占满机器的模型永远用不上 ANE。理由和代价见 [ADR-016](adr-016-memory-for-both-units.md) ⑥。
  - **最低线**：dedicated 是完整保底线的一半，即看门狗 L2 原来的位置。companion 的最低线等于完整保底线，因为它的用途就是让出内存。
  - 只有连必需部分都放不下，或超出档位上限时才拒绝。算法只看字节数，不看模型名。
  - 看门狗跟着变：保底线缩小后，L1 用最低线、L2 用它的一半。否则大模型一加载完就触发 L1，会话都建不起来。换页速率和系统压力级别的触发条件不变。
  - **实测：最低线 1 GiB 可用，不能再低**（M2 Pro 16 GB，Mellum q4_k_m，2026-12-23）。
    - `stress --scenarios single`，上下文 32000，准入留 1.10 GiB，连续回答 10 类问题（共 3000 token）：swap 增长 0，压力 normal，探针 p99 0.70 ms，最大 40.6 ms。系统可回收内存从 11.0 GB 降到约 1.3 GB 后稳定，减少的量与估算的 9.65 GiB 一致。
    - `stress --scenarios floor`，上下文 1024，加载后剩 2.4 GB，气球继续占内存：剩余约 1.3 GB 时压力到 warn，swap 已涨 534 MB，气球按安全上限放手，看门狗到 L2。0.9 GB 及以下的档位没有走到。气球每秒约占 640 MB，比前台应用平时增长快，所以这是偏严的结果。
    - 因此最紧的加载正好停在换页的边缘，前台应用再增长就靠看门狗。上下文不需要很长时，不要把它设满。
  - **单个模型可以调低最低线（用户 2026-12-24 决定）。** 模型卡片的 `[profiles.dedicated] min_headroom_mib` 经 `sdx_runtime_config.min_headroom_mib` 传给引擎，只能调低，不能调高；引擎不知道是哪个模型。目前用它的有 Mellum 和 Ling（用户 2026-12-24 决定，其他模型不可以），都是 256 MiB。Mellum 几乎占满 16 GB，用户运行它时不会同时跑别的模型；Ling 总共约 4.9 GiB，调低是为了开着浏览器等应用时也能启动。Ling 的 256 MiB 沿用 Mellum 的数值，日常状态下的实测见下一条。
    - 代价：准入不再保证停在换页边缘之内。上一条的实测仍然成立，别的程序此时再要内存，系统就可能换页、界面变卡。
    - 调到 256 MiB 也不够日常使用：2026-12-24 用户开着浏览器等应用时，系统只能腾出 5.9–6.4 GiB，而 Mellum 连最低线要 8.14 GiB，每次都被拒绝。下一条解决了这个问题。
    - 只有模型离了就跑不了的内存（权重、会话）能用到调低的最低线。只为更快的内存（不含权重的 ANE 图）仍要留下档位原来的 1 GiB，见 [ADR-016](adr-016-memory-for-both-units.md) ⑥。账本用 `resource::Need` 区分两者。
    - 没有放开的：系统压力为 warn 时拒绝增长，持续换页时节流，压力为 critical 或 swap 增长超过 1 GB 时释放；档位上限；companion 档位。
  - **加载前先挤出闲置程序的内存（用户 2026-12-24 决定）。** 模型卡片的 `[profiles.dedicated] squeeze_mib` 经 `sdx_runtime_config.squeeze_mib` 传给引擎，0 表示不挤。两个 Mellum 用 3584 MiB，Ling 用 2048 MiB。实现在 `resource/squeeze.*`。
    - **为什么需要：** 可回收内存不算闲置程序里能压缩的部分，而 macOS 要到内存真的紧张才压缩。`serve` 在占内存之前就拒绝，系统没有机会压缩。同一台机器、同样开着 Chrome 和 Claude，可回收内存 13:46 是 6.06 GiB，别的任务用过大量内存之后，14:13 是 9.28 GiB，其间没有写 swap。
    - **做法：** 逐步占用不可压缩的内存，迫使系统压缩最久没用的页，够了就全部放掉，再照常准入。不结束任何程序，不降低最低线，不跳过检查。
    - **目标：** 必需的字节数 + ANE 图 + 档位的最低线（1 GiB，不用模型调低后的值）。挤满上限也放不下时，一点都不挤。只在本进程还没有持有内存时做；`bench` 和评测不做。
    - **停止条件：** 压力为 critical；swap 写入超过 512 MiB（与气球相同）；挤不出更多；30 s。期间始终留 1.5 GiB 可回收。
    - **为什么 warn 不是停止条件：** 系统只在继续要内存时才压缩，停住不动等 14 s 一点也没多。warn 在挤出约 0.8 GiB 时就出现，占着期间不消退；遇到它就停，Mellum 仍然放不下。
    - **实测**（M2 Pro 16 GB，用一个闲置进程占 3.5 / 5.4 GiB 可压缩的数据来重现内存紧张，它比真实应用更容易压缩）：

      | 起点 | 挤完 | 到服务就绪 | 单元 | 加载与回答期间最低 | swap 写入 | 5 ms 定时器延迟 p99 / 最大 |
      | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
      | 6.59 GiB | 9.41 GiB | 8.6 s | gpu+ane | 1.75 GiB | 652 MiB | 2.9 / 177 ms |
      | 5.77 GiB | 9.25 GiB | 8.0 s | gpu+ane | 1.37 GiB | 532 MiB | 3.5 / 111 ms |

    - **查询不能太勤（2026-12-24 修正）。** `host_statistics64` 一秒内问得太多，就重复旧答案，实测最多滞后约 0.7 s。原来每 20 ms 问一次，刚占用的内存看起来像是挤出来的：Ling 只差 0.7 GiB 时，报告「已达到」，实际是 5.69 → 5.68 GiB；「留 1.5 GiB」和「换出就停」看的也是旧数字。现在每 250 ms 问一次、每次占 256 MiB，达到目标后停 1 s 再核对。上表是修正前测的，Mellum 没有重测。
    - **Ling 的实测**（同一台机器，另一个进程占到系统只剩约 6 GiB；每 2 s 发一个 462 token 的请求，共约 22 s，各一次）：

      | 那个进程的数据 | | 到服务就绪 | 加载后留给系统 | 请求 |
      | :--- | :--- | ---: | ---: | :--- |
      | 可压缩 | 不挤 | 1.9 s | 0.95 GiB | 全部成功 |
      | 可压缩 | 先挤 | 9.1 s | 1.90 GiB | 全部成功 |
      | 不可压缩 | 不挤 | 0.8 s | 0.99 GiB | 第一个中断，之后全部 503，看门狗到 L3 |
      | 不可压缩 | 先挤 | 8.8 s | 1.87 GiB | 503 两次，10 s 起正常 |

      不可压缩时，挤的过程写了约 0.95 GB swap，超过 512 MiB 的停止线，因为两次查询之间还在写。
    - **代价：** 内存紧张时启动多等约 7–8 s。切回被压缩的程序时要先解压，可能顿一下。运行 Mellum 时系统只剩 1.4–1.9 GiB，再开大程序会触发看门狗。长对话和边用浏览器边跑没有测。
- **档位上限：** dedicated 取 `recommendedMaxWorkingSetSize` 的 90%；companion 取 7 GiB；`sdx_pacing.memory_budget_bytes` 可以覆盖。
- **压力级别否决增长：** 级别为 warn 或 critical 时，一切会让占用增长的请求直接拒绝。
- **权重保守地按全量计。** 因为它会被 wire（见背景），页缓存里已有的部分也不扣除。

**为什么改余量的口径（2026-12-22，M2 Pro 16 GB）：** 原来算的是空闲 + inactive + purgeable。

- **读数不稳。** 它漏掉活跃的文件缓存，又把别的程序的非活跃数据算进来。同一台空闲机器读出约 7.3 到 11.7 GiB，4B q4_k_m 用同一条命令，一次只用 GPU，一次用上 GPU + ANE。
- **释放后看不到。** ANE 副本释放后，它的页回到活跃的文件缓存，旧读数等 2 s 也不涨；新读数立刻涨 1.8 GB，会话创建因此不再需要轮询。
- **权重被扣两次。** GPU 用过的权重不出现在进程占用里，旧账本在模型卸载前一直把它当作未兑现，4B q4_k_m 因此少报 2.3 GB。

保底线不变，因为它高于开始换出的点。气球加压时逐项采样（3 次）：

| 系统行为 | 此时的新读数 |
| :--- | :--- |
| 开始压缩匿名页 | 3.1–3.8 GB |
| 压力变为 warn | 1.3–2.2 GB |
| 开始写 swap | 1.1–1.6 GB |

极限验证：4B 的上下文开到准入允许的最大值（q4_k_m 40960，q8_0 38778），生成 700 个 token，swap 写入为 0，压力一直是 normal，GPU 探针最大 1.5 ms。

### ③ 上下文长度由唯一函数求出

`StatePool::fit_context(plan, shape, 可用)` 放在 runtime 里（`runtime/state_pool.hpp`），Session::create 和估算接口都调用它，按 ExecutionPlan 的 footprint 计算。

- **没给上下文（卡片默认值）：** 取 min(卡片值, 能放下的值)，被截短时记 warning。
- **显式给了但放不下：** 返回 `OUT_OF_MEMORY`，并给出分项明细和最多能开多长。
- **默认上下文改小。** 所有卡片统一为 dedicated 16K、companion 8K（0.6B / 1.7B 原来是 32K / 16K）；更长的上下文用 `--ctx` 显式要。KV 是按 max_ctx 一次性分配的，1.7B 开 32K 时 KV 就有 3.5 GiB，默认值是最大的内存杠杆。
- **加载前预估：** 新增 C ABI `sdx_memory_estimate`（只读文件头，不分配），以及 `sydrix mem <model> [--ctx N]`。

### ④ 压力看门狗：1 秒内响应，降级直到释放内存

Runtime 里有一个 `MemoryWatchdog` 线程，每 250 ms 采样一次，同时监听 `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`，事件来了立即采样。采样内容：

- sysctl `kern.memorystatus_vm_pressure_level`；
- swap 已用量和 pageout 速率（`vm.swapusage`、`host_statistics64` 的 swapouts / pageouts 差分）；
- 系统可回收余量。

**分级与动作**（每一级都包含上一级的动作）：

| 级别 | 触发（任一满足） | 动作 |
| :--- | :--- | :--- |
| L1 收紧 | 余量低于保底线；或压力为 warn | 拒绝一切增长；companion 每个 token 之间插入让步 |
| L2 节流 | 余量低于保底线的一半；或 swapout 在增长（> 64 MB/s，持续 1 s） | 暂停新的 prefill 块，压力持续 2 s 才报错；decode 降速；server 对新请求返回 503，并带 `Retry-After` |
| L3 释放 | 压力为 critical；或 swap 自本进程启动以来增长超过 1 GB | 停止当前生成（`finish_reason = "memory_pressure"`）；释放所有会话的 StatePool（KV）；companion 卸载权重。之后由前端决定是否重新加载 |

（后来的做法见 [ADR-020](adr-020-memory-structure.md) ⑦：释放只有 `Session::release_state()` 一个入口。）

- **换页速率按最近 1 秒平均（2026-12-22 修正）。** 原实现用相邻两次采样（约 250 ms）算速率，要求 1 秒内每次都超过 64 MB/s。macOS 是成批换出的，中间常有某个 250 ms 为 0，计时总被打断：气球压测实录的计数器回放，swap 4 秒涨 520 MB，旧规则一次都没触发，新规则约 1 秒后触发。
- **余量低于保底线一半，实际上很难先到。** 同一次压测里，系统在余量还有约 1.4 GB 时就开始压缩和换出（余量里的 inactive 页有一部分是匿名页，要压缩或写盘才能腾出来）。L2 主要靠换页速率触发。
- **主动释放是兜底。** 前两级只能阻止情况变坏，只有 L3 真正把内存还给系统。L3 不等 P4：P4 的 ResourceGovernor 要做的是更细的缩 KV、空闲释放和恢复。
- **退出降级要有滞回。** 条件持续解除 5 s 后才降一级，避免来回抖动。prefill 的等待不看级别，看最近一次采样本身要求的级别（`sampled_level()`）：级别至少保持 5 s，而 prefill 最多等 2 s，原来一进 L2 就必然失败（2026-12-22 修正）。
- **看门狗的开销。** 一次采样约 6 µs，每 250 ms 一次。dedicated 下 4B decode 在 L0 / L1 / L2 为 56.5 / 56.5 / 56.0 tok/s：L2 的 10 ms 停顿被流水线盖住，几乎没有降速。
- **可观测。** 级别和原因写进 `sdx_runtime_stats`，`sdx_set_memory_callback` 把变化回调给前端；CLI 打印提示，server 写日志。
- **可测试。** 采样源可以注入，单元测试用假数据走遍各级动作，不必制造真实的内存压力。

### ⑤ GPU 时间片：命令缓冲时长有上限

- **所有档位都限时长。** 每个命令缓冲的预计时长不超过上限：dedicated 默认 50 ms，companion 4 ms（`sdx_pacing.max_command_buffer_us` 原本「P4 起生效」，提前到现在）。
- **按层切分前向。** 一次前向在层边界切成多个命令缓冲，前一个 commit 后不等待，立刻编码下一个。GPU 在命令缓冲之间可以插入 WindowServer 的工作，而本进程只在需要读回结果时同步一次，所以吞吐损失很小。
- **prefill 块大小自适应。** 根据每层实测耗时，让单个命令缓冲不超过上限；第一块保守取 64 个 token。之后按实测耗时直接放大到合适的大小；只有某个命令缓冲超时过，才改为每次最多翻倍（2026-12-24 修订）。块的上限由模型决定，见 [ADR-008](adr-008-p2-gpu-kernels.md)。
- **和 P2.4 的关系。** P2.4 原计划「一次前向一个命令缓冲」，现在改为「一次前向一次同步、多个命令缓冲」。切分点由 `CommandStream` 统一管理（`CommandStream::split_point()`，`backends/metal/command_stream.hpp`），Block 不需要知道。命令缓冲之间的间隙在 bench 里单独报告。
- **GPU 也需要看门狗。** 如果某个命令缓冲超过上限的 10 倍，或者系统报出 `kIOGPUCommandBufferCallbackErrorImpactingInteractivity`，下一个块的大小减半，并记录告警。

### ⑥ 全机协调：一个 GPU 重任务，大家排队

- **登记文件：** `$SYDRIX_HOME/run/memory.json`，读写时用 `flock` 加锁。每个持有 Runtime 的进程在其中登记一行 `{pid, 命令, 预留字节, 是否持有 GPU 重任务槽, 时间}`。读取时用 `kill(pid, 0)` 剔除已死进程的行；已退出但父进程还没回收的僵尸进程也算已死（`kill` 对它仍返回成功，2026-12-22 曾因此让排队的进程一直等到超时）。
- **GPU 重任务槽：** 全机同时只发一个。加载模型和 prefill 前先拿槽；拿不到时，按等待策略排队或报错。
- **等待模式：** 由 `SYDRIX_MEMORY_WAIT=<秒>` 或 `RuntimeOptions.memory_wait` 开启。引擎测试、`smoke`、`bench` 默认等待 600 秒；server 和交互式 `run` 默认不等待。
- **拿到槽后等系统回收：** 前一个进程刚退出时，它的 wired 内存还没还给系统，紧接着的准入会误拒。等待模式下，如果只差系统余量（没有超出档位预算），最多重试 5 秒（当时的函数是 `MemoryLedger::reserve_within`，2026-12-22 由 two-procs 场景发现；现在是 `MemoryLedger::wait_available`，加载权重时的等待上限是 `runtime/model.cpp` 里的 `kReclaimSettleSeconds`，即 8 秒）。ANE 图等到同一时刻为止（2026-12-23）：权重一等到够用就开始加载，图若不等，就只装得下几层，而且要到下一个会话才会重试。
- **一键停止：** `scripts/dev gpu-stop` 读取登记文件，给登记的 Sydrix 进程发 SIGTERM。卡顿时，开发者和 agent 都用这一条命令止损。
- **只是建议性的。** 非 Sydrix 进程（llama-bench、mlx）不登记，由 ② 的系统余量兜住。用它们做对照时，由 bench 脚本先拿槽，再启动它们。

### ⑦ 以后：按「常驻单元」切分权重和 KV（P4 / P5）

wire 是按 buffer 发生的，所以 buffer 的切法决定了哪些内存会被钉住。

- **MoE：** 专家各自是一个 buffer（mmap 子区间的 no-copy 包装，通过 `gpuAddress` 表寻址），一个命令缓冲只让当次用到的专家常驻，冷专家可以被换出。
- **KV：** 分段分配，同样经 `gpuAddress` 块表寻址，于是 KV 随实际上下文增长，不必一开始就按 max_ctx 全部分配。

两者都要先测：持续 decode 时，大部分专家是否几秒内就都被碰到一遍（如果是，切分收益有限）；buffer 级 wire 粒度如何（④ 的实验没测出来）。本 ADR 只把接口留好：记账按 Reservation 单元，`Block::bind()` 绑定权重时经 `WeightRef`，不假设整份权重是一个 buffer。

**实测（2026-12-24）：冷专家不放 SSD。** 用 `sydrix_eval_probe --routes` 统计 Mellum 的 1792 个专家（28 层 × 64），文本是真实的 pi 对话、C++ 代码、中文和英文文档，各 7K–8K token：

| | pi | 代码 | 中文 | 英文 |
| :--- | ---: | ---: | ---: | ---: |
| 64 个 token 内会碰到的专家（按使用频率估算） | 81% | 70% | 73% | 85% |
| 用到它的 token 不足 0.1% 的专家 | 56 | 124 | 94 | 25 |
| 把另外三类文本里最冷的 1/4 放 SSD，每个 token 要读几次 | 11.6 | 6.3 | 8.1 | 12.1 |

- 在四类文本里都冷的只有 5 个：哪些专家冷，取决于在读什么，没有固定的一批可以搬走。
- 最冷的 1/4 约 1.7 GiB。每个专家平均约 4.0 MiB，按 SSD 5 GB/s 估算（没有实测），每次约 0.8 ms，每个 token 就要多 5–10 ms，而现在一共约 10.5 ms。
- 以上按固定的放置算。按最近使用来换也帮不上多少：几十个 token 就会碰到大部分专家。
- Mellum 2.1 Thinking 的结果相同（分别为 11.4 / 6.5 / 7.6 / 11.7 次）。

## 验收：怎样证明「不卡死」

新增 `tools/bench/stress/`，由一个 runner 在采集指标的同时制造负载。指标：

- 运行期间 swap 增量；
- 压力级别的时间线；
- 交互延迟探针：另起一个进程，每 16 ms 提交一个极小的 GPU 命令，同时记录一个 1 ms 定时器的调度延迟，统计 p99 和最大值。

| 场景 | 通过条件 |
| :--- | :--- |
| 单个 4B q8_0，dedicated，默认上下文，前台应用照常开着 | swap 增量 < 100 MB；压力保持 normal；探针 p99 < 50 ms，最大值 < 200 ms |
| 同上，再起一个「气球」进程逐步吃内存（它自己在余量低于保底线一半时停止增长） | 看门狗在 1 s 内进入 L2 / L3；swap 增长在 L3 后 2 s 内停止；探针最大值 < 500 ms |
| 4B prefill 2048 token | 每个命令缓冲 < 上限的 2 倍；探针 p99 < 50 ms |
| 两个进程同时启动 4B（各自带等待模式） | 第二个排队；两者从未同时持有超额内存 |
| 约 7 GB 权重规模（模拟总参 12B 的 MoE）：4B q8_0 加 3 GB 的合成预留 | 准入按保底线截短上下文或拒绝，不出现换页 |

**验收结果（2026-12-22，commit `ecd3e7a`，4B q8_0，`scripts/dev stress --scenarios 5,1,4,3,2`）：5/5 通过。**

| 场景 | 结果 |
| :--- | :--- |
| 单个 4B | swap +0；探针 p99 0.76 ms，最大 0.80 ms |
| 气球 | swap 涨速超过 64 MB/s 时看门狗同步进入 L2；最高到 L2，没有触发 L3；探针最大 1.8 ms；swap +521 MB（到气球自己的安全上限即停） |
| prefill 2048 | 最长命令缓冲 46.4 ms；探针 p99 11.9 ms，最大 28.3 ms |
| 两个进程 | 都正常完成，同时持槽的进程始终不超过 1 个 |
| 约 7 GB 规模 | 干净拒绝，swap +0 |

气球场景的 L2 条件由压测脚本独立采样判定（余量低于保底线一半，或换页速率超限），不看引擎自己的读数。

stress runner 本身也守纪律：它是全机唯一的 GPU 重任务，开始前检查没有别的模型进程在跑。

## 实施顺序（P2 内，先于 P2.4 的性能工作）

| 步 | 内容 |
| :--- | :--- |
| M0 | 修复 worker 不传档位；默认上下文改小（卡片 dedicated 值） |
| M1 | MemoryLedger + Reservation + `fit_context`；删除 `add/sub_resident`；错误信息带分项明细 |
| M2 | 系统余量探测 + 保底线准入 + `sdx_memory_estimate` + `sydrix mem` + stats 扩展 |
| M3 | MemoryWatchdog（L1–L3、滞回、回调）+ server 503 |
| M4 | 命令缓冲时长上限：按层切分、prefill 块自适应、GPU 看门狗 |
| M5 | 全机登记 + GPU 重任务槽 + 等待模式 + `scripts/dev gpu-stop` |
| M6 | `tools/bench/stress` 与上表验收 |

C ABI 版本号随 M2 / M3 的 stats 与回调变更递增，和 ADR-006 的 `sdx_session_generate` 合并为同一次递增。

## 备选方案

- **只修 M0、保留静态预算：** 修掉了直接原因，但下一次多个进程并行、或前台应用一多，机器照样会卡死。不采用。
- **mlock / wire 住自己的权重：** 会让其他进程更早被挤去换页，与目标相反。不采用。
- **依赖系统 jetsam 杀进程：** macOS 在桌面上触发 jetsam 很晚，往往在界面已经卡顿之后。所以必须自我约束。不采用。
- **调大 `iogpu.wired_limit_mb`：** 需要 sudo，而且只会让 GPU 能钉住更多内存，与目标相反。按 §6.2 只在文档里说明。

## 后果

- 默认上下文变小，被截短时有日志说明；需要长上下文时显式指定，由准入判定能否装下。
- 测试、冒烟、bench 改为串行排队，总耗时变长，但测出来的数据不再受换页和 GPU 争用干扰。基准报告要记录当时的压力级别、系统余量和探针延迟。
- 一次前向切成多个命令缓冲，P2.4 的「每次前向一次同步」不受影响，但每个命令缓冲都有固定开销，这部分开销在 bench 里单独报告。

## 关联

- 计划：[development-plan.md](../../dev/development-plan.md) §6.1–6.2（档位、内存压力响应、命令缓冲时长）、§3（零分配 decode）
- 规范：[c-abi.md](../../specs/c-abi.md) §4.5（stats、pacing）
- ADR：[ADR-006](adr-006-p2-scope-and-decisions.md)（接缝 ①：Block 声明 state / scratch；模型范围：不上 8B dense）
