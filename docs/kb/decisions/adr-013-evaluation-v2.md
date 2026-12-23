---
title: "ADR-013: 评测第二版——硬件计数器、按秒排序的损失、历史与 A/B"
slug: "adr-013-evaluation-v2"
source: "local"
status: "accepted"
updated: "2026-12-23"
tags: [adr, p4, evaluation, hardware-counters, ioreport, ab-test, history]
summary: "ADR-011 说真实的 DRAM 与能耗计数器要 root，这是错的：libIOReport 不需要 root，GPU / ANE / CPU 的 DRAM 读写字节和 GPU 能耗都能读，并用已知负载验证过（误差 ≤ 4%）。评测记录升到 sydrix.eval/2：每段对话给出带宽与算力利用率、两个单元同时忙的比例、读放大、每 token 焦耳，以及一张把整段对话时间拆成「roofline 时间 + 按秒排序的损失 + 未解释部分」的表，加起来等于总时间。--record / --history 保留趋势，--ab 用 ABBA 交替和配对区间判断改动是否真的更快。"
---

# ADR-013：评测第二版

本文取代 [ADR-011](adr-011-evaluation-framework.md) 中关于「公开接口读不到内存控制器流量、能耗需要 root」的判断，以及它的指标清单和记录格式。ADR-011 中的其他决定（对话优先、质量先于速度、只有对话时间决定结论、小型任务集、MoE 的位置）不变。

## 背景

用户的意见是：评测只看总速度和精度，不能支撑持续迭代，也没有充分评估硬件利用率。ADR-011 把「看不到真实流量」当作前提，所以带宽只能算「有效带宽」，能耗完全没有。实测这个前提不成立：`/usr/lib/libIOReport.dylib` 不需要 root 就能采样，其中的 AMC Stats 给出每个访存主体（GPU、ANE、各 CPU 核、其他）向 DRAM 读写的字节数，Energy Model 给出 GPU 能耗，GPU Stats 给出各档频率的驻留时间。

## 决策

### ① 计数器：只用已验证的，缺的明说

`tools/eval/hw_counters.{hpp,cpp}` 是只给工具用的私有库，引擎不依赖它。一切都是可选的：读不到的项在记录里列为缺失并写明原因，评测照常运行。

| 项 | 来源 | 状态 |
| :--- | :--- | :--- |
| DRAM 读写字节（GPU、ANE、CPU、其他、合计） | AMC Stats / Perf Counters | 已验证 |
| GPU 能耗 | Energy Model `GPU Energy` | 只有合理性检查，没有不用 root 的参照 |
| GPU 平均频率与最高档占比 | GPU Stats `GPUPH`，档位表取自 IORegistry | 与 M2 Pro 最高 1398 MHz 一致 |
| ANE 通电时间占比 | SoC Stats / Cluster Power States | 只作参考 |
| CPU、ANE、DRAM 的能耗 | Energy Model 的 mJ 通道 | **不可用**：数值非零但不变（6 个忙线程 12 s、空闲 100 s 都不动），评测报告「没有 root 读不到」 |

计数器是整机范围的：显示和后台进程会给「其他」与 CPU 读加上约 1.6–7 GB/s，所以 CPU 一项只在机器安静时可信，报告里 CPU 与「其他」只列出、不计入利用率。

`scripts/dev hw-check` 运行 `sydrix_hw_check`，用已知负载检查计数器：GPU 读、GPU 写、blit 拷贝、4 线程 CPU 读，以及空闲窗口。**与已知字节数相差超过 10% 的计数器不当作绝对值使用。** 在 M2 Pro、macOS 27.3 上的结果：

| 负载 | 计数器 | 期望 | 实测 | 误差 |
| :--- | :--- | ---: | ---: | ---: |
| GPU 读 1 / 4 / 16 GiB | GPU 读 | 1 / 4 / 16 GiB | 1.0004 / 4.0005 / 16.0005 | +0.0% |
| GPU 写 1 / 8 GiB | GPU 写 | 1 / 8 GiB | 0.9889 / 7.9928 | −1.1% / −0.1% |
| blit 拷贝 4 GiB | GPU 读 / 写 | 4 GiB | 4.0284 / 3.9336 | +0.7% / −1.7% |
| 4 线程 CPU 读 1 GiB（预热后三次） | CPU 读 | 1 GiB | 1.0402 / 1.0166 / 1.0072 | +4.0% / +1.7% / +0.7% |
| 4 线程 CPU 读 4 GiB | CPU 读 | 4 GiB | 4.0587 | +1.5% |
| ANE 的 prefill 切分（推算） | ANE 读 | 权重字节（int8，每参数 1 字节） | 为推算值的 1.05–1.07 倍 | +5%–7% |

ANE 一行不是已知负载：期望值由 trace 里每次调用的 flops 反推权重字节，所以只能说两者吻合到 7%，不能算独立验证。CPU 读第一次不预热会高出 88%（页面尚未常驻），所以校验先预热一遍。

采样一次约 1.1 ms，最坏 1.9 ms。计数器只在计时区间之外取样（每轮前后各一次），不会影响计时。

### ② 每段对话的硬件使用

`eval_probe` 对每段对话多放三遍，计时轮的数据不被打扰：

1. **计时轮**（至少两轮，取中位数）：和 ADR-011 相同，只在轮的前后取计数器。
2. **计数器轮**：每个回合、每个阶段（prefill、decode）前后取计数器，decode 同时记录命令缓冲的流水线 trace。
3. **逐核轮**：打开 `OpProfiler`，得到每个核在真实深度下的耗时、字节、flops 和次数。profiler 让每个算子独占一个 encoder，所以只用它拆分 GPU 忙碌时间，不用它的总时间。

### ③ 利用率的定义

定义写在 `analyze.utilisation` 的文档字符串里，要点如下。

- 带宽利用率 = (GPU + ANE 的 DRAM 读写字节) ÷ 对话时间 ÷ 实测 GPU 读带宽（192.9 GB/s）。
- 算力利用率 = (GPU 核 flops + ANE 图 flops) ÷ 对话时间 ÷ (GPU 矩阵峰值 + ANE f16 峰值)。
- 两个单元同时忙 = max(0, ANE 时间 − GPU 等 ANE 的时间) ÷ 对话时间。
- GPU 空闲 = (对话时间 − GPU prefill − GPU decode 忙碌时间) ÷ 对话时间。
- 读放大 = GPU 的 DRAM 读字节 ÷ 逐核记录里各核自己声称的字节，分 prefill 与 decode。大于 1 说明有重复读取或未计入的流量。
- 每 token 焦耳 = GPU 能耗 ÷ token 数，prompt 与生成分开；平均功率与平均频率一起给出。

### ④ 损失排序：对话时间 = roofline 时间 + 各项损失 + 未解释部分

排序把整段对话的时间拆成以秒计的几项，**加起来恰好等于对话时间**：

- **roofline 时间**：每个核按自己的字节和 flops，在 GPU 实测上限（读 192.9 GB/s，矩阵 5.56 TFLOPS）下最少需要多久，求和。
- **核的损失** = 该核在真实 GPU 忙碌时间中的份额 − 它的 roofline 时间。份额由逐核轮的比例换算到计时轮的真实忙碌时间；profiler 为每个算子多出来的几微秒先扣掉。如果核自己声称的字节或 flops 比实际宽松，超过 roofline 的部分记 0 并标注。没有登记字节和 flops 的核（如 `qk_prep`、`add_rmsnorm`）整段记为损失，并标注「no bytes or flops accounted」，这是在催人补登记，不是说它们真的没有读写。
- **GPU 等 ANE**：引擎的 `gpu_wait_seconds`。
- **GPU 空闲的原因**：命令缓冲之间的间隙；一个 prompt 开头 CPU 的准备；GPU 与 ANE 之间的交接；一个 prompt 结尾的 logits 与采样；decode 里等编码、步与步之间的 CPU 时间。
- **未解释部分** = 对话时间 − 以上各项之和，单独列出。超过 5% 时摘要会提醒这张表不可信。
- 「ANE 在 GPU 工作时空着」是容量而不是损失，不加进总和，只作为一行说明。

每项写成「如果它消失，这段对话用 X 秒，−Y%」。这是上界：消除一项损失通常会带出别的瓶颈。

ADR-011 里的 `attribute_prefill`、`attribute_decode`、逐核分表和按状态的闲置百分比被这张表取代，已删除。

### ⑤ 历史

`scripts/dev eval --record` 把每个模型一条紧凑的 JSON 行（`sydrix.eval.row/1`）追加到 `tools/bench/baselines/eval-history.jsonl`，跟随 git 保存。每行有日期、commit、环境、两段对话的时间与前几项损失、带宽利用率、质量。`--history [模型]` 打印趋势表，每行给出相对上一条和相对历史最佳的变化。`--record` 与 `--probe-args` 同用时拒绝，因为带故障注入的数据不该进历史。

### ⑥ A/B：改动是否真的变快

`scripts/dev eval --ab <git-ref | probe:"参数">`：

- 给 git ref 时，在 `.scratch/ab/` 下建一个 worktree，用 release 预设只编译 probe，完成后删除。给 `probe:"参数"` 时，对同一个二进制比较两组参数。
- 按 A B B A 的顺序交替运行，每次只启动一个 probe 进程，并持有 GPU 锁，这样温度漂移和后台干扰在两边均摊。
- 相邻的 A、B 配成一对，取对数比，求平均和 99% 的 t 区间。区间排除 0 且变化不小于 0.3% 才说「变慢 / 变快」，否则说「没有大于 X% 的差别」。X 是区间的外沿。
- 与其他进程相撞的一对（离中位数超过 4 个稳健标准差）被剔除并注明，不然一次后台干扰就能把「没有差别」判成「变慢」。
- 全部对话合计的区间半宽还大于 0.75% 时自动加对，最多 16 对。何时停只看区间宽度，不看结论：每加一对就看一次、一出现差别就停，误报率会远高于 1%。
- 基线若是旧版本的 probe（没有 `--rounds`），走兼容的老参数。

### ⑦ 记录格式与对比

`sydrix.eval/1` 升为 `sydrix.eval/2`。`--against` 遇到旧记录直接拒绝并说明原因，不做半对半错的比较。判定规则不变：先看质量，再只由对话时间决定。

### ⑧ `--quick`

每段对话 5 秒、只做一轮计数器和一轮逐核，仍然给出对话、利用率和损失排序。单模型约 60–90 秒（不含等待 GPU 锁）。

### ⑨ 只评价校准后的整段推理（2026-12-23 补充，记录格式 `sydrix.eval/3`）

用户的要求：除了算子的基础单元测试，都要用校准后的推理结果评价整个框架的效率；质量主要看文本的意思，相似度不用卡得太死。

- **先判断这次的时间能不能代表框架。** 下列任一情况都会写在摘要最前面，并且 `--record` 拒绝写入历史：没有校准；校准时的 macOS 与现在不同；内存只装得下一部分图；某段对话的 prefill 时间与校准时相差超过 5%；有意关掉了 ANE。清单里有图而引擎一次都没用，则直接报错退出。原来这种情况会悄悄退回纯 GPU，看起来只像引擎变慢了。
- **质量由任务决定。** 同一组任务用校准后的引擎和纯 GPU 各跑一遍，净丢失超过 1 题才算失败；另一条底线是平均 NLL 比纯 GPU 差 0.05 以上。top-1、KL 只列出供参考。两边的回答并排写进 `<模型>-answers.md`，措辞不同的排在前面，供人阅读。
- **任务集第 2 版**加入会自己读文件的 agent 任务、多轮对话和开放式回答。开放式回答只自动检查是否为空、是否陷入重复，好坏由人读。
- **场景加入 `long`**：上下文到 8K token，中间停顿 11 秒，用来覆盖长上下文和 ANE 休眠后的唤醒。
- **ANE 的账单独列出**：它承担了 prefill 矩阵乘法的多少、固定形状里有多少是填充、GPU 为它多做了哪些准备工作、GPU 等了多久。
- 单独的 prefill / decode 速度（`sydrix bench`）改为只在 `--isolated` 时运行，不参与结论。

## 引擎的改动

`MetalOps::attention` 现在登记 attention 核的 flops（`4 · n_heads · head_dim · keys`）。原来这两个核的 flops 是 0，prefill 的 attention 因此整段被算作损失。

## 验收（qwen3-0.6b q4_k_m）

见 [P4 实测](bench-p4-hetero-m2pro.md) 的评测 v2 一节；数字也记在 `tools/bench/baselines/eval-history.jsonl`。

## 未证明的部分

- GPU 能耗没有独立参照，只能说量级合理（读负载约 5.9 W，空闲 2 s 为 0.19 J）。
- CPU、ANE、DRAM 的能耗读不到；CPU 的 DRAM 读受后台影响，只在安静时可信。
- ANE 的 DRAM 计数器没有独立的已知负载，只和由 flops 推算的权重字节对照过。
- 损失排序里核的 roofline 用的是核自己登记的字节与 flops；没登记的核无法区分「真的慢」与「没记账」，所以被单独标注。
- 在 16 GB 的机器上，一次评测的 A/B 对比仍会被其他进程打扰；剔除异常对只能降低风险，不能消除。
