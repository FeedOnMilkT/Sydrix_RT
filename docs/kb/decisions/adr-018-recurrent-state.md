---
title: "ADR-018: 循环状态——放在几个槽里，会话只能回到还留着的位置"
slug: "adr-018-recurrent-state"
source: "local"
status: "draft"
updated: "2026-12-24"
tags: [adr, p6, linear-attention, kda, state, session, memory, ling]
summary: "线性注意力的状态大小固定，但不能像 KV cache 那样截短。状态放在 8 个槽里，每次前向从一个槽读、写到另一个槽；多出来的槽就是会话能回去的位置，由 CarryBook 按「丢掉它要重算多少 × 多可能回去」决定放弃哪个。Block 只声明 carry_bytes，不知道槽的存在。会话存盘暂时对这类模型返回不支持。"
---

# ADR-018：循环状态

> 起因是 P6 的第一个模型 Ling-3.0-tiny：24 层里有 18 层 KDA（[arch-descriptor](../../specs/arch-descriptor.md) §4.2）。同一套机制之后给 Qwen3.5 的 Gated DeltaNet 和 Nemotron 的 Mamba-2 用。

## 问题

KV cache 每个位置一份，会话退回第 n 个 token 只要把长度改成 n。循环状态是「到目前为止所有 token」的一份总和，减不掉后来的 token。而引擎里有三处要退回：

1. **多轮对话**：聊天模板会重新渲染上一条回复，新提示词和会话里的内容通常在最后几十个 token 处分叉。
2. **提前结束的生成**：两步流水线在知道第 i 个 token 是终止符时，第 i+1 步已经在跑，它写的状态不能要。
3. **失败的前向**：ANE 那部分失败时，同一段 token 由 GPU 重算，起点必须还在。

## 决策

### ① 每次前向写到另一个槽

`StatePool` 为每层留 `kCarrySlots = 8` 份状态。一次前向从一个槽读、写到另一个槽，从不原地改。于是第 2、3 条自然成立：旧状态还在原来的槽里。

Block 只做两件事：在 `BlockFootprint::carry_bytes` 里说明一份状态多大，在 `encode()` 里从 `carry_in` 读、写到 `carry_out`。`pos0 = 0` 时 `carry_in` 视为全 0，不需要清零。它不知道有几个槽，也不知道会话会回退。

### ② 用不到的槽就是能回去的位置

`CarryBook`（`engine/src/runtime/carry_book.*`）记录每个槽是多少个 token 之后的状态。需要新槽时，放弃代价最小的那个：

```
代价 = 没有它要多重算的 token 数 × 会话回到这里的可能性
可能性 = 密度 1 / (离末尾的距离 + 256) 在它负责的那段位置上的积分；标记过的位置再加一个大得多的常数
```

- `Session::prefill()` 结束时标记该位置：下一轮去掉上一轮的思考内容时，正好退回到上一个提示词的末尾。
- 效果由 `test_carry.cpp` 固定：连续 6 轮、每轮回复 700 个 token 之后，最近两个提示词的末尾都还在；退回几个 token 最多重算 64 个。

`Session::truncate(n)` 返回实际退到的位置，它可能小于 n，调用方从那里重新 prefill。没有循环状态的模型行为不变。

生成时如果 token 可能被拒收（[ADR-022](adr-022-constrained-tool-calls.md)），`advance` 可以多留一个状态。只在已经拒收过的回复里这样做，平时不占能回去的位置。

### ③ 状态用 f32

记忆长达几千个 token 的维，每步衰减系数与 1 的差小于 f16 能分辨的间隔。权重仍是量化的，这里只涉及运行时状态。

### ④ 内存

一个槽约 20 MB（Ling），8 个约 157 MB，全部计入账本。相比之下它每个位置的缓存只有 6.8 KiB，16384 的上下文是 109 MB。

## 没有做的

- **会话存盘**：`export_state` / `import_state` 按位置区间搬数据，循环状态没有区间可言。目前返回 `kUnsupported`，服务端的会话缓存因此不起作用。要支持它，得在格式里加上「第 n 个 token 处的整份状态」。
- **按块反推旧状态**：delta 规则的更新理论上可逆，但要除以可能接近 0 的衰减系数，数值上不可靠。
- **只留两个槽、回退就全部重算**：几千个 token 的对话每轮都要重算，正是[多轮对话](adr-009-kv-session-store.md)要避免的。
