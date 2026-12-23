---
title: "扩展与移植指南：换一台 Mac、加内核、加模型时改哪里"
slug: "extending"
source: "local"
status: "accepted"
updated: "2026-12-23"
tags: [portability, chip-profile, registry, block, dtype, development]
summary: "每种扩展只改一处表 + 一份实现；换 Apple Silicon Mac 的步骤（跑测试 → tune-gpu → 加一行芯片参数）；哪些是所有芯片共用的契约、哪些可调；目前不支持什么。"
---

# 扩展与移植指南

## 1. 原则

- **硬件差异是数据，不是分支。** 引擎其他部分只读 `ChipProfile` 和 `ResourcePolicy` 里的数字，不写「如果是 M2 Pro」「如果是 companion」。
- **选择只在加载时做。** 表在加载时查一次，结果编译进特化管线或存成普通结构体。每生成一个 token 不查表，也不为此新增虚调用。
- **参数只影响速度，不影响结果。** 任何通过校验的 `ChipProfile` 都应输出同样的 token，`test_portability.cpp` 用一套差别很大的参数检查这一点。

## 2. 改哪里

| 要加什么 | 表（加一行） | 实现 | 会提醒你漏了什么 |
| :--- | :--- | :--- | :--- |
| 一款芯片 | `kTunedChips`，`engine/src/backends/metal/chip_profile.cpp` | 无 | `chip:` 测试检查取值范围和重复 |
| 资源档位 | `resource_policy()`，`engine/src/resource/resource_policy.cpp` | 无；服务端要做的部分通过 `sdx_host_policy` 读到 | 编译器（`switch` 未覆盖） |
| 权重 dtype | `kDtypes`，`engine/src/format/dtype.hpp`；Rust 侧 `sydrix_format::sdx::Dtype` | `k_embed_*`、`k_gemv_*`、`k_gemm_*` | 参考实现 `dtype_codec.cpp` 编译失败 |
| Block（注意力、FFN、MoE…） | `kMixers` / `kFfns`，`engine/src/blocks/registry.cpp` | `blocks/<类别>/`，实现 `Block` 接口 | 加载时报 `no Block implements …` |
| 模型家族 | `FAMILIES`，`crates/sydrix-convert/src/arch/mod.rs` | `arch/<family>.rs` | 转换时报 `unsupported model_type` |
| 对话格式 | `ChatFormat::ALL`，`crates/sydrix-chat/src/formats/mod.rs` | `formats/<family>.rs` | 模型卡测试 |
| 驱动 ANE 的框架 | `kFrameworks`，`engine/src/backends/ane/frameworks.cpp` | `backends/ane/`，实现 `GraphSet`；`tools/ane/build_ffn.py` 的 `FRAMEWORKS` 加一行，给出写图的函数 | 日志里没有 `gpu+ane`；`ffn offload` 测试约束接口行为 |
| 引擎模块 | `ALLOWED`，`scripts/check_layers.py` | `engine/src/<模块>/` | `scripts/dev lint` |

## 3. 换一台 Mac

1. `scripts/dev build && scripts/dev test`。GPU 不满足内核契约（§4）时，加载会报出具体内核名，不会悄悄算错。
2. 不做任何修改也能用：没有对应条目的芯片，先借用同型号、不同 GPU 核数的参数，再没有就用表里第一行。日志（info 级）会说明借用了谁的参数。
3. 调参：

   ```bash
   scripts/dev tune-gpu ~/.sydrix/models/qwen3-4b/q8_0.sdx ~/.sydrix/models/qwen3-4b/q4_k_m.sdx
   ```

   约 2 分钟。期间不要运行其他占 GPU 的程序。选内存放得下的最大模型，小模型看不出矩阵内核的差别。
4. 把输出填进 `kTunedChips` 的新一行。没列出的字段沿用默认值。
5. `scripts/dev roofline`，再对每个模型跑 `scripts/dev ane-calibrate <model-id>`，得到这台机器的 GPU + ANE 切分。
6. `scripts/dev bench <model> --quant <quant> --baseline` 存一份这台机器的回归基线（文件名带芯片 id，不会覆盖别的机器）。
7. `scripts/dev profiles --model <model-id>`：测 companion 档位让前台程序慢多少。40% 的 GPU 占空比是在 M2 Pro 上定的（[ADR-012](../kb/decisions/adr-012-resource-profiles.md)）；内存带宽小的芯片如果超过 15%，要调低 `resource_policy()` 里的值。

内存预算、保底线按本机内存计算，不需要改。

## 4. 契约与可调参数

| | 在哪里 | 换芯片时 |
| :--- | :--- | :--- |
| **契约**：SIMD 组宽 32、GEMM 瓦片 64 × 32、注意力瓦片等 | `engine/shaders/common/sdx_shared.h` | 不改。加载时检查（`Kernels::load`） |
| **可调**：GEMV 形状、GEMV / GEMM 切换行数、注意力加宽 | `ChipProfile` | `tune-gpu` |
| **策略**：预算、命令缓冲时长、GPU 占空比、压力下的停顿、空闲释放 | `ResourcePolicy` | 按内存自动缩放 |

新芯片有全新硬件能力（如 M5 的 GPU 神经加速器）时，调参数不够，需要新内核：在 `engine/shaders/` 加内核，在 `Kernels::load` 里按设备能力选用。`MetalOps` 以上的代码不用动。

## 5. 目前的限制

- 只在 M2 Pro（16 核 GPU，16 GB）上测过。其他芯片的选择与回退逻辑有单元测试，但**没有实机验证**。
- 最低要求：M1（`MTLGPUFamilyApple7`），Metal 3.1（macOS 14）。
- 不支持 iPhone / iPad：着色器按 macOS SDK 编译，防卡死机制依赖跨进程文件锁和 macOS 的内存压力接口。
- GPU + ANE 的切分已由 `roofline.json` 推导；内核参数还不是，属于 P3 之后，见[开发计划 §10.1](development-plan.md)。
