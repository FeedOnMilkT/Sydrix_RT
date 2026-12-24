---
title: "扩展与移植指南：换一台 Mac、加内核、加模型时改哪里"
slug: "extending"
source: "local"
status: "accepted"
updated: "2026-12-25"
tags: [portability, chip-profile, registry, block, dtype, development]
summary: "每种扩展只改一处表 + 一份实现；接一个新架构模型的步骤；换 Apple Silicon Mac 的步骤（跑测试 → tune-gpu → 加一行芯片参数）；哪些是所有芯片共用的契约、哪些可调；目前不支持什么。"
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
| 驱动 ANE 的框架 | `kFrameworks`，`engine/src/backends/ane/frameworks.cpp` | `backends/ane/`，实现 `GraphSet`；`tools/ane/build_graphs.py` 的 `FRAMEWORKS` 加一行，给出写图的函数 | 日志里没有 `gpu+ane`；`ane offload` 测试约束接口行为 |
| 引擎模块 | `ALLOWED`，`scripts/check_layers.py` | `engine/src/<模块>/` | `scripts/dev lint` |

### 2.1 接一个新架构的模型

P6 接 Ling-3.0-tiny 时走的顺序。引擎里不出现模型名；每一步都能单独验证。

**动手前先问一遍。** `sydrix check <repo> --gguf <文件>` 读 GGUF 的元数据和张量表（文件只下了开头也行），一次列出：架构是否认识、没有位置的张量、缺的 dtype、引擎缺的 Block、对话模板和工具格式认不认得、大约要多少内存。`sydrix convert --dry-run` 是其中不碰引擎的那一半。每一项都带“下一步做什么”，对应下面的步骤。转换完之后，`sydrix check <id>` 再查一遍卡、对话格式、停止符、上下文上限、pi 条目、黄金数据和校准，哪一步还没做会标 `todo`。

1. **先写规格**：在 [arch-descriptor](../specs/arch-descriptor.md) 登记新的 `kind`、它的公式和规范张量名。
2. **转换器**：`arch/<family>.rs` 把 config 变成描述符，把张量名对应过来。能融合的矩阵在这里融合（`with_tail` 让量化类型不同的部分放在最后），按头交错存放的用 `interleaved`。config 里写了每层类型的模型还要给 `pin_layers`，这样 `--layers N` 切出来的小模型才合法。
3. **参考实现**：`engine/tests/reference/` 里用最直白的 f32 循环照公式写一遍。之后每个内核都和它比。
4. **Block**：`footprint()` 说明需要什么，`bind()` 绑定权重，`encode()` 只调 `MetalOps`。

   | Block 需要 | 声明 |
   | :--- | :--- |
   | 每个位置一份的缓存 | `state_bytes_per_position`、`state_run_bytes`；只看最近几个位置的再加 `state_window` |
   | 大小固定的循环状态 | `carry_bytes`；从 `carry_in` 读、写到 `carry_out`，不原地改（[ADR-018](../kb/decisions/adr-018-recurrent-state.md)） |
   | 临时空间 | `scratch_bytes(rows)`；用一个布局函数和 `Regions` 切分，`encode()` 切真的缓冲、`scratch_bytes()` 只计数，所以不会有第二份公式；各 Block 轮流用同一块，大小取要得最多的那一个 |
   | 把 token 分给专家 | `routes()` 说明选择结果放在哪里，校准和评测由此知道哪些专家最忙 |
   | 更大的分块才能填满矩阵瓦片 | `full_speed_rows` |
   | 专用内核 | `bind()` 里调 `binder.uses(OpSet::…)`；没有 Block 用到的内核不编译 |
   | 每个头各乘一块的矩阵 | `binder.grouped()` 和 `MetalOps::grouped_matmul()` |

   大矩阵一律经 `product()` 交出去：ANE 能不能分担由它决定，Block 不用管。
5. **黄金数据**：`scripts/dev golden` 对切片模型导出每层输出，写进 `tests/golden/`。
6. **对话格式**：`formats/<family>.rs`。解析器从 `ReplyContext` 得到请求里的工具定义，因此能按参数的类型还原文本里的值。工具调用写在标签里的格式（Ling、`function_xml`）共用 `formats/calls.rs`（思考块、不完整的调用、写坏的调用）：新格式只实现 `CallBody`（一个 `<tool_call>` 里面怎么读）和 `Layout`（模板在块之间写什么空白）。模板和格式要一起测：`tests/golden/chat-<名字>.json` 对拍 transformers 的文本和 token（文件里写 `chat_format` 和一个必须能停住回复的 `stop_token`，用例可以用 `kwargs` 设任意模板变量；`scripts/dev chat-golden`；`template_parity.rs` 自己找出所有这样的文件，新模型只加文件，没有用例的格式或没有格式的文件都会让测试失败），`crates/sydrix-chat/tests/*_template.rs` 查「解析 → 放回助手消息 → 渲染」是否得到生成的原文——引擎只复用到下一轮提示与已生成文本第一个不同的 token，循环状态又不能便宜地回退。模板自己做不到的（历史里的思考被丢掉、空白被改写）写在测试里。
7. **评测与校准**：`scripts/dev eval --quick --models <id>/<quant>`，然后 `scripts/dev ane-calibrate <id>`。校准自己从权重表里找值得分担的矩阵。
8. **接入 pi**：在 `configs/pi/models.json` 加窗口和回复上限，在 `configs/pi/settings.json` 加压缩阈值（[规则](development-plan.md)，3.3 节）。漏了任何一个，`tools/eval/test_pi_settings.py` 会失败。

**检查旧常数。** 在原来的模型上调出来的数，换一个形状就可能不成立。Ling 查出的几个：按专家排序的门槛（`ChipProfile::moe_sort_min_rows`）、每块 512 个 token、评测文本一定会经过 ANE。能由形状推出来的就推；取决于模型内容的（哪些专家忙、激活有多大）由校准在真实文本上量；取决于芯片的放进 `ChipProfile`。`tune-gpu` 还不会量按专家排序的门槛，要用 `sydrix_kernel_profile --moe-sort-min-rows` 手动比较。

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
| **契约**：SIMD 组宽 32、GEMM 瓦片的三种形状、注意力瓦片等 | `engine/shaders/common/sdx_shared.h` | 不改。加载时检查（`Kernels::load`） |
| **可调**：GEMV 形状、GEMV / GEMM 切换行数、按专家排序的最少行数、注意力加宽 | `ChipProfile` | `tune-gpu` |
| **策略**：预算、命令缓冲时长、GPU 占空比、压力下的停顿、空闲释放 | `ResourcePolicy` | 按内存自动缩放 |

新芯片有全新硬件能力（如 M5 的 GPU 神经加速器）时，调参数不够，需要新内核：在 `engine/shaders/` 加内核，在 `Kernels::load` 里按设备能力选用。`MetalOps` 以上的代码不用动。

## 5. 目前的限制

- 只在 M2 Pro（16 核 GPU，16 GB）上测过。其他芯片的选择与回退逻辑有单元测试，但**没有实机验证**。
- 最低要求：M1（`MTLGPUFamilyApple7`），Metal 3.1（macOS 14）。
- 不支持 iPhone / iPad：着色器按 macOS SDK 编译，防卡死机制依赖跨进程文件锁和 macOS 的内存压力接口。
- GPU + ANE 的切分已由 `roofline.json` 推导；内核参数还不是，属于 P3 之后，见[开发计划 §10.1](development-plan.md)。
