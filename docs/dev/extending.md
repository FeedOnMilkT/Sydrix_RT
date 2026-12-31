---
title: "扩展与移植指南：换一台 Mac、加内核、加模型时改哪里"
slug: "extending"
source: "local"
status: "accepted"
updated: "2026-12-25"
tags: [portability, chip-profile, registry, block, dtype, development]
summary: "每种扩展只改一处表 + 一份实现；结构都见过的模型不改源码；接一个新架构模型的步骤；换 Apple Silicon Mac 的步骤（跑测试 → 每个模型跑一遍 tune-gpu 和 ane-calibrate）；哪些是所有芯片共用的契约、哪些可调；目前不支持什么。"
---

# 扩展与移植指南

## 1. 原则

- **硬件差异是数据，不是分支。** 引擎其他部分只读模型的调度描述符（ADR-024）和 `ResourcePolicy` 里的数字，不写「如果是 M2 Pro」「如果是 companion」。
- **选择只在加载时做。** 描述符在加载时读一次，结果编译进特化管线或存成普通结构体。每生成一个 token 不读描述符，也不为此新增虚调用。
- **一份模板，每个模型一个实例。** 模块在自己的文件里声明参数、候选值和怎样量；加载时按模型的形状和描述符定成这个模型专属的一份。接入结构都见过的模型不改源码。
- **参数只影响速度，不影响结果。** 任何通过校验的调度描述符都应输出同样的 token，`test_portability.cpp` 用一套差别很大的参数检查这一点。

## 2. 改哪里

| 要加什么 | 表（加一行） | 实现 | 会提醒你漏了什么 |
| :--- | :--- | :--- | :--- |
| 一款芯片 | 无：对每个模型跑 `scripts/dev tune-gpu` 和 `ane-calibrate` | 无 | 日志里写 `default schedule` |
| 一个可调的参数 | 无 | 用它的模块的 `load`：`tuning.number()` 声明名字、默认值和范围，`try_each()` 或 `try_from()` 声明候选值。校准工具从引擎拿到清单，不用改 | 描述符里写了引擎没有的名字会报警告；默认值必须等于加它之前的行为，否则命令流记录的测试失败 |
| 资源档位 | `resource_policy()`，`engine/src/resource/resource_policy.cpp` | 无；服务端要做的部分通过 `sdx_host_policy` 读到 | 编译器（`switch` 未覆盖） |
| 权重 dtype | `kDtypes`，`engine/src/format/dtype.hpp`；Rust 侧 `sydrix_format::sdx::Dtype` | `k_embed_*`、`k_gemv_*`、`k_gemm_*`、`k_gemm_few_*` | 参考实现 `dtype_codec.cpp` 编译失败 |
| Block（注意力、FFN、MoE…） | `kMixers` / `kFfns`，`engine/src/blocks/registry.cpp` | `blocks/<类别>/`，实现 `Block` 接口 | 加载时报 `no Block implements …` |
| 模型家族 | `FAMILIES`，`crates/sydrix-convert/src/arch/mod.rs` | `arch/<family>.rs` | 转换时报 `unsupported model_type` |
| 对话格式 | `ChatFormat::ALL`，`crates/sydrix-chat/src/formats/mod.rs` | `formats/<family>.rs` | 模型卡测试 |
| 驱动 ANE 的框架 | `kFrameworks`，`engine/src/backends/ane/frameworks.cpp` | `backends/ane/`，实现 `ProductGraph`；`tools/ane/weightless.py` 写它的图 | 日志里没有 `gpu+ane`；`ane products` 测试约束接口行为 |
| 引擎模块 | `ALLOWED`，`scripts/check_layers.py` | `engine/src/<模块>/` | `scripts/dev lint` |

### 2.1 接一个新架构的模型

P6 接 Ling-3.0-tiny 时走的顺序。引擎里不出现模型名；每一步都能单独验证。

**动手前先问一遍。** `sydrix check <repo> --gguf <文件>` 读 GGUF 的元数据和张量表（文件只下了开头也行），一次列出：架构是否认识、没有位置的张量、缺的 dtype、引擎缺的 Block、对话模板和工具格式认不认得、大约要多少内存。`sydrix convert --dry-run` 是其中不碰引擎的那一半。每一项都带“下一步做什么”，对应下面的步骤。转换完之后，`sydrix check <id>` 再查一遍卡、对话格式、停止符、上下文上限、pi 条目、黄金数据和校准，哪一步还没做会标 `todo`。`memory` 一项分两种：此刻装不下、关掉程序可能就够的是 `todo`（`SHORT BY …`）；权重加激活本身就超过引擎允许一个模型占用的预算（`ResourcePolicy::memory_budget_bytes`，`CANNOT FIT`）的是 `FAIL`，没有办法，不要去下载。预算以下、但超出日常用法的，引擎照样收，`check` 不替它再定一条线。

1. **先写规格**：在 [arch-descriptor](../specs/arch-descriptor.md) 登记新的 `kind`、它的公式、规范张量名和每个参数的缺省值。引擎对不认识的参数拒绝加载（见第 4 步），所以转换器多写一个键，规格和 Block 的已知键表都要加。
2. **转换器**：`arch/<family>.rs` 把 config 变成描述符，把张量名对应过来。能融合的矩阵在这里融合（`with_tail` 让量化类型不同的部分放在最后），按头交错存放的用 `interleaved`。config 里写了每层类型的模型还要给 `pin_layers`，这样 `--layers N` 切出来的小模型才合法。检查点的排列或偏置和规格不同时，在这里改回规格的样子（头的次序、`1 + w` 折进权重）；规格里有对应参数的（`gated_delta_net.qk_layout`、`kda` / `gated_delta_net` / `mamba2` 的 `o_norm_offset`）就如实写出来，不借用顶层的 `norm.offset`。
3. **参考实现**：`engine/tests/reference/` 里用最直白的 f32 循环照公式写一遍。之后每个内核都和它比。
4. **Block**：`footprint()` 说明需要什么，`bind()` 绑定权重，`encode()` 只调 `MetalOps`。解析参数时先调 `blocks/params.hpp` 的 `check_keys(obj, 已知键, where)`：写错或多写的键返回 `kUnsupported`，不会悄悄取缺省值。

   | Block 需要 | 声明 |
   | :--- | :--- |
   | 每个位置一份的缓存 | `state_bytes_per_position`、`state_run_bytes`；只看最近几个位置的再加 `state_window` |
   | 大小固定的循环状态 | `carry_bytes`；从 `carry_in` 读、写到 `carry_out`，不原地改（ADR-018） |
   | 临时空间 | `scratch_bytes(rows)`；用一个布局函数和 `Regions` 切分，`encode()` 切真的缓冲、`scratch_bytes()` 只计数（`counted_bytes()`），所以不会有第二份公式；各 Block 轮流用同一块，大小取要得最多的那一个。随行数增长的部分按组算（每组有上限，如 delta net 的 `kGroupBytes`），一次预填充分几组做，不随上下文线性长大 |
   | 把 token 分给专家 | `routes()` 说明选择结果放在哪里，校准和评测由此知道哪些专家最忙 |
   | 更大的分块才能填满矩阵瓦片 | `full_speed_rows` |
   | 3 到 4 个 token 的前向也接 half 输入（权重只读一遍） | `half_input_rows`（默认 2，最多 `MetalOps::kHalfInputRowsMax`）；声明前要用 `check_model` 的 3、4 个 token 的前向对拍；整个模型取各 Block 的最小值 |
   | 猜错的 token 能退回（投机解码） | 只有循环状态需要：`kept_bytes_per_token` 说明每个 token 留多少中间结果，`encode()` 把它写到 `BlockIo::kept`（没有时照旧写临时空间），`replay()` 用它从旧状态重算前几行，不读权重。有循环状态而没有 `replay()` 的模型不起草（ADR-025）。MTP 块是一个普通的层（arch-descriptor §4.1），转换器写出 `heads.mtp` 和 `mtp.0.*` 就能用来起草，引擎不用改（ADR-026） |
   | 专用内核 | 新增一对 `ops_<家族>.{hpp,cpp}`（一个 `OpFamily`：内核、参数、编码函数）和着色器的共用头文件 `sdx_params_<家族>.h`；`bind()` 里调 `binder.uses(k…Ops)`。没有 Block 用到的家族不编译，也不占描述符 |
   | 每个头各乘一块的矩阵 | `binder.grouped()` 和 `MetalOps::grouped_matmul()` |

   大矩阵一律经 `product()` 交出去：ANE 能不能分担由它决定，Block 不用管。
5. **黄金数据**：新模型只加 `tests/golden/<id>.toml`（`qwen3-cases.toml` 这类 `-cases` 文件不是模型），`engine/tests/test_golden.cpp` 自己找出来，源码里没有模型列表。`<id>` 以量化结尾，`<模型目录>-<量化>`（从最后一个 `-` 切开）：整个模型的 .sdx 在 `$SYDRIX_HOME/models/<模型目录>/<量化>.sdx`，切片模型（`gguf.layers`）的在 `.scratch/golden/<id>/<量化>.sdx`。有哪些用例、哪个是逐 token 对拍、是不是切片，读 `scripts/dev golden` 导出时写的 `.scratch/golden/<id>/meta.json`，所以旧的导出不用重做。还没导出的模型在引擎测试里显示为一条跳过，说明要跑的命令，不会不见。
6. **对话格式**：`formats/<family>.rs`。解析器从 `ReplyContext` 得到请求里的工具定义，因此能按参数的类型还原文本里的值。工具调用写在标签里的格式（Ling、`function_xml`）共用 `formats/calls.rs`（思考块、不完整的调用、写坏的调用）：新格式只实现 `CallBody`（一个 `<tool_call>` 里面怎么读，以及读到一半时哪些参数已经确定：字符串参数边生成边发给客户端，发出去的不能再改）、`Layout`（模板在块之间写什么空白）和 `Pairs`（参数的键和值用什么标签）。`CallSyntax` 写明调用怎么开始、怎么结束、参数的语法，生成时工具调用就会守住工具的 schema（ADR-022）；引擎和服务端不用改。解析器认的写法，语法也要认（例如 Python 的 `True`），否则会白白拒收。模板和格式要一起测：`tests/golden/chat-<名字>.json` 对拍 transformers 的文本和 token（文件里写 `chat_format` 和一个必须能停住回复的 `stop_token`，用例可以用 `kwargs` 设任意模板变量；`scripts/dev chat-golden`；`template_parity.rs` 自己找出所有这样的文件，新模型只加文件，没有用例的格式或没有格式的文件都会让测试失败），`crates/sydrix-chat/tests/*_template.rs` 查「解析 → 放回助手消息 → 渲染」是否得到生成的原文——引擎只复用到下一轮提示与已生成文本第一个不同的 token，循环状态又不能便宜地回退。模板自己做不到的（历史里的思考被丢掉、空白被改写）写在测试里。
7. **评测与校准**：`scripts/dev eval --quick --models <id>/<quant>`，然后按次序跑 `scripts/dev tune-gpu <.sdx>` 和 `scripts/dev ane-calibrate <id>`：前者量出 GPU 怎样干活最快，后者按那样的 GPU 找值得分担的矩阵，两者写进同一个[描述符](../specs/schedule.md)。要和 llama.cpp 比答案，`scripts/dev tasks <网址>` 把 `eval` 的任务题问给任何兼容 OpenAI 的服务（`sydrix serve` 或 `llama-server`），结果可以互相对照。
8. **模型卡与接入 pi**：模型卡 `configs/models/<id>.toml`（上下文按内存定，不按模型支持的上限；`sydrix check <id>` 会查）。再在 `configs/pi/models.json` 加窗口和回复上限，在 `configs/pi/settings.json` 加压缩阈值：`reserveTokens` = `maxTokens` + 512，总能放下一条完整的回复；`keepRecentTokens` 给系统提示、摘要和后续工作留出至少 3500。漏了任何一个，`tools/eval/test_pi_settings.py` 会失败。最后用真的 pi 试：`scripts/dev pi --models <id> --runs 3`。

**检查旧常数。** 在原来的模型上调出来的数，换一个形状就可能不成立。Ling 查出的几个：按专家排序的门槛（描述符的 `moe.sort_min_rows`）、每块 512 个 token、评测文本一定会经过 ANE。能由形状推出来的就推；取决于模型内容的（哪些专家忙、激活有多大）由校准在真实文本上量；取决于芯片和形状的放进模型的调度描述符，由 `tune-gpu` 量。它还不会量按专家排序的门槛：要手写一份描述符，用 `sydrix_kernel_profile --schedule <文件> --text <文件>` 在真实文本上比较。

## 3. 换一台 Mac

1. `scripts/dev build && scripts/dev test`。GPU 不满足内核契约（§4）时，加载会报出具体内核名，不会悄悄算错。
2. 不做任何修改也能用：没有描述符的模型用 M2 Pro 上测的默认值，日志（info 级）里写 `default schedule`。
3. 调参：

   ```bash
   scripts/dev tune-gpu ~/.sydrix/models/mellum2.1-12b-instruct/q4_k_m.sdx ~/.sydrix/models/ling-3.0-tiny/q4_k_m.sdx
   ```

   每个模型要几分钟。期间不要运行其他占 GPU 的程序。每个要用的模型都跑一遍；小模型的矩阵内核差别看不出来，就保持默认值。
4. 结果直接写进 `$SYDRIX_HOME/calib/<芯片>/<模型>/`（[格式](../specs/schedule.md)），下次加载就生效，不用改代码。
5. `scripts/dev roofline`，再对每个模型跑 `scripts/dev ane-calibrate <model-id>`，得到这台机器的 GPU + ANE 切分。
6. `scripts/dev bench <model> --quant <quant> --baseline` 存一份这台机器的回归基线（文件名带芯片 id，不会覆盖别的机器）。
7. `scripts/dev profiles --model <model-id>`：测 companion 档位让前台程序慢多少。40% 的 GPU 占空比是在 M2 Pro 上定的（ADR-012）；内存带宽小的芯片如果超过 15%，要调低 `resource_policy()` 里的值。

内存预算、保底线按本机内存计算，不需要改。

## 4. 契约与可调参数

| | 在哪里 | 换芯片时 |
| :--- | :--- | :--- |
| **契约**：SIMD 组宽 32、GEMM 瓦片的三种形状、注意力瓦片等 | `engine/shaders/common/sdx_shared.h`，只有一个家族用的在 `sdx_params_<家族>.h` | 不改。加载时检查（`Kernels::load`） |
| **可调**：每种矩阵的 GEMV 形状（`rows_per_sg`、`sgs_per_tg`）、GEMV / GEMM 切换行数和少量 token 的内核从几行起用（`few_min_rows`）、3 到 4 个 token 的 GEMV 形状（`rows_per_sg_x3`、`rows_per_sg_x4`）、按专家排序的最少行数、注意力的 SIMD 组数和换用矩阵内核的上下文长度、矩阵的几部分是否并排跑 | 模型的调度描述符 | `tune-gpu` |
| **策略**：预算、命令缓冲时长、GPU 占空比、压力下的停顿、空闲释放 | `ResourcePolicy` | 按内存自动缩放 |

新芯片有全新硬件能力（如 M5 的 GPU 神经加速器）时，调参数不够，需要新内核：在 `engine/shaders/` 加内核，在 `Kernels::load` 里按设备能力选用。`MetalOps` 以上的代码不用动。

## 5. 目前的限制

- 只在 M2 Pro（16 核 GPU，16 GB）上测过。其他芯片的选择与回退逻辑有单元测试，但**没有实机验证**。
- 最低要求：M1（`MTLGPUFamilyApple7`），Metal 3.1（macOS 14）。
- 不支持 iPhone / iPad：着色器按 macOS SDK 编译，防卡死机制依赖跨进程文件锁和 macOS 的内存压力接口。
- 内核参数和 GPU + ANE 的切分都由校准测出；按专家排序的门槛还不行（见 §2 末尾），没有描述符时用 M2 Pro 的默认值。
