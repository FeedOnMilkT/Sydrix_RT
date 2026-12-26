---
title: "Sydrix_RT 开发规范"
slug: "development-conventions"
source: "local"
status: "accepted"
updated: "2026-12-26"
tags: [conventions, repo-layout, file-lifecycle, cpp20, rust, metal, testing, docs]
summary: "仓库目录分类与归属、持久/临时文件生命周期、命名、C++/Rust/Metal/Python 代码规范、文档规范、测试与基准、版本管理及 AI agent 行为约束。"
---

# Sydrix_RT 开发规范

> 适用于所有人和所有 AI agent（Claude、Gemini 等）。与 [`AGENTS.md`](../../AGENTS.md) 冲突时以 `AGENTS.md` 为准；修改本规范需同步更新 `AGENTS.md` 的引用。
> 计划与架构见 [`development-plan.md`](development-plan.md)。

---

## 1. 核心原则

1. **每个文件都有唯一的家**：新文件必须落在 §2 目录表里的某个目录。没有合适的目录，就先改本规范，再建目录。
2. **持久和临时严格分开**：会进 git 的是持久文件；所有中间产物、实验输出、日志、草稿一律放进被忽略的临时区（§3）。**仓库根目录和源码目录里不允许出现临时文件。**
3. **大文件不进仓库**：模型权重、`.sdx`、`.gguf`、`.safetensors`、PDF、基准原始数据，一律放仓库外或临时区。
4. **一事一处**：同一信息只保存一份，其他地方用链接引用，不复制。

---

## 2. 目录结构与归属

```
Sydrix_RT/
├── AGENTS.md  CLAUDE.md  GEMINI.md  README.md      # 根目录只放入口文档和构建清单
├── CMakeLists.txt  CMakePresets.json                # C++ 后端构建
├── Cargo.toml  Cargo.lock  rust-toolchain.toml      # Rust 工作区
├── .clang-format  rustfmt.toml  .editorconfig  .gitignore
│
├── engine/                     # C++20 后端 libsydrix
│   ├── include/sydrix/         #   公开 C ABI 头（唯一跨语言边界）
│   ├── src/
│   │   ├── core/               #   基础类型、Status/Result、ArchDescriptor、日志
│   │   ├── format/             #   .sdx 读取与 mmap、dtype 表、权重引用（WeightRef / MatrixRef）
│   │   ├── resource/           #   防卡死：内存记账、压力看门狗、跨进程 GPU 排队、ResourcePolicy（不认识模型和后端）
│   │   ├── runtime/            #   Runtime、Model、Session、ExecutionPlan、GpuForward（层循环）、GpuPacer、StatePool、内存预估、WeightStore（权重的映射、预读、保温）、AneShare（ANE 分担的加载与让出）、ModelSource（文件头、计划、ANE 图的来源）、state_layout（每层状态的偏移与大小）
│   │   ├── hetero/             #   （P3 新建）RooflineModel、CostTable、Planner、PlacementPlan
│   │   ├── blocks/             #   attention/ linear_attn/（线性注意力和状态空间模型）ffn/（含 MoE）
│   │   ├── sampling/
│   │   ├── backends/
│   │   │   ├── metal/          #     Metal 设备、内核加载、命令缓冲、算子编码、芯片识别（metal-cpp）
│   │   │   ├── ane/            #     ANE 框架（Core ML；Core AI 预留）与统一接口 graph_set.hpp（唯一允许 Objective-C++ .mm 的目录）
│   │   │   └── cpu/            #     Accelerate / NEON / sysctl
│   │   └── capi/               #   C ABI 实现
│   ├── shaders/                #   .metal，按类别分子目录：common/ gemv/ gemm/ attention/ linear_attn/ moe/ norm/ sampling/
│   └── tests/                  #   C++ 单元测试和 kernel 对拍（CPU 参考实现放 tests/reference/，npz 读取与合成模型等共用夹具放 tests/support/）
│
├── crates/                     # Rust 前端（Cargo workspace members）
│   ├── sydrix-sys/             #   手写 FFI + build.rs 调用 CMake
│   ├── sydrix/                 #   安全封装
│   ├── sydrix-guide/           #   语法与 JSON Schema → 检查 token、算 mask（ADR-022）：只认字节，不认识模型和引擎
│   ├── sydrix-chat/            #   tokenizer、chat template、formats/<family>.rs 工具调用的解析和语法
│   ├── sydrix-session-store/   #   闲置会话的状态存盘（ADR-009）：只认字节和 token，不链接引擎
│   ├── sydrix-server/          #   模型卡、引擎工作线程、会话缓存的时机、OpenAI 兼容 HTTP/SSE、冒烟用例
│   ├── sydrix-format/          #   .sdx 读写与 dtype 表、$SYDRIX_HOME 模型库（纯 Rust，不链接引擎）
│   ├── sydrix-convert/         #   GGUF → .sdx；src/arch/<family>.rs；testing（test-support 特性）
│   └── sydrix-cli/             #   `sydrix` 可执行文件
│
├── configs/                    # 持久配置（小、可审阅的文本）
│   ├── models/<model-id>.toml  #   模型卡的默认值，编进 sydrix；模型目录里的 card.toml 优先
│   └── pi/                     #   pi agent 接入模板：models.json、settings.json（按模型设的压缩阈值）
│
├── tools/                      # 离线工具（不参与运行期），一个 uv 项目：pyproject.toml + uv.lock
│   ├── golden/                 #   HF transformers 参考输出导出
│   ├── ane/                    #   ANE 子图（graphs、build_graphs）、切分模型（split_model）、选图（plan）与校准（calibrate）、ANE 探针
│   ├── eval/                   #   评测框架（ADR-011、013）：对话场景、硬件计数器、按秒排序的损失、质量、历史与 A/B，`scripts/dev eval`；`hw_check` 用已知负载检查计数器；`agent_*` 是代理任务，`scripts/dev agent`，上下文快满时按 pi 的规则和 `configs/pi/` 的阈值压缩；`pi_eval` 在同一个沙盒里跑真的 pi，`scripts/dev pi`
│   └── bench/                  #   基准脚本；roofline/ 微基准；kernels/ 逐核计时与 tune_gpu；stress/ 防卡死压测；profiles/ 前台负载与档位；baselines/ 小型回归基线 JSON（持久）
│
├── tests/                      # 跨语言集成 / 端到端测试
│   └── golden/                 #   模型级对拍用例定义（不含大数据）
│
├── scripts/                    # 仓库维护脚本：dev（统一入口）、check_layers.py（引擎模块依赖检查）、sync_kb.py、fmt/lint
├── third_party/                # vendored 依赖（metal-cpp 等），记录版本和来源，禁止本地修改
│
├── docs/
│   ├── dev/                    #   开发计划、开发规范等工程治理文档
│   │   └── handoffs/           #     会话交接记录 YYYY-MM-DD-<topic>.md（只增不改）
│   ├── brand/                  #   标志：每套一个目录（SVG 原件 + 导出的 PNG），README.md 写明当前用哪套
│   ├── specs/                  #   接口与格式规范：c-abi.md、sdx-format.md、arch-descriptor.md
│   ├── skills/                 #   给 AI agent 用的技能，每个一个目录：SKILL.md + references/；.claude/skills/ 里是指向这里的链接
│   └── kb/                     #   知识库（规则见 AGENTS.md）
│       ├── docs/               #     Google Drive 镜像（只读，同步会覆盖）
│       ├── thesis/notes/       #     论文阅读笔记
│       ├── thesis/raw/         #     PDF 缓存（gitignored）
│       └── decisions/          #     ADR 与基准报告
│
├── .agents/  .claude/  .cargo/ # agent 配置；.cargo/config.toml 把 Cargo 输出指到 build/cargo
│
├── build/                      # [临时] CMake（build/dev、build/release）与 Cargo（build/cargo）输出
└── .scratch/                   # [临时] 一切中间产物（§3）
```

**禁止**：在根目录新建零散文件或目录；在 `engine/src` 里建 `misc/`、`utils2/`、`old/`、`backup/`、`tmp/` 这类目录；按模型名建引擎代码目录（如 `engine/src/qwen3/`）。模型差异必须通过描述符和 Block 表达。

### 2.1 引擎模块的依赖方向

`engine/src` 的模块只能依赖比自己低的层，不允许反向或循环：

```
core ← format ← backends/{cpu,ane,metal} ← blocks ← runtime ← capi
core ← resource, sampling ←────────────────────────┘
```

- `backends/*` 只懂张量和硬件，不认识 `ExecutionPlan`、`Session`；各后端之间互不依赖。
- `blocks/` 用后端的算子表达一层的计算；把 Block 串成前向的层循环在 `runtime/`。
- 扩展点（芯片、dtype、Block、模型家族、对话格式、档位）一律是「加一行表 + 一份实现」，清单见 [`extending.md`](extending.md)。
- 同一模块内的文件也不能互相循环引用。
- 以上两条由 `scripts/check_layers.py` 检查，`scripts/dev lint` 会运行它。新增模块（如 P3 的 `hetero/`）要先在脚本里登记它能依赖谁。

---

## 3. 文件生命周期：持久与临时

| 类别 | 位置 | 进 git | 可随时删除 | 内容 |
| :--- | :--- | :---: | :---: | :--- |
| 源码 / 配置 / 文档 | §2 中除下面几行外的所有目录 | ✅ | ❌ | 正式产物 |
| 小型回归基线 | `tools/bench/baselines/*.json` | ✅ | ❌ | 每个基线只保留最新一份，变更要说明理由 |
| 评测历史 | `tools/bench/baselines/eval-history.jsonl` | ✅ | ❌ | 只追加，每行一个模型；`scripts/dev eval --record` 写入，带故障注入的数据不记 |
| 构建产物 | `build/` | ❌ | ✅ | 目标文件、`.metallib`、Cargo target |
| 临时区 | `.scratch/` | ❌ | ✅ | 见下方子目录 |
| 论文 PDF 缓存 | `docs/kb/thesis/raw/` | ❌ | ✅ | 由同步脚本维护 |
| 模型与转换产物 | `$SYDRIX_HOME`（默认 `~/.sydrix/`）：`models/<model-id>/<quant>.sdx`（旁边可放 `card.toml`，改设置或加模型不必重新编译）、`calib/<chip>/<model-id>/`（代价表、ANE 子图）、`hf-cache/`、`cache/`、`tools/<name>/<version>/`（对照工具的源码构建，如 llama.cpp，ADR-006） | ❌（仓库外） | 可以重新生成 | 权重、`.sdx`、校准结果、下载缓存、对照工具 |
| Python 环境 | `tools/.venv/`（`uv.lock` 要进 git） | ❌ | ✅ | `scripts/dev py-sync` 重建 |

`.scratch/` 子目录约定（按需创建，不要在里面再嵌一层乱目录）：

```
.scratch/
├── golden/<model-id>/        # 参考激活 / logits (.npz)
├── bench/<YYYYMMDD>-<topic>/ # 基准原始输出
├── agent/<时间>-<topic>/     # 代理任务的结果和每次对话
├── logs/                     # 运行日志
├── profiles/                 # Instruments / Metal GPU trace 文件
├── experiments/<YYYYMMDD>-<topic>/  # 一次性实验代码和数据
└── notes/                    # 草稿笔记
```

**从临时到持久的晋升规则**：

- 实验结论 → 写进 `docs/kb/decisions/bench-<topic>.md` 或 ADR，只保留结论、方法和关键数据表；原始数据留在 `.scratch/`。
- 实验代码有用 → 整理后放进正式目录（`tools/`、`engine/tests/` 等），并补上测试。不要把 `.scratch/experiments/` 里的代码直接引用到正式代码。
- 草稿笔记 → 有长期价值的，改写成带 frontmatter 的文档放进 `docs/`，否则丢弃。

---

## 4. 命名规范

| 对象 | 规则 | 示例 |
| :--- | :--- | :--- |
| 文档文件 | 英文小写 `kebab-case.md` | `sdx-format.md` |
| ADR | `adr-NNN-<slug>.md`，编号三位递增，不复用 | `adr-002-sdx-weight-format.md` |
| 基准报告 | `bench-<topic>.md` | `bench-qwen3-decode-m2pro.md` |
| 交接记录 | `YYYY-MM-DD-<topic>.md`（日期在前，便于按时间排序） | `2026-12-07-p0-complete.md` |
| C++ 文件 | `snake_case.hpp/.cpp`，头文件用 `.hpp`（C ABI 头用 `.h`） | `state_pool.hpp` |
| C++ 类型 / 函数 / 变量 / 常量 | `PascalCase` / `snake_case` / `snake_case` / `kPascalCase`；成员变量后缀 `_` | `ExecutionPlan`, `build_plan()`, `kMaxLayers`, `pool_` |
| C++ 命名空间 | `sydrix::<module>` | `sydrix::runtime` |
| C ABI 符号 | 前缀 `sdx_`，类型 `sdx_xxx`，枚举值 `SDX_XXX` | `sdx_session_decode`, `SDX_OK` |
| Metal 文件 | `engine/shaders/<category>/<op>.metal` | `gemv/gemv_q4.metal` |
| Metal kernel 函数 | `k_<op>_<dtype>[_<variant>]`，变体优先用 function constants | `k_gemv_q4_k`, `k_embed_q8_0` |
| Rust crate / 模块 | `sydrix-<name>` / `snake_case` | `sydrix-chat` |
| 模型 ID | `<family>-<size>[-<variant>]`，全小写 | `qwen3-0.6b`, `mellum2.1-12b-a2.5b-instruct` |
| 量化标识 | 源自 GGUF 的类型沿用 llama.cpp 名字转小写（ADR-002 Q4）；将来若加自定义仿射格式，用 `<type><bits>g<group>` | `q4_k`, `q6_k`, `q8_0`；`f16` |

---

## 5. 代码规范

### 5.1 C++20（engine/）

- 编译器使用 Apple Clang；开启 `-Wall -Wextra -Wpedantic -Werror`（third_party 除外）。`.clang-format` 基于 LLVM 风格，列宽 100。
- **错误处理**：引擎内部用 `Status` / `Result<T>`；C ABI 边界绝不抛异常，错误转成 `sdx_status` 加 thread-local 错误信息。热路径不使用异常。
- **内存**：
  - 热路径（Decode 循环、采样）**禁止任何堆分配和 `newBuffer`**；所有 buffer 来自 StatePool。调试构建提供分配计数钩子，测试断言每个 token 的分配次数为 0。
  - metal-cpp 对象一律用 `NS::SharedPtr` / RAII 管理，禁止裸 `retain/release`。
  - 跨 CPU/GPU 共享的结构体用 `static_assert` 校验 `sizeof` 和对齐，并在 `engine/shaders/common/` 中维护对应的定义。
- **模型无关**：`engine/` 中禁止出现 `if (arch == "qwen3")` 一类按模型名分支的代码。特殊行为必须成为描述符字段或新 Block。
- 头文件只放声明和必要的内联代码；每个模块对外只暴露一个头文件。
- **Objective-C++（`.mm`）和 Swift 只允许出现在 `engine/src/backends/ane/`**：`.mm` 用 ARC 编译；Swift 只用来桥接没有 C / Objective-C 接口的框架（Core AI），对外是纯 C 函数。其他代码通过纯 C++ 头文件调用它们。
- metal-cpp 的私有实现宏只在 `backends/metal/metal_impl.cpp` 一个翻译单元里定义。
- 不使用 RTTI 做分发；Block 分发用 `kind` 枚举加注册表。

### 5.2 Metal（engine/shaders/）

- 所有 `.metal` 在构建期编译成一个 `sydrix.metallib`，运行期不做源码编译。
- 共享的类型和常量放在 `common/*.h`，CPU 和 GPU 两侧共用同一份定义。
- 每个 kernel 必须在 `engine/tests/` 有对拍测试（与 CPU 参考实现比较，给出容差），并在文件头注释写明：输入输出布局、线程组形状、适用的 M 范围（GEMV / GEMM）。
- 性能相关参数（线程组大小、tile 尺寸）不写死，统一来自模型的调度描述符（[ADR-024](../kb/decisions/adr-024-schedule-descriptor.md)）或 function constants。

### 5.3 Rust（crates/）

- 版本由 `rust-toolchain.toml` 锁定，edition 2024；`cargo fmt` 和 `cargo clippy -- -D warnings` 必须通过。
- `unsafe` 只允许出现在 `sydrix-sys` 和 `sydrix` 两个 crate，每处都要写 `// SAFETY:` 注释。工作区 lint 默认 `unsafe_code = "deny"`，这两个 crate 在 crate 级别显式放开。唯一的例外是 `sydrix-convert/src/source.rs` 的只读 mmap（函数级 `#[allow(unsafe_code)]`，同样要写 `// SAFETY:` 注释）。
- `sydrix-sys` 的 FFI 声明是手写的（不用 bindgen）：Rust 侧靠 `size_of` 测试守护布局，C++ 侧 `sydrix_capi.cpp` 用 `static_assert` 校验同样的结构体大小，`sydrix` crate 运行时调用 `sdx_abi_version()` 检查 ABI 版本。`sydrix-sys/build.rs` 通过 `cmake` crate 构建引擎，所以 `cargo build` 一条命令就能编译 C++ 和 Rust。
- 库代码禁止 `unwrap()` / `expect()`（测试除外）；库用 `thiserror`，二进制用 `anyhow`。
- 所有 FFI 句柄由 RAII 类型包装，`Drop` 时释放。

### 5.4 Python（仅限 tools/）

- 只用于 Golden 参考导出、基准测试和离线校准（ANE 子图），**不进入运行期依赖**。
- 由 `uv` 管理，`tools/pyproject.toml` 锁定版本；用 `ruff` 格式化和检查；纯算法用 `unittest` 测（`test_*.py`，与被测文件同目录），`scripts/dev test` 会跑。输出一律写到 `.scratch/`。

### 5.5 通用

- 注释写「为什么」，不写「做了什么」。引用论文或外部实现时注明出处（arXiv 号或仓库路径 + commit）。
- 代码注释和标识符用英文；文档正文可以用中文。
- TODO 格式：`TODO(<phase>): 说明`，如 `TODO(P2): fuse rope into kv write`。

---

## 6. 文档规范

| 文档类型 | 位置 | 何时写 |
| :--- | :--- | :--- |
| 开发治理（计划、规范） | `docs/dev/` | 计划变更时更新，`updated` 字段要同步 |
| 会话交接 | `docs/dev/handoffs/YYYY-MM-DD-<topic>.md` | 一个阶段完成、或长会话结束换人/换会话时；写成当时的快照，之后不改，有新进展就写新的一份 |
| 接口 / 格式规范 | `docs/specs/` | 接口落地前定稿；改接口必须同一次提交改规范 |
| 架构决策 | `docs/kb/decisions/adr-NNN-*.md` | 做出影响多个模块的、或难以回退的决定时 |
| 基准报告 | `docs/kb/decisions/bench-*.md` | 每个阶段的退出验收、每次重要优化前后 |
| 论文笔记 | `docs/kb/thesis/notes/` | 依据某篇论文做设计之前 |
| Drive 镜像 | `docs/kb/docs/` | 只由同步流程写入，**禁止手改** |

- 所有 `docs/` 下的 Markdown 都要有 YAML frontmatter。`docs/kb/` 按 `AGENTS.md` §5；`docs/dev/` 和 `docs/specs/` 至少包含 `title`、`slug`、`source: "local"`、`status`（`draft`/`accepted`/`superseded`）、`updated`、`tags`、`summary`。
- 新增或修改文档后，在 `docs/kb/INDEX.md` 的对应表格登记。
- ADR 模板：背景 → 决策 → 备选方案 → 后果 → 关联（计划章节、论文、基准）。被替代的 ADR 不删除，状态改为 `superseded` 并链接到新 ADR。
- 基准报告必须写明：机器（型号、GPU 核数、macOS 版本）、档位、commit、模型和量化、对比对象的版本、重复次数、原始数据所在的 `.scratch/` 路径。

---

## 7. 测试与基准

| 层级 | 内容 | 位置 | 何时运行 |
| :--- | :--- | :--- | :--- |
| Kernel 单测 | 每个 kernel 与 CPU 参考实现对拍 | `engine/tests/` | 每次提交 |
| 引擎单测 | 格式解析、StatePool、零分配断言、描述符校验 | `engine/tests/` | 每次提交 |
| Rust 单测 | 模板、工具调用解析、token mask、协议序列化 | 各 crate 内 `#[cfg(test)]` / `tests/` | 每次提交 |
| 模型冒烟 | 固定问题（英文事实、中文事实、代码补全、聊天问答）贪心解码，检查答案 | `crates/sydrix-server/src/smoke.rs`；`sydrix smoke --all`，`cargo test` 也会跑 | **每个**新模型 / 尺寸 / 量化文件，以及每次提交 |
| 模型 Golden 对拍 | 逐层激活和 logits 与 HF transformers 对齐；只在新架构 / 新 Block / 新量化类型第一次出现时新增用例，用最小模型或截断层数的模型（[ADR-003](../kb/decisions/adr-003-validation-tiers.md)） | `tests/golden/`（数据在 `.scratch/golden/`） | 改 kernel / Block / 转换器时，以及阶段验收时 |
| 端到端 | 服务端 + pi 风格多轮请求回放（含工具调用、流式、前缀复用） | `crates/*/tests/`（如 `crates/sydrix/tests/engine_e2e.rs`） | 改前端或 C ABI 时，以及阶段验收时 |
| 推理效率 | 校准后的引擎跑整段真实对话（`scenarios.json`），看总时间、损失排序和回答内容 | `tools/eval/`，`scripts/dev eval` | 性能相关改动、阶段验收时 |
| 模型能力 | 22 道代理任务：写代码、修 bug、加功能、查问题、动手执行、按说明书做；隐藏检查只看留下的文件 | `tools/eval/agent_tasks/`，`scripts/dev agent` | 选模型、改聊天格式或工具调用之后 |
| 真的 pi | 装好的 pi 用 `configs/pi/` 的配置接一个按需加载的服务：其中 14 道代理任务，加一段放不进上下文、必须压缩的长对话；数 pi 读不懂的调用和漏进回答的标记 | `tools/eval/pi_eval.py`，`scripts/dev pi` | 接入模型、改聊天格式或 `configs/pi/`、升级 pi 之后 |
| 性能回归 | tg128 / pp512 与 `tools/bench/baselines/` 比较，退化 > 5% 报警；只用来发现退化 | `tools/bench/` | 性能相关改动、阶段验收时 |

- **推理效率只看校准后的真实推理结果**：除了算子的基础单元测试，框架快不快一律由校准后的引擎跑完整段对话来判断。单个 kernel、单个提示词长度或 tok/s 只用来解释原因，不作结论。评测摘要写着「These times do not stand for the calibrated framework」时，这次的时间不能引用（[ADR-013 ⑨](../kb/decisions/adr-013-evaluation-v2.md)）。
- 质量主要看回答的意思和任务是否完成；与纯 GPU 的数值相似度只供参考，不单独作为门槛。
- 默认容差（P1 校准后写入 ADR）：f16 逐层余弦相似度 ≥ 0.999；kernel 对拍 f16 最大相对误差 ≤ 1e-2，f32 ≤ 1e-4。
- 测试不依赖网络。需要模型权重的测试在 `$SYDRIX_HOME` 没有对应模型时自动跳过，并给出明确提示。
- 引擎测试的汇总行会给出跳过的数量。在有 GPU 的机器上加 `SYDRIX_REQUIRE_GPU=1`，因为缺 GPU 或 metallib 而跳过的用例会算作失败；缺模型文件仍然只算跳过。
- 比较浮点结果用 `engine/tests/support/compare.hpp`，不要手写 `std::max(diff, fabs(...))`：后者遇到 NaN 会当作没有误差。
- C++ 测试使用自带的极简测试框架（`engine/tests/test_harness.hpp`），不依赖外部下载；要换成 GoogleTest 等框架需要写 ADR。
- 统一入口是 `scripts/dev`。常用命令：`build`、`test`、`fmt`、`lint`、`roofline`、`clean`；全部命令和用法运行 `scripts/dev help` 查看。

---

## 8. 版本管理

- 仓库已是 git 仓库，默认分支为 `main`。
- 分支：`main` 始终可构建、测试通过；功能分支命名为 `<type>/<short-topic>`，如 `feat/gemv-q4`、`perf/fused-rmsnorm`。
- 提交信息用 Conventional Commits：`feat(engine): ...`、`fix(chat): ...`、`perf(shaders): ...`、`docs(kb): ...`、`chore: ...`。scope 取顶层模块名。
- 一次提交只做一件事；改接口必须连同 `docs/specs/` 一起改；性能提交要在说明里附上前后数据。
- `.gitignore` 必须覆盖：`build/`、`.scratch/`、模型和权重扩展名（`*.sdx`、`*.gguf`、`*.safetensors`、`*.bin`、`*.npz`）、Python 虚拟环境和缓存、`*.trace`。

---

## 9. AI agent 行为约束

1. 动手前先读 `AGENTS.md` → `docs/kb/INDEX.md` → 本规范；涉及阶段目标时读 `development-plan.md`。
2. **临时产物只写 `.scratch/` 或 agent 自己的会话临时目录**。禁止在根目录或源码目录生成 `test.cpp`、`tmp.py`、`notes.md`、`output.txt`、`*_backup.*`、`*_old.*`、`*_v2.*` 这类文件。
3. 不擅自新增顶层目录；需要新目录时，先修改本规范 §2 并在说明中写明理由。
4. 实验结论要按 §3 的晋升规则写进文档，不要只留在对话里。
5. 不修改 `docs/kb/docs/`（Drive 镜像）和 `third_party/`。
6. **Claude 的 subagent 一律使用 Haiku 模型**（调用时显式传 `model: "haiku"`；`.claude/settings.json` 也把 `CLAUDE_CODE_SUBAGENT_MODEL` 默认设为 haiku）。**思考强度不设上限**，不要为了省成本调低 effort。细则见 `CLAUDE.md`。
7. 结束一项工作前自查：`git status` 里没有未归类的新文件；新文档已在 `INDEX.md` 登记；接口改动已同步到 `docs/specs/`。
