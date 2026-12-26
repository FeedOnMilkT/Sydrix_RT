<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/brand/lu-step/logo-dark.svg">
  <img src="docs/brand/lu-step/logo-light.svg" alt="Sydrix_RT" width="280">
</picture>

# Sydrix_RT

在 Apple Silicon（首个调优机型 M2 Pro 16 GB）上自研的本地 LLM 推理引擎：C++20 + metal-cpp 后端、Rust 前端、CPU/GPU/ANE 异构执行，供 [pi](https://github.com/earendil-works/pi) coding agent 通过 OpenAI 兼容接口调用。

- 开发计划：[`docs/dev/development-plan.md`](docs/dev/development-plan.md)
- 开发规范（目录、临时与持久文件、代码与文档规范）：[`docs/dev/development-conventions.md`](docs/dev/development-conventions.md)
- 接入自己的模型：[`docs/skills/onboard-model`](docs/skills/onboard-model/SKILL.md)（给 AI agent 的 skill，人也可以照着做）
- 扩展与移植（换一台 Mac、加内核、加新架构）：[`docs/dev/extending.md`](docs/dev/extending.md)
- 知识库入口：[`docs/kb/INDEX.md`](docs/kb/INDEX.md)
- AI agent 规则：[`AGENTS.md`](AGENTS.md)

## 环境要求

- macOS 14+（Apple Silicon）、Xcode，并安装 Metal Toolchain（`xcodebuild -downloadComponent MetalToolchain`）
- CMake ≥ 3.28、Rust（版本由 `rust-toolchain.toml` 锁定）、[uv](https://docs.astral.sh/uv/)（Python 离线工具）

## 常用命令

```bash
scripts/dev build      # 编译 C++ 引擎 + metallib + Rust 工作区
scripts/dev test       # 引擎测试（ctest）+ Rust 测试（含 Rust 写 / C++ 读 .sdx 的跨语言测试）
scripts/dev info       # 检测本机 CPU / GPU / ANE
scripts/dev lint       # clippy、ruff、引擎模块分层检查
scripts/dev bench ..   # 与 llama.cpp 对照；--check 查回归
scripts/dev eval ..    # 整段对话的速度，以及时间花在了哪里
scripts/dev tasks ..   # 同一组任务题问任何 OpenAI 兼容服务，可与 llama.cpp 对照
scripts/dev agent ..   # 22 道代理任务：模型能力
scripts/dev pi ..      # 用真的 pi 跑任务和一段会触发压缩的长对话，查工具调用的格式
scripts/dev tune-gpu <.sdx>      # 先量出这个模型在本机 GPU 上怎样跑最快
scripts/dev ane-calibrate <模型>  # 再找出最快的 GPU / ANE 分工
scripts/dev py-sync    # 用 uv 建立 tools/.venv（torch、transformers、coremltools）
scripts/dev help
```

`sydrix check <模型或 GGUF>` 说明一个模型能不能跑、还差什么；`sydrix serve` 启动服务，按请求里的模型名加载，空闲后释放。

## 支持的模型

| 模型 | 架构 |
| :--- | :--- |
| Mellum2.1-12B-A2.5B | MoE，滑动窗口注意力 |
| Ling-3.0-tiny | MoE，线性注意力（KDA）+ MLA |
| Qwen3.5-4B | gated delta net + 注意力 |
| Nemotron-3-Nano-4B | Mamba-2 + 注意力 |
| Qwen3 0.6B / 1.7B / 4B | 稠密，普通注意力 |

当前阶段：P0–P7 已完成，见[开发计划](docs/dev/development-plan.md)。目前只在 M2 Pro 上实机验证过。
