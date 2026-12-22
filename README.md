# Sydrix_RT

在 Apple Silicon（首个调优机型 M2 Pro 16 GB）上自研的本地 LLM 推理引擎：C++20 + metal-cpp 后端、Rust 前端、CPU/GPU/ANE 异构执行，供 [pi](https://github.com/earendil-works/pi) coding agent 通过 OpenAI 兼容接口调用。

- 开发计划：[`docs/dev/development-plan.md`](docs/dev/development-plan.md)
- 开发规范（目录、临时与持久文件、代码与文档规范）：[`docs/dev/development-conventions.md`](docs/dev/development-conventions.md)
- 扩展与移植（换一台 Mac、加内核、加模型）：[`docs/dev/extending.md`](docs/dev/extending.md)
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
scripts/dev tune-gpu ..  # 实测本机 GPU 的内核参数
scripts/dev py-sync    # 用 uv 建立 tools/.venv（torch、transformers、coremltools）
scripts/dev ane-probe  # Core ML / Neural Engine 冒烟测试与计时
scripts/dev help
```

当前阶段：**P0–P2 已完成**（量化 Qwen3 在 GPU 上推理、防卡死机制），下一步是 P3（ANE 与异构放置）。目前只在 M2 Pro 上实机验证过。
