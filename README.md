# Sydrix_RT

在 Apple Silicon（目标机型 M2 Pro 16 GB）上自研的本地 LLM 推理引擎：C++20 + metal-cpp 后端、Rust 前端、CPU/GPU/ANE 异构执行，供 [pi](https://github.com/earendil-works/pi) coding agent 通过 OpenAI 兼容接口调用。

- 开发计划：[`docs/dev/development-plan.md`](docs/dev/development-plan.md)
- 开发规范（目录、临时与持久文件、代码与文档规范）：[`docs/dev/development-conventions.md`](docs/dev/development-conventions.md)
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
scripts/dev py-sync    # 用 uv 建立 tools/.venv（torch、transformers、coremltools）
scripts/dev ane-probe  # Core ML / Neural Engine 冒烟测试与计时
scripts/dev help
```

当前阶段：**P0 工程基建**。
