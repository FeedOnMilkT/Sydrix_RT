---
name: quick-start
description: Deploy Sydrix_RT, the local LLM inference engine for Apple Silicon, or set it up for development. Installs or builds it, gets and converts a first model, checks it, calibrates GPU and Neural Engine, serves it over the OpenAI-compatible API, connects an agent such as pi, and explains the build, test and speed-check loop. Use it whenever someone wants to install, build, run, deploy, serve, calibrate, update or start hacking on Sydrix_RT, or asks why it does not start (memory, metallib, Metal Toolchain). 部署或开发 Sydrix_RT：安装、编译、下载并转换模型、校准、启动服务、接入代理、搭建开发环境。用户说「怎么装」「跑起来」「部署」「启动服务」「校准」「搭开发环境」时使用。To add a model that is not supported yet, use onboard-model.
---

# Quick start: deploy or develop

Answer in the user's language. Run commands from the root of the repository. Find out first which of the two the user wants: **deploy** (sections 1 to 5) or **develop** (sections 1 and 6).

## Keep these rules

1. **One heavy GPU job at a time.** Two models at once can freeze a 16 GB Mac. Before you start one, look at `scripts/dev gpu-status`; `llama-server` and similar programs count too. Never run calibration, benchmarks or tests next to each other.
2. **A refusal for memory is an answer.** Ask the user to close large programs, or choose a smaller model. Do not look for a way around the check, and do not lower `min_headroom_mib` on your own.
3. **Ask before you download.** Say what, from where, and how large; a model is 3 to 8 GB, and `py-sync` a few GB. If a download needs an account, the user signs in.
4. **Stop only what you started**, for example the `sydrix serve` of your own test.
5. **Read what the model says.** A server that answers `200` with nonsense does not work.

## 1. Look at the machine

```bash
uname -m; sw_vers -productVersion; sysctl -n hw.memsize machdep.cpu.brand_string
xcrun -sdk macosx metal --version; cmake --version; cargo --version; uv --version
df -h ~ | tail -1; ls ~/.sydrix/models 2>/dev/null
```

| Missing | Do |
| :--- | :--- |
| not `arm64`, or macOS below 14 | stop: not supported |
| `metal` | Xcode, then `xcodebuild -downloadComponent MetalToolchain` |
| CMake ≥ 3.28, Rust, uv | let the user choose how to install them; the version of Rust comes from `rust-toolchain.toml` |

Only an M2 Pro with 16 GB has been measured. On any other chip say so: it should run, with speeds nobody has checked.

## 2. Build

```bash
cargo build --release -p sydrix-cli
build/cargo/release/sydrix selftest
```

The rest of this file writes `sydrix` for `build/cargo/release/sydrix`. A user who does not want to build can use the package of a release, if it has one; that gives everything here except calibration.

## 3. A first model

With 16 GB suggest `qwen3.5-4b`: it fits next to other programs. Mellum takes nearly the whole machine. The repositories of every supported model are in the [guide](../../guide/quick-start.md#2-get-a-model).

```bash
export HF_HUB_CACHE="$HOME/.sydrix/hf-cache"
uvx --from huggingface_hub hf download unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-Q4_K_M.gguf
uvx --from huggingface_hub hf download Qwen/Qwen3.5-4B --include '*.json' --include '*.jinja' --include '*.txt'
sydrix convert unsloth/Qwen3.5-4B-GGUF --gguf Qwen3.5-4B-Q4_K_M.gguf --model-id qwen3.5-4b --tokenizer-from Qwen/Qwen3.5-4B
sydrix check qwen3.5-4b
sydrix run qwen3.5-4b --no-think -p "In one sentence: why is the sky blue?"
sydrix smoke qwen3.5-4b
```

Go on when `check` has no `FAIL`, the answer makes sense, and `smoke` passes. `todo calibration` is the next step.

## 4. Calibrate

A few minutes per model. Ask the user to leave the Mac alone meanwhile: other work spoils the measurement.

```bash
scripts/dev py-sync
scripts/dev tune-gpu ~/.sydrix/models/qwen3.5-4b/q4_k_m.sdx   # first
scripts/dev ane-calibrate qwen3.5-4b                          # then
```

`ane-calibrate` may find that the GPU alone is as fast and install nothing. That is a result, not a failure. If it reports too little memory, close programs and repeat it.

## 5. Serve

```bash
sydrix serve
curl -s http://127.0.0.1:8765/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3.5-4b", "messages": [{"role": "user", "content": "What is 17 * 23?"}]}'
```

Expect 391. Without a model name on the command line the server loads what a request asks for and frees it after five minutes. It has no authentication, so leave it on `127.0.0.1`. For a Mac that is used for other work at the same time, suggest `--profile companion`.

To connect **pi**, merge the entries of `configs/pi/models.json` and `configs/pi/settings.json` into `~/.pi/agent/`. Show the user the change first, and never replace those files as a whole. Starting at login, all options and troubleshooting are in [Serving](../../guide/serving.md); model cards and memory limits in [Configuration](../../guide/configuration.md).

Finish by telling the user: the model and its file, what `sydrix mem <model>` says it takes, whether it is calibrated and whether the Neural Engine takes part, how to start and stop the server, and what you did not check.

## 6. Develop

```bash
scripts/dev py-sync
scripts/dev build
scripts/dev test
scripts/dev lint
```

Tests that need a model that is not installed are skipped. Say how many were.

| Where | What |
| :--- | :--- |
| `engine/` | the C++20 engine; `src/runtime` plans and runs, `src/blocks` holds the layers, `src/backends` Metal and Core ML, `shaders/` the kernels |
| `engine/include/sydrix/sydrix.h` | the C ABI, the only boundary between the languages |
| `crates/` | the Rust front end: converter, chat formats, server, command line |
| `tools/` | calibration, evaluation, benchmarks (Python) |
| `configs/` | model cards and the configuration for pi |

Read [the conventions](../../dev/development-conventions.md) before you create a file, and [Extending](../../dev/extending.md) for the one place to edit per kind of extension. Three things that surprise people:

- **The engine knows no model by name.** Whatever is special about one becomes a field of the architecture descriptor or a new Block.
- **`engine/tests/commands/*.txt` record the GPU commands of every kind of model.** If they change and you did not mean to change GPU work, something is wrong. `SYDRIX_UPDATE_COMMANDS=1` accepts a change that you did mean.
- **Passing tests say nothing about speed.** After a change of shared engine code run `scripts/dev guard`; it times every installed model against the baseline of the chip. `scripts/dev eval --ab <commit>` compares two versions pair by pair.

Temporary files go to `.scratch/`. To make a package for a release, run `scripts/dev package`.
