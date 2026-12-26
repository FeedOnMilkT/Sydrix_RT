<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/lu-step/logo-dark.svg">
    <img src="docs/brand/lu-step/logo-light.svg" alt="Sydrix_RT" width="300">
  </picture>
</p>

<p align="center"><b>A local LLM inference engine built for Apple Silicon.</b></p>

<p align="center">
  English · <a href="README.zh-CN.md">简体中文</a><br>
  <a href="docs/guide/quick-start.md">Quick start</a> ·
  <a href="docs/guide/serving.md">Serving</a> ·
  <a href="docs/guide/configuration.md">Configuration</a> ·
  <a href="docs/dev/extending.md">Extending</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

> **Beta.** Written for and measured on one machine: an M2 Pro with 16 GB. See [Limitations](#limitations).

Sydrix_RT runs quantized language models on the GPU and the Neural Engine of a Mac at the same time. The engine is C++20 with its own Metal kernels, the front end is Rust, and coding agents such as [pi](https://github.com/earendil-works/pi) talk to it through an OpenAI-compatible API.

https://github.com/user-attachments/assets/6317b7a0-7157-4791-a247-272bf269c09a

<sub>Qwen3.5-4B (Q4_K_M, thinking off) fixes a failing test in pi, all on an M2 Pro with 16 GB. Real time: 24 seconds from the prompt to the answer, 10 replies at 51–55 tokens per second.</sub>

## At a glance

- **Calibrated once per Mac.** Two commands measure how each model runs fastest on your chip and write the answer to a small JSON file. The engine reads it at load time and guesses nothing at run time.
- **The fastest split of GPU and Neural Engine.** The calibration tries real splits of the prefill, times whole conversations, and installs one only if it beats the GPU alone.
- **Memory under control.** Every byte is booked before it is allocated, models that do not fit are refused, and a watchdog backs off before macOS starts to freeze.
- **Models are configuration.** The architecture is data in the model file, and sampling, context and memory limits are a short TOML card. The engine has no code for any model by name.
- **Faster than llama.cpp here.** 1.3–1.8× in generation and 1.0–2.5× in prompt processing, on the same quantized files.

### Compared with llama.cpp

How many times as fast as llama.cpp, and below it the tokens per second of Sydrix_RT / llama.cpp. Both on the GPU alone, from the same Q4_K_M file.

| Model | Prompt, 512 tokens | Prompt, 2048 tokens | Generation |
| :--- | ---: | ---: | ---: |
| **Ling-3.0-tiny** (MoE) | **1.31×**<br><sub>1800 / 1370</sub> | **2.11×**<br><sub>2674 / 1270</sub> | **1.79×**<br><sub>154.0 / 86.3</sub> |
| **Mellum2.1-12B-A2.5B** (MoE) | **1.30×**<br><sub>1001 / 770</sub> | **1.63×**<br><sub>1174 / 720</sub> | **1.43×**<br><sub>90.0 / 62.8</sub> |
| **Nemotron-3-Nano-4B** | **1.65×**<br><sub>603 / 364</sub> | **2.52×**<br><sub>913 / 362</sub> | **1.72×**<br><sub>59.4 / 34.6</sub> |
| **Qwen3.5-4B** | **1.50×**<br><sub>706 / 472</sub> | **1.97×**<br><sub>914 / 464</sub> | **1.29×**<br><sub>56.0 / 43.3</sub> |

<sub>M2 Pro (16-core GPU, 16 GB), macOS 27, measured on 24 and 25 December 2026 with `scripts/dev bench` against llama.cpp b13151 (`-ngl 99 -fa 1`). Generation is 128 tokens from an empty context. These are peak rates of single tests, not of whole conversations. For very short prompts the lead can vanish: 64 tokens on Qwen3.5-4B run at 1.02×. The older dense Qwen3 models generate 1.11–1.23× as fast, but process 512-token prompts at 0.92–0.93×.</sub>

### What the Neural Engine adds

Seconds for a whole conversation, prompts and answers together, lower is better.

| Conversation | Qwen3.5-4B, GPU alone | GPU + Neural Engine | Mellum2.1 Thinking, GPU alone | GPU + Neural Engine |
| :--- | ---: | ---: | ---: | ---: |
| Coding agent, 8 turns | 15.4 | **13.3** | 9.8 | **8.7** |
| Long context, up to 8K tokens | 25.4 | **20.1** | 16.4 | **13.4** |
| Chat, short questions and long answers | 12.2 | 12.2 | 7.4 | 7.4 |

<sub>Same machine, 26 December 2026, both calibrated: medians of 4 pairs of runs for Qwen3.5-4B and 6 for Mellum (`scripts/dev eval --ab 'probe:--ane-bits 0'`). The Neural Engine takes part in reading prompts, so chats with short questions gain nothing. In 4 more pairs the GPU-only run of Mellum had no memory left for two of the conversations; they are not counted.</sub>

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img src="docs/assets/architecture-light.svg" alt="Clients talk to a Rust front end; a C ABI separates it from the C++ engine, which plans the work, keeps the books on memory, and drives GPU, Neural Engine and CPU on shared memory. Offline tools convert models and calibrate them." width="100%">
</picture>

Generation runs on the GPU: it alone can use nearly all of the memory bandwidth, which is what limits generation. Prompts are limited by arithmetic, so there the Neural Engine takes a share of the large matrix products. Both read the same unified memory, and there is only one copy of the weights on disk and in memory.

## Quick start

You need an Apple Silicon Mac with macOS 14 or later, Xcode, CMake ≥ 3.28, [Rust](https://rustup.rs) and [uv](https://docs.astral.sh/uv/).

```bash
xcodebuild -downloadComponent MetalToolchain
git clone https://github.com/FeedOnMilkT/Sydrix_RT.git && cd Sydrix_RT
cargo build --release -p sydrix-cli
```

Get a model and convert it. Conversion keeps every quantized weight bit for bit.

```bash
export PATH="$PWD/build/cargo/release:$PATH"
export HF_HUB_CACHE="$HOME/.sydrix/hf-cache"
uvx --from huggingface_hub hf download \
  unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-Q4_K_M.gguf
uvx --from huggingface_hub hf download Qwen/Qwen3.5-4B \
  --include '*.json' --include '*.jinja' --include '*.txt'
sydrix convert unsloth/Qwen3.5-4B-GGUF \
  --gguf Qwen3.5-4B-Q4_K_M.gguf \
  --model-id qwen3.5-4b --tokenizer-from Qwen/Qwen3.5-4B
sydrix run qwen3.5-4b
```

Then calibrate it for your Mac, and serve it:

```bash
scripts/dev py-sync
scripts/dev tune-gpu ~/.sydrix/models/qwen3.5-4b/q4_k_m.sdx
scripts/dev ane-calibrate qwen3.5-4b
sydrix serve    # http://127.0.0.1:8765/v1
```

The [quick start guide](docs/guide/quick-start.md) explains each step. There is also a [skill for coding agents](docs/skills/quick-start/SKILL.md) that does it with you.

**Prebuilt package.** Every [release](https://github.com/FeedOnMilkT/Sydrix_RT/releases) may carry a `sydrix-…-macos-arm64.tar.gz` with the program and its kernels, so that running and converting models needs neither Xcode nor Rust. Calibration needs the source.

## Supported models

| Model | What is special about it | Runs in 16 GB |
| :--- | :--- | :--- |
| Qwen3.5-4B | gated delta net + attention | next to everyday programs |
| Nemotron-3-Nano-4B | Mamba-2 + attention | next to everyday programs |
| Ling-3.0-tiny | mixture of experts, linear attention + latent attention | with little else open |
| Mellum2.1-12B-A2.5B, instruct and thinking | mixture of experts, sliding-window attention | takes nearly all of it |
| Qwen3 0.6B / 1.7B / 4B | dense, plain attention | next to everyday programs |

Input is GGUF that is already quantized, with tensors in Q8_0, Q6_K, Q5_K, Q5_0 or Q4_K, which covers files such as Q4_K_M and Q8_0. `sydrix check` tells you whether another model can run and what it still needs; the [onboarding skill](docs/skills/onboard-model/SKILL.md) walks through adding one.

## Features in detail

**Scheduling**
- A [schedule descriptor](docs/specs/schedule.md) per model, quantization and chip holds the shape of every GPU dispatch and the Neural Engine's share.
- The Neural Engine gets its weights at run time as int8, so its graphs are a few KB and serve every layer. It never needs a second copy of the model.
- Two halves of a prompt chunk take turns on the two units, so that neither waits for the other.
- If a graph fails or its result is not finite, the GPU computes that pass again and carries on alone.

**Memory**
- One ledger for weights, state, activations and what the system locks for the Neural Engine. `sydrix mem` shows an estimate before anything is loaded.
- Only one heavy GPU job at a time on the machine, across processes.
- Under pressure the engine first stops growing, then slows down, then frees memory; the server answers `503` with `Retry-After` instead of hanging.
- `--profile companion` limits GPU time and memory for use next to other work; `dedicated` takes what it can.

**Serving**
- Chat completions with streaming, tool calls and reasoning. Tool calls are checked while they are generated, so that they keep to the format and the parameters that the client declared.
- One server for all installed models: it loads what a request names, and frees it after five idle minutes.
- Prefix reuse between requests, and optionally conversations kept on disk across restarts.

**Checking itself**
- Every kernel is compared with a plain CPU reference, and models with Hugging Face `transformers`.
- Speed is judged by whole conversations: `scripts/dev eval` explains where the seconds went, `scripts/dev guard` refuses changes that make a model slower.

## Limitations

- **Optimised for the M2 Pro only.** That is the one machine it was measured on. Other Apple Silicon Macs should run it with default settings, and calibration adapts it to them, but nobody has verified that yet.
- **Newer hardware is not used.** There are no kernels for the neural accelerators in the GPU of the M5, for example.
- **One model, one conversation at a time.** There is no batching for many users.
- **The models above only.** A new architecture needs a converter and perhaps new kernels. Float models are not converted.
- **No authentication.** The server listens on `127.0.0.1`; do not expose it to a network as it is.
- **Text only**, and macOS only: no images, no iPhone or iPad.
- **Beta.** File formats and the C ABI may still change. After an update, a model may have to be converted or calibrated again.

## To do

- [ ] Compare the speed with [BaseRT](https://github.com/basecompute/baseRT) on the same Mac and the same models, and tune what is behind
- [ ] Calibrate the split again for the newest GPU parameters
- [ ] Verify and tune on other chips (M1 to M5, Pro, Max)
- [ ] Kernels for the GPU neural accelerators of newer chips
- [ ] Shorten the 6–9 seconds that switching to a large model takes
- [ ] Find out why Nemotron's graphs lock about 900 MiB more than expected
- [ ] More models

## Documentation

- [Quick start](docs/guide/quick-start.md): from a fresh Mac to a calibrated model
- [Serving](docs/guide/serving.md): the server, its API, use with agents, troubleshooting
- [Configuration](docs/guide/configuration.md): model cards, profiles, memory, environment variables, files
- [Extending](docs/dev/extending.md) (Chinese): where to add a chip, a kernel, an architecture or a chat format
- [Specifications](docs/specs/) (Chinese): `.sdx` files, architecture descriptors, schedules, Neural Engine graphs, the C ABI
- [Development conventions](docs/dev/development-conventions.md) (Chinese): layout, code style, tests

Skills for coding agents: [quick start](docs/skills/quick-start/SKILL.md) and [adding a model](docs/skills/onboard-model/SKILL.md).

## License

[Apache-2.0](LICENSE). Third-party code is listed in [`third_party/`](third_party/README.md); models have licenses of their own.
