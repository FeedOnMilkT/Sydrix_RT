---
title: "Quick start"
slug: "quick-start"
source: "local"
status: "accepted"
updated: "2026-12-31"
tags: [guide, install, build, convert, calibration]
summary: "From a fresh Apple Silicon Mac to a converted, checked and calibrated model that answers in the terminal and over HTTP."
---

# Quick start

English · [简体中文](quick-start.zh-CN.md)

This takes you from a fresh Mac to a calibrated model. The example is Qwen3.5-4B, which leaves room for everyday programs on a 16 GB machine.

## 1. Install

### From source

| You need | Why |
| :--- | :--- |
| Apple Silicon Mac, macOS 14 or later | Metal 3.1 and Core ML |
| Xcode and its Metal Toolchain | compiles the GPU kernels |
| CMake ≥ 3.28 | builds the engine |
| [Rust](https://rustup.rs) | builds the front end; the version is pinned in `rust-toolchain.toml` |
| [uv](https://docs.astral.sh/uv/) | runs the Python tools for calibration |

```bash
xcodebuild -downloadComponent MetalToolchain
git clone https://github.com/FeedOnMilkT/Sydrix_RT.git && cd Sydrix_RT
cargo build --release -p sydrix-cli
export PATH="$PWD/build/cargo/release:$PATH"
sydrix selftest
```

`sydrix selftest` runs one kernel on the GPU. `sydrix info` lists the compute units that were found.

### Prebuilt package

If a [release](https://github.com/FeedOnMilkT/Sydrix_RT/releases) has a `sydrix-…-macos-arm64.tar.gz`, you can use it to convert and run models without Xcode and Rust:

```bash
gh release download --repo FeedOnMilkT/Sydrix_RT --pattern '*macos-arm64*'
shasum -a 256 -c sydrix-*-macos-arm64.tar.gz.sha256
tar -xzf sydrix-*-macos-arm64.tar.gz
```

Keep `sydrix` and `sydrix.metallib` in the same folder; a symbolic link to `sydrix` from a folder in your `PATH` works. The program is not notarized by Apple, so macOS blocks it if a browser downloaded it. Calibration (step 4) needs the source.

## 2. Get a model

Sydrix_RT converts GGUF files that are **already quantized**. GGUF repositories rarely contain `tokenizer.json`, so the tokenizer comes from the original model:

```bash
export HF_HUB_CACHE="$HOME/.sydrix/hf-cache"
uvx --from huggingface_hub hf download unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-Q4_K_M.gguf
uvx --from huggingface_hub hf download Qwen/Qwen3.5-4B --include '*.json' --include '*.jinja' --include '*.txt'
sydrix convert unsloth/Qwen3.5-4B-GGUF --gguf Qwen3.5-4B-Q4_K_M.gguf \
  --model-id qwen3.5-4b --tokenizer-from Qwen/Qwen3.5-4B
```

The result is `~/.sydrix/models/qwen3.5-4b/q4_k_m.sdx`. After that, the GGUF file is no longer needed.

| Model id | GGUF repository | Tokenizer from |
| :--- | :--- | :--- |
| `qwen3.5-4b` | `unsloth/Qwen3.5-4B-GGUF` | `Qwen/Qwen3.5-4B` |
| `nemotron-3-nano-4b` | `nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF` | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` |
| `ling-3.0-tiny` | `inclusionAI/Ling-3.0-tiny-GGUF` | `inclusionAI/Ling-3.0-tiny` |
| `mellum2.1-12b-instruct` | `JetBrains/Mellum2.1-12B-A2.5B-Instruct-GGUF` | `JetBrains/Mellum2.1-12B-A2.5B-Instruct-MTP` |
| `mellum2.1-12b-thinking` | `JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF` | `JetBrains/Mellum2.1-12B-A2.5B-Thinking-MTP` |

For any other model, ask first: `sydrix check <file.gguf> --tokenizer-from <repository>` says whether it can run, how much memory it takes, and what is missing.

### With the MTP block, for `--drafts` (optional)

`sydrix serve … --drafts` ([serving.md](serving.md)) guesses tokens that the conversation contains already. Qwen3.5 was also trained with a block that predicts its next tokens (multi-token prediction, MTP), which guesses new text as well, but most GGUF files leave it out. `sydrix add-mtp` takes the block, and nothing else, from a file that has it:

```bash
uvx --from huggingface_hub hf download unsloth/Qwen3.5-4B-MTP-GGUF Qwen3.5-4B-Q4_K_M.gguf --local-dir /tmp/qwen-mtp
sydrix add-mtp qwen3.5-4b --gguf /tmp/qwen-mtp/Qwen3.5-4B-Q4_K_M.gguf
```

This writes `~/.sydrix/models/qwen3.5-4b/q4_k_m_mtp.sdx`, which is used by default from then on. The model itself is copied byte for byte, so its answers stay the same and an existing calibration goes with it. The block adds 81 MB, which are loaded only with `--drafts`. After that, neither the GGUF file nor `q4_k_m.sdx` is needed.

### Smaller than the makers' file, with a loss (optional)

Conversion keeps every tensor as it was. If a model is a little too large for your Mac, `sydrix requantize` writes a second file in which the tensors you name are quantized again; every other tensor is copied byte for byte. **This loses precision**, perhaps where the makers wanted more of it (llama.cpp gives some layers more bits on purpose): the new tensors are not what they shipped, so see what the model answers (`sydrix smoke`) before you rely on it. Only `q8_0` to `q5_0` exists.

```bash
sydrix requantize mellum2.1-12b-thinking --quant q4_k_m --tensors 'layers.*.ffn.experts.down' \
  --from q8_0 --to q5_0 --as q4_k_m_d5 --dry-run
```

`--dry-run` writes nothing: it lists the tensors that would change, the size of the new file and whether the disk has room. Run it again without `--dry-run` to write `<model>/q4_k_m_d5.sdx` next to the old file (use `--out <path>.sdx` for another place; tokenizer files are copied along). It prints the relative RMS error of every tensor against the values it came from, next to that of llama.cpp's rule, which it never does worse than. A `*` in the pattern stands for one part of a name between dots, so the pattern above does not reach `mtp.0.ffn.experts.down`. Tensors that match but are not `--from` stay as they are. The old file is not touched, an existing file is never overwritten, the new one appears under its name only when it is complete, and the disk needs the size of the new file plus 2 GiB. It reads one tensor at a time, so it takes a few hundred MB of memory whatever the size of the file, and half of the cores.

For `mellum2.1-12b-thinking` this very command is what its model card expects: once `q4_k_m_d5.sdx` is there it is used by default and takes 0.60 GiB less memory, and until then the makers' file is. Against that file it solved as many of our test tasks and answered Chinese questions of fact a little less often right, though not by more than chance explains; `--quant q4_k_m` still selects the makers' file.

The new file is a quant of its own: `--quant q4_k_m_d5` selects it, and the calibration of step 4 belongs to each file, so it runs with the default settings until you calibrate it. The header records the step in `metadata.requantized` ([sdx-format.md](../specs/sdx-format.md)).

## 3. Try it

```bash
sydrix check qwen3.5-4b
sydrix run qwen3.5-4b
sydrix smoke qwen3.5-4b
```

`check` lists what is in order and what is still to do, `run` opens a chat, and `smoke` asks a few fixed questions and judges the answers.

## 4. Calibrate it for your Mac

Without calibration a model runs on the GPU alone, with the settings of an M2 Pro. Two steps change that. **Run them in this order, one at a time, with other heavy programs closed.** Each takes a few minutes.

```bash
scripts/dev py-sync
scripts/dev tune-gpu ~/.sydrix/models/qwen3.5-4b/q4_k_m.sdx
scripts/dev ane-calibrate qwen3.5-4b
```

1. `py-sync` installs the Python tools once. It downloads a few GB.
2. `tune-gpu` measures how the GPU kernels run this model fastest.
3. `ane-calibrate` tries ways to share the prompt between GPU and Neural Engine, and times whole conversations. If nothing beats the GPU alone, it installs nothing and says so.

Both write `~/.sydrix/calib/<chip>/<model>/q4_k_m.schedule.json`. It changes the speed, never the settings of a model. Repeat both after an update of macOS or of the engine if `scripts/dev eval` tells you that the calibration is out of date.

## 5. Serve it

```bash
sydrix serve
```

```bash
curl http://127.0.0.1:8765/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3.5-4b", "messages": [{"role": "user", "content": "Hello!"}]}'
```

More in [Serving](serving.md) and [Configuration](configuration.md).

## Develop

```bash
scripts/dev build     # engine (debug) and Rust workspace
scripts/dev test      # every test; ends with a list of those that were skipped, and why
scripts/dev lint
scripts/dev help      # everything else
```

Before you change something, read the [development conventions](../dev/development-conventions.md); [Extending](../dev/extending.md) names the one place to edit for each kind of extension. Before you merge a change of the engine, run `scripts/dev guard`: it times the installed models against the recorded baseline of your chip.
