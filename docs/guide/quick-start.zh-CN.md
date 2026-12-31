---
title: "快速上手"
slug: "quick-start-zh-cn"
source: "local"
status: "accepted"
updated: "2026-12-31"
tags: [guide, install, build, convert, calibration]
summary: "从一台新的 Apple Silicon Mac，到一个转换、检查、校准完毕，能在终端和 HTTP 接口里回答的模型。"
---

# 快速上手

[English](quick-start.md) · 简体中文

从一台新 Mac 到校准好的模型。例子用 Qwen3.5-4B，它在 16 GB 的机器上能和日常程序同开。

## 1. 安装

### 从源码编译

| 需要 | 用途 |
| :--- | :--- |
| Apple Silicon Mac，macOS 14 或更高 | Metal 3.1 和 Core ML |
| Xcode 及其 Metal Toolchain | 编译 GPU 内核 |
| CMake ≥ 3.28 | 编译引擎 |
| [Rust](https://rustup.rs) | 编译前端；版本由 `rust-toolchain.toml` 固定 |
| [uv](https://docs.astral.sh/uv/) | 运行校准用的 Python 工具 |

```bash
xcodebuild -downloadComponent MetalToolchain
git clone https://github.com/FeedOnMilkT/Sydrix_RT.git && cd Sydrix_RT
cargo build --release -p sydrix-cli
export PATH="$PWD/build/cargo/release:$PATH"
sydrix selftest
```

`sydrix selftest` 在 GPU 上跑一个内核。`sydrix info` 列出检测到的计算单元。

### 预编译包

如果[发布页](https://github.com/FeedOnMilkT/Sydrix_RT/releases)附带 `sydrix-…-macos-arm64.tar.gz`，不装 Xcode 和 Rust 也能转换和运行模型：

```bash
gh release download --repo FeedOnMilkT/Sydrix_RT --pattern '*macos-arm64*'
shasum -a 256 -c sydrix-*-macos-arm64.tar.gz.sha256
tar -xzf sydrix-*-macos-arm64.tar.gz
```

`sydrix` 和 `sydrix.metallib` 要放在同一个文件夹；从 `PATH` 里的目录建一个指向 `sydrix` 的符号链接也可以。程序没有经过 Apple 公证，用浏览器下载时会被 macOS 拦下。校准（第 4 步）需要源码。

## 2. 准备模型

Sydrix_RT 只转换**已经量化好**的 GGUF。GGUF 仓库里通常没有 `tokenizer.json`，所以分词器取自原模型：

```bash
export HF_HUB_CACHE="$HOME/.sydrix/hf-cache"
uvx --from huggingface_hub hf download unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-Q4_K_M.gguf
uvx --from huggingface_hub hf download Qwen/Qwen3.5-4B --include '*.json' --include '*.jinja' --include '*.txt'
sydrix convert unsloth/Qwen3.5-4B-GGUF --gguf Qwen3.5-4B-Q4_K_M.gguf \
  --model-id qwen3.5-4b --tokenizer-from Qwen/Qwen3.5-4B
```

结果是 `~/.sydrix/models/qwen3.5-4b/q4_k_m.sdx`。之后就不再需要 GGUF 文件了。

| 模型 id | GGUF 仓库 | 分词器来源 |
| :--- | :--- | :--- |
| `qwen3.5-4b` | `unsloth/Qwen3.5-4B-GGUF` | `Qwen/Qwen3.5-4B` |
| `nemotron-3-nano-4b` | `nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF` | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` |
| `ling-3.0-tiny` | `inclusionAI/Ling-3.0-tiny-GGUF` | `inclusionAI/Ling-3.0-tiny` |
| `mellum2.1-12b-instruct` | `JetBrains/Mellum2.1-12B-A2.5B-Instruct-GGUF` | `JetBrains/Mellum2.1-12B-A2.5B-Instruct-MTP` |
| `mellum2.1-12b-thinking` | `JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF` | `JetBrains/Mellum2.1-12B-A2.5B-Thinking-MTP` |

其他模型先问一遍：`sydrix check <文件.gguf> --tokenizer-from <仓库>` 会说明能不能跑、占多少内存、还缺什么。

### 加上 MTP 块，给 `--drafts` 用（可选）

`sydrix serve … --drafts`（[serving.zh-CN.md](serving.zh-CN.md)）猜的是对话里已经有的文字。Qwen3.5 训练时还带了一个预测后面几个 token 的块（多 token 预测，MTP），新写的文字也能猜，但大多数 GGUF 文件没有带上它。`sydrix add-mtp` 从带有它的文件里只取这个块：

```bash
uvx --from huggingface_hub hf download unsloth/Qwen3.5-4B-MTP-GGUF Qwen3.5-4B-Q4_K_M.gguf --local-dir /tmp/qwen-mtp
sydrix add-mtp qwen3.5-4b --gguf /tmp/qwen-mtp/Qwen3.5-4B-Q4_K_M.gguf
```

它写出 `~/.sydrix/models/qwen3.5-4b/q4_k_m_mtp.sdx`，之后默认用这个文件。模型本身逐字节照搬，所以回答不变，已有的校准也一起带过去。这个块多占 81 MB，只有用 `--drafts` 时才加载。之后 GGUF 文件和 `q4_k_m.sdx` 都不再需要。

### 比作者的文件更小，有损（可选）

转换会原样保留每个张量。如果模型对你的 Mac 来说稍大了一点，`sydrix requantize` 会写出第二个文件，把你指定的张量重新量化；其余张量逐字节照搬。**这会损失精度**，而且可能正好在作者想多留精度的地方（llama.cpp 会有意给某些层更多比特）：新张量不是作者发布的那份，用之前先看模型的回答（`sydrix smoke`）。目前只有 `q8_0` 到 `q5_0`。

```bash
sydrix requantize mellum2.1-12b-thinking --quant q4_k_m --tensors 'layers.*.ffn.experts.down' \
  --from q8_0 --to q5_0 --as q4_k_m_d5 --dry-run
```

`--dry-run` 什么都不写：列出会改的张量、新文件的大小、磁盘够不够。去掉 `--dry-run` 再运行，就在旧文件旁边写出 `<模型>/q4_k_m_d5.sdx`（想放别处用 `--out <路径>.sdx`，分词器文件会一起复制）。它为每个张量打印相对 RMS 误差（对照它所来自的数值），旁边是 llama.cpp 规则的误差；它的结果不会比那条规则差。模式里的 `*` 代表名字中两个点之间的一段，所以上面的模式不会碰 `mtp.0.ffn.experts.down`。匹配但不是 `--from` 的张量保持原样。旧文件不会被改动，已有的文件不会被覆盖，新文件写完整了才会以这个名字出现；磁盘要有新文件的大小再加 2 GiB。它一次只读一个张量，所以不论文件多大只占几百 MB 内存，并用一半的核。

对 `mellum2.1-12b-thinking`，模型卡默认用的就是上面这条命令的结果：有了 `q4_k_m_d5.sdx` 就默认用它，少占 0.60 GiB 内存；没有时用作者的文件。与作者的文件相比，我们的测试任务它做成的一样多；中文事实问答答对的略少，但差别没有超出偶然的范围。`--quant q4_k_m` 仍可选作者的文件。

新文件是独立的一个量化版本：用 `--quant q4_k_m_d5` 选它；第 4 步的校准是每个文件各一份，所以校准之前它用默认设置运行。头部的 `metadata.requantized` 记录了这一步（[sdx-format.md](../specs/sdx-format.md)）。

## 3. 试用

```bash
sydrix check qwen3.5-4b
sydrix run qwen3.5-4b
sydrix smoke qwen3.5-4b
```

`check` 列出哪些已就绪、哪些还没做；`run` 打开对话；`smoke` 问几个固定的问题并判断答案。

## 4. 为你的 Mac 校准

不校准时，模型只用 GPU，参数是在 M2 Pro 上测的那一套。下面两步会改变这一点。**按顺序做，一次只做一件，先关掉其他占资源的程序。** 每步需要几分钟。

```bash
scripts/dev py-sync
scripts/dev tune-gpu ~/.sydrix/models/qwen3.5-4b/q4_k_m.sdx
scripts/dev ane-calibrate qwen3.5-4b
```

1. `py-sync` 安装 Python 工具，只需一次，要下载几个 GB。
2. `tune-gpu` 测出 GPU 内核怎样跑这个模型最快。
3. `ane-calibrate` 尝试 GPU 和神经引擎分担提示词的各种方式，用整段对话计时。如果都不比单用 GPU 快，就什么也不装，并且会告诉你。

两者都写入 `~/.sydrix/calib/<芯片>/<模型>/q4_k_m.schedule.json`。它只影响速度，不改模型的设置。更新 macOS 或引擎之后，如果 `scripts/dev eval` 提示校准已过期，就把两步重做一遍。

## 5. 启动服务

```bash
sydrix serve
```

```bash
curl http://127.0.0.1:8765/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3.5-4b", "messages": [{"role": "user", "content": "你好！"}]}'
```

更多内容见[部署服务](serving.zh-CN.md)和[配置](configuration.zh-CN.md)。

## 开发

```bash
scripts/dev build     # 引擎（调试版）和 Rust 工作区
scripts/dev test      # 全部测试；结尾列出跳过的测试和原因
scripts/dev lint
scripts/dev help      # 其他命令
```

动手前先读[开发规范](../dev/development-conventions.md)；[扩展与移植](../dev/extending.md)写明每种扩展该改哪一处。合并引擎改动之前跑 `scripts/dev guard`：它给已安装的模型计时，和你这颗芯片的基线对比。
