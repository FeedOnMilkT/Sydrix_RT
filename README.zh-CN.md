<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/lu-step/logo-dark.svg">
    <img src="docs/brand/lu-step/logo-light.svg" alt="Sydrix_RT" width="300">
  </picture>
</p>

<p align="center"><b>专为 Apple Silicon 打造的本地大模型推理引擎。</b></p>

<p align="center">
  <a href="README.md">English</a> · 简体中文<br>
  <a href="docs/guide/quick-start.zh-CN.md">快速上手</a> ·
  <a href="docs/guide/serving.zh-CN.md">部署服务</a> ·
  <a href="docs/guide/configuration.zh-CN.md">配置</a> ·
  <a href="docs/dev/extending.md">扩展与移植</a> ·
  <a href="CHANGELOG.zh-CN.md">更新日志</a>
</p>

> **Beta 版。** 目前只为一台机器编写和实测过：M2 Pro，16 GB。见[局限](#局限)。

Sydrix_RT 让量化后的语言模型同时用上 Mac 的 GPU 和神经引擎。引擎用 C++20 编写，Metal 内核全部自研；前端用 Rust；[pi](https://github.com/earendil-works/pi) 这类编程代理通过 OpenAI 兼容接口调用它。

https://github.com/user-attachments/assets/6317b7a0-7157-4791-a247-272bf269c09a

<sub>Qwen3.5-4B（Q4_K_M，不开思考）在 pi 里修好一个失败的测试，全程在一台 16 GB 的 M2 Pro 上运行。画面未加速：从发出提示词到答完 24 秒，共 10 次回复，每秒 51–55 个 token。</sub>

## 特性一览

- **每台 Mac 校准一次。** 两条命令实测每个模型在这颗芯片上怎样跑最快，结果写进一个很小的 JSON 文件。引擎加载时读它，运行时不再猜。
- **分配最快的异构调度。** 校准会真的试各种 GPU / 神经引擎分工，用整段对话计时，只有比单用 GPU 快才会采用。
- **内存有人管。** 每个字节先记账再分配，放不下的模型直接拒绝；看门狗会在 macOS 开始卡顿之前先退让。
- **模型就是配置。** 架构是模型文件里的数据，采样、上下文、内存限制写在一张很短的 TOML 卡片里。引擎里没有任何按模型名写的代码。
- **在这台机器上比 llama.cpp 快。** 同一个量化文件，生成快 1.3–1.8 倍，处理提示词快 1.0–2.5 倍。

### 与 llama.cpp 的速度对比

粗体是相对 llama.cpp 的倍数，下面是 Sydrix_RT / llama.cpp 每秒处理的 token 数。双方都只用 GPU，跑同一个 Q4_K_M 文件。

| 模型 | 提示词 512 token | 提示词 2048 token | 生成 |
| :--- | ---: | ---: | ---: |
| **Ling-3.0-tiny**（MoE） | **1.31×**<br><sub>1800 / 1370</sub> | **2.11×**<br><sub>2674 / 1270</sub> | **1.79×**<br><sub>154.0 / 86.3</sub> |
| **Mellum2.1-12B-A2.5B**（MoE） | **1.30×**<br><sub>1001 / 770</sub> | **1.63×**<br><sub>1174 / 720</sub> | **1.43×**<br><sub>90.0 / 62.8</sub> |
| **Nemotron-3-Nano-4B** | **1.65×**<br><sub>603 / 364</sub> | **2.52×**<br><sub>913 / 362</sub> | **1.72×**<br><sub>59.4 / 34.6</sub> |
| **Qwen3.5-4B** | **1.50×**<br><sub>706 / 472</sub> | **1.97×**<br><sub>914 / 464</sub> | **1.29×**<br><sub>56.0 / 43.3</sub> |

<sub>M2 Pro（16 核 GPU，16 GB），macOS 27，2026 年 12 月 24、25 日用 `scripts/dev bench` 测得，对照 llama.cpp b13151（`-ngl 99 -fa 1`）。「生成」是从空上下文生成 128 个 token。这些是单项测试的峰值，不是整段对话的速度。提示词很短时可能没有优势：Qwen3.5-4B 处理 64 个 token 时是 1.02×。更早的稠密模型 Qwen3 生成快 1.11–1.23 倍，但处理 512 token 的提示词只有 0.92–0.93 倍。</sub>

### 神经引擎带来多少

跑完一整段对话的秒数，包括读提示词和生成回答，越小越好。

| 对话 | Qwen3.5-4B 只用 GPU | GPU + 神经引擎 | Mellum2.1 Thinking 只用 GPU | GPU + 神经引擎 |
| :--- | ---: | ---: | ---: | ---: |
| 编程代理，8 轮 | 15.4 | **13.3** | 9.8 | **8.7** |
| 长上下文，最多 8K token | 25.4 | **20.1** | 16.4 | **13.4** |
| 聊天，短问长答 | 12.2 | 12.2 | 7.4 | 7.4 |

<sub>同一台机器，2026 年 12 月 26 日，两个模型都已校准；Qwen3.5-4B 取 4 对、Mellum 取 6 对运行的中位数（`scripts/dev eval --ab 'probe:--ane-bits 0'`）。神经引擎参与的是读提示词，所以短问长答的聊天没有收益。另有 4 对里，Mellum 只用 GPU 的那次因内存不够没跑完其中两段对话，没有计入。</sub>

## 架构

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.zh-CN.svg">
  <img src="docs/assets/architecture-light.zh-CN.svg" alt="客户端连接 Rust 前端；C ABI 把前端和 C++ 引擎隔开；引擎规划工作、管理内存账本，并在统一内存上驱动 GPU、神经引擎和 CPU。离线工具负责转换和校准模型。" width="100%">
</picture>

生成由 GPU 单独完成：它自己就能用满几乎全部内存带宽，而生成的瓶颈正是带宽。处理提示词的瓶颈是算力，所以神经引擎在这里分担大块的矩阵乘法。两者读的是同一块统一内存，权重在磁盘和内存里都只有一份。

## 快速上手

需要一台 Apple Silicon Mac（macOS 14 或更高）、Xcode、CMake ≥ 3.28、[Rust](https://rustup.rs) 和 [uv](https://docs.astral.sh/uv/)。

```bash
xcodebuild -downloadComponent MetalToolchain
git clone https://github.com/FeedOnMilkT/Sydrix_RT.git && cd Sydrix_RT
cargo build --release -p sydrix-cli
```

下载一个模型并转换。转换时，每个量化后的权重都逐位保留。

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

然后为你的 Mac 校准，并启动服务：

```bash
scripts/dev py-sync
scripts/dev tune-gpu ~/.sydrix/models/qwen3.5-4b/q4_k_m.sdx
scripts/dev ane-calibrate qwen3.5-4b
sydrix serve    # http://127.0.0.1:8765/v1
```

每一步的说明见[快速上手指南](docs/guide/quick-start.zh-CN.md)。也可以让编程代理照着 [skill](docs/skills/quick-start/SKILL.md) 带你做。

**预编译包。** [发布页](https://github.com/FeedOnMilkT/Sydrix_RT/releases)可能附带 `sydrix-…-macos-arm64.tar.gz`，里面是程序和它的内核，只运行和转换模型就不必安装 Xcode 和 Rust。校准需要源码。

## 支持的模型

| 模型 | 结构特点 | 在 16 GB 上 |
| :--- | :--- | :--- |
| Qwen3.5-4B | gated delta net + 注意力 | 可与日常程序同开 |
| Nemotron-3-Nano-4B | Mamba-2 + 注意力 | 可与日常程序同开 |
| Ling-3.0-tiny | 混合专家，线性注意力 + 潜在注意力 | 最好少开别的程序 |
| Mellum2.1-12B-A2.5B，instruct 和 thinking | 混合专家，滑动窗口注意力 | 几乎占满内存 |
| Qwen3 0.6B / 1.7B / 4B | 稠密，普通注意力 | 可与日常程序同开 |

输入必须是已经量化好的 GGUF，张量类型为 Q8_0、Q6_K、Q5_K、Q5_0 或 Q4_K，也就是 Q4_K_M、Q8_0 这类文件。`sydrix check` 会告诉你别的模型能不能跑、还差什么；[接入模型的 skill](docs/skills/onboard-model/SKILL.md) 带你一步步加新模型。

## 特性细节

**调度**
- 每个「模型 × 量化 × 芯片」一份[调度描述符](docs/specs/schedule.md)，写明每个 GPU 派发的形状和神经引擎分走的部分。
- 神经引擎的权重在运行时以 int8 传入，所以它的图只有几 KB，一张图服务所有层，也不需要模型的第二份副本。
- 一段提示词分成两半，轮流使用两个单元，谁也不等谁。
- 图出错或结果不是有限值时，这一次计算由 GPU 重做，之后只用 GPU。

**内存**
- 权重、状态、激活和系统为神经引擎锁定的内存都记在同一本账上。`sydrix mem` 在加载之前就能给出估算。
- 整台机器同一时间只跑一个重型 GPU 任务，跨进程也一样。
- 内存紧张时，引擎先停止增长，再放慢，最后释放内存；服务器返回 `503` 和 `Retry-After`，不会卡住。
- `--profile companion` 限制 GPU 时间和内存，适合边用边跑；`dedicated` 能用多少用多少。

**服务**
- 对话补全接口，支持流式输出、工具调用和思考过程。工具调用在生成时就逐步检查，保证符合客户端声明的格式和参数。
- 一个服务管所有已安装的模型：按请求加载，闲置五分钟后释放。
- 请求之间复用相同的前缀；也可以把对话存盘，重启后继续。

**自我检查**
- 每个内核都和直白的 CPU 参考实现对拍，模型和 Hugging Face `transformers` 对拍。
- 速度以整段对话为准：`scripts/dev eval` 说明时间花在哪里，`scripts/dev guard` 拦下让模型变慢的改动。

## 局限

- **只针对 M2 Pro 优化。** 只在这一台机器上测过。其他 Apple Silicon Mac 应该能以默认设置运行，校准也会适配它们，但还没有人验证过。
- **没有用上更新的硬件。** 例如没有为 M5 GPU 里的神经加速器写内核。
- **一次一个模型、一段对话。** 没有面向多用户的批处理。
- **只支持上面列出的模型。** 新架构需要写转换器，可能还要写新内核。不转换浮点模型。
- **没有身份验证。** 服务只监听 `127.0.0.1`，不要直接暴露到网络上。
- **只处理文本**，只支持 macOS：没有图像输入，不支持 iPhone 和 iPad。
- **还是 beta。** 文件格式和 C ABI 可能再变，更新之后可能要重新转换或校准模型。

## 待办

- [ ] 在同一台 Mac、同样的模型上和 [BaseRT](https://github.com/basecompute/baseRT) 比速度，把落后的地方调上来
- [ ] 按最新的 GPU 参数重新校准分工
- [ ] 在其他芯片（M1 到 M5，Pro、Max）上验证和调优
- [ ] 为新芯片的 GPU 神经加速器编写内核
- [ ] 缩短切换到大模型时 6–9 秒的等待
- [ ] 查清 Nemotron 的图为什么比预期多锁约 900 MiB 内存
- [ ] 支持更多模型

## 文档

- [快速上手](docs/guide/quick-start.zh-CN.md)：从一台新 Mac 到校准好的模型
- [部署服务](docs/guide/serving.zh-CN.md)：服务器、接口、接入代理、排查问题
- [配置](docs/guide/configuration.zh-CN.md)：模型卡、资源档位、内存、环境变量、文件位置
- [扩展与移植](docs/dev/extending.md)：加芯片、内核、架构、对话格式时改哪里
- [规格](docs/specs/)：`.sdx` 文件、架构描述符、调度描述符、神经引擎的图、C ABI
- [开发规范](docs/dev/development-conventions.md)：目录、代码风格、测试

给编程代理的 skill：[快速上手](docs/skills/quick-start/SKILL.md)、[接入模型](docs/skills/onboard-model/SKILL.md)。

## 许可证

[Apache-2.0](LICENSE)。第三方代码见 [`third_party/`](third_party/README.md)；模型各有自己的许可证。
