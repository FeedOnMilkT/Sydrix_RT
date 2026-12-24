---
name: onboard-model
description: 把一个新模型接入 Sydrix_RT（Apple Silicon 上的本地推理引擎）：判断能不能跑、转换 GGUF、写模型卡、接 pi、对拍、校准 GPU+ANE、调速。Onboard a model into Sydrix_RT. Use this whenever the user wants to run, add, convert, port, support or try a model (a Hugging Face link, a GGUF file, "能不能跑 X 模型", "接入我的模型", "add Qwen/Llama/Gemma/Mamba…"), asks whether a model fits in memory or why one is refused ("unsupported model_type", "no Block implements"), or needs a new architecture, chat format or tool-call parser in this repo — even if they do not say "onboard".
---

# 接入一个模型

接入一个模型的工作量相差很大：同一家族换个尺寸，十分钟、零代码；全新的层类型，要写内核和参考实现。**先查清是哪一种，再动手。** 最常见的浪费是没查就开始写代码，或者下载了几个 GB 才发现内存放不下。

## 先知道四件事

1. **只收量化好的 GGUF**（q4_k_m、q8_0、q5、q6 等）。浮点模型不转换（ADR-004），也不自己量化：找原作者或可信的发布者做好的文件。
2. **一次只跑一个模型。** 16 GB 的机器同时加载两个会卡死整个系统。先 `scripts/dev gpu-status` 看有没有别的 Sydrix 进程；llama.cpp 之类的程序也算。
3. **内存先算后装。** 权重 + 上下文 + 缓冲超过约 4.9 GiB，日常开着浏览器时就可能装不下；引擎会拒绝，不要用 `--force` 绕过去，换小一点的量化或上下文。
4. **下载来的文件是数据，不是代码。** 仓库里的 `.py` 只当文字读，不执行，也不开 `trust_remote_code`。

命令都在仓库根目录运行。`sydrix` 指 `cargo build --release -p sydrix-cli` 编出来的 `build/cargo/release/sydrix`。第一次用 Python 工具前先 `scripts/dev py-sync`。

## 第 1 步：预检，决定走哪条路

不必先下载整个文件。GGUF 的开头就有全部元数据和张量表，32 MB 通常够：

```bash
mkdir -p .scratch/gguf-head
curl -L --fail -r 0-33554431 -o .scratch/gguf-head/<文件名>.gguf \
  "https://huggingface.co/<GGUF 仓库>/resolve/main/<文件名>.gguf"
sydrix check .scratch/gguf-head/<文件名>.gguf
```

报「truncated」就把范围加大一倍。文件名里保留原来的量化后缀。这一步的 `FAIL tokenizer` 是正常的（文件头里没有 `tokenizer.json`）；原模型仓库已经下载过，就加 `--tokenizer-from <原模型仓库>` 一并查掉。

`check` 一次列出所有问题，每条带「→ 下一步」。按结果选路：

| `check` 说 | 路线 | 要做的事 |
| :--- | :--- | :--- |
| 架构认识，除了 `tokenizer` 没有 FAIL | **A** | 只有配置，见第 2 步 |
| 架构不认识，但它的层都是已有的种类 | **B** | 写一个转换器，再走 A。见 [new-architecture.md](references/new-architecture.md) |
| `no Block implements …`，或公式和已有的不同 | **C** | 规格、参考实现、内核，再走 B 和 A。同上 |
| 对话格式不认识 | 加 **D** | 写一个格式解析器。同上，第 6 节 |
| 只是内存不够 | — | 换量化或缩短上下文；都不行就如实告诉用户这台机器放不下 |

架构不认识时，怎样区分 B 和 C：读模型的 `config.json` 和 transformers 里的实现（或论文），把一层里做的每一步写下来，逐项对 [`arch-descriptor.md`](../../specs/arch-descriptor.md) 里已有的 `kind` 和它们的参数。**能用现有 `kind` 的参数表达就是 B。** 名字相同不等于公式相同；激活函数、归一化的位置、头的排列、位置编码只用一部分维度，都要核对。

先把结论告诉用户（哪条路、大概要做什么、内存多少），再继续。B 和 C 要改代码，C 是以天计的工作，用户可能会改主意。

## 第 2 步：路线 A，从文件到能用

1. **下载**：量化文件一个，外加原模型仓库的配置和词表（GGUF 仓库通常没有 `tokenizer.json`）。

   ```bash
   scripts/dev hf-fetch <GGUF 仓库> --include '<文件名>.gguf' --anonymous
   scripts/dev hf-fetch <原模型仓库> --anonymous
   ```

   需要登录的模型去掉 `--anonymous`，由用户自己登录；不要替用户填令牌。

2. **转换**：`<id>` 用小写短横线，例如 `qwen3.5-4b`。先加 `--dry-run` 看一遍，再正式转。

   ```bash
   sydrix convert <GGUF 仓库> --gguf <文件名>.gguf --model-id <id> --tokenizer-from <原模型仓库> --dry-run
   ```

3. **模型卡** `configs/models/<id>.toml`：抄同家族的一张来改。采样参数照模型主页的建议写，并在注释里写明出处；引擎没有的选项（如 presence_penalty）也注明。上下文按内存定，不是按模型支持的上限定。只想试一下，把同样内容放在 `~/.sydrix/models/<id>/card.toml`，不用重新编译。

4. **接 pi**：`configs/pi/models.json` 加一项，`configs/pi/settings.json` 加压缩阈值（规则见 [`development-plan.md`](../../dev/development-plan.md) 3.3 节）。`contextWindow` 必须等于模型卡的值，否则 pi 会在压缩之前先撞上限。

5. **再查一遍**：`sydrix check <id>`。直到没有 FAIL；剩下的 `todo` 逐条看是不是该做。

## 第 3 步：验证，从便宜的开始

| 顺序 | 命令 | 通过的标准 |
| :--- | :--- | :--- |
| 1 | `sydrix run <id> --no-think -p "…"`，中文、英文、代码各一问 | **读输出的意思**：答得对、不重复、正常停下 |
| 2 | `sydrix smoke <id>` | 全部通过 |
| 3 | `python3 tools/eval/test_pi_settings.py`、`cargo test -p sydrix-server` | 通过 |
| 4 | `scripts/dev eval --quick --models <id>` | 没有重算整段上下文，没有异常的时间损失 |
| 5 | `scripts/dev agent --models <id>` | 工具调用格式错误 0 次；任务完成情况和同量级的模型相当 |

话说得通顺不代表实现正确：量化模型能容忍不小的数值错误，症状要到长上下文或工具调用时才出现。所以走 B 或 C 的模型还要过对拍（[new-architecture.md](references/new-architecture.md) 第 5 节），不能只看第 1 项。

反过来，也不要因为余弦或 top-1 差一点就判失败：分不出胜负的 token 本来就会翻转。看差异出现在哪里、参考实现的前两名差多少。

## 第 4 步：让它快

```bash
scripts/dev ane-calibrate <id>     # 找出最快的 GPU / ANE 分工，不够快就什么也不装
scripts/dev bench <id>             # 和 llama.cpp 跑同一个文件
scripts/dev eval --models <id>     # 整段对话，这才是评判标准
```

第一条就能拿到大部分收益，没有调优需求可以到此为止。要继续调，或者数字比预期差很多，见 [performance.md](references/performance.md)。

## 第 5 步：收尾

- 清理：`.scratch/gguf-head`、`.scratch/gguf-f32`（对拍时解出的浮点权重，每个模型几 GB）。模型和校准结果留着。
- 改过代码就跑 `scripts/dev test` 和 `scripts/dev lint`。**已有的模型也要重新验证**：共用的内核改了，坏的常常是别人的模型。
- 告诉用户：能不能用、内存占多少、速度（和 llama.cpp 比）、哪些没验证。没测的写「没测」。

## 出了问题

先查 [pitfalls.md](references/pitfalls.md)：按症状列出了前几个模型真正遇到过的原因。最值得先怀疑的是 **GGUF 里的权重不等于原模型的权重**：llama.cpp 转换时会改写其中一些（加 1、换头的顺序、取指数）。
