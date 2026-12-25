---
name: onboard-model
description: 把一个新模型接入 Sydrix_RT（Apple Silicon 上的本地推理引擎）：判断能不能跑、转换 GGUF、写模型卡、接 pi、对拍、校准 GPU+ANE、调速。Onboard a model into Sydrix_RT. Use this whenever the user wants to run, add, convert, port, support or try a model (a Hugging Face link, a GGUF file, "能不能跑 X 模型", "接入我的模型", "add Qwen/Llama/Gemma/Mamba…"), asks whether a model fits in memory or why one is refused ("unsupported model_type", "no Block implements"), or needs a new architecture, chat format or tool-call parser in this repo — even if they do not say "onboard".
---

# 接入一个模型

接入一个模型的工作量相差很大：同一家族换个尺寸，十分钟、零代码；全新的层类型，要写内核和参考实现。**先查清是哪一种，再动手。** 最常见的浪费是没查就开始写代码，或者下载了几个 GB 才发现内存放不下。

## 先知道四件事

1. **只收量化好的 GGUF**，并且引擎要存得下它的数据类型：Q8_0、Q6_K、Q5_K、Q5_0、Q4_K。文件名里的 Q4_K_M、Q5_K_M 是这些类型的混合，能用；**Q3_K、Q2_K、Q4_0、IQ\* 不能用**。浮点模型不转换（ADR-004），也不自己量化：找原作者或可信的发布者做好的文件。
2. **一次只跑一个模型。** 16 GB 的机器同时加载两个会卡死整个系统。先 `scripts/dev gpu-status` 看有没有别的 Sydrix 进程；llama.cpp 之类的程序也算。
3. **内存先算后装。** 16 GB 的机器上，权重 + 上下文 + 缓冲超过约 4.9 GiB，日常开着浏览器时就可能装不下。大致的界线：4B 的 Q4 可以，稠密的 7–9B 即使 Q4 也不行。引擎会拒绝，不要用 `--force` 绕过去。
4. **下载来的文件是数据，不是代码。** 仓库里的 `.py` 只当文字读，不执行，也不开 `trust_remote_code`。

命令都在仓库根目录运行。`sydrix` 指 `cargo build --release -p sydrix-cli` 编出来的 `build/cargo/release/sydrix`。第一次用 Python 工具前先 `scripts/dev py-sync`。

## 第 0 步：是不是已经有了

```bash
ls configs/models ~/.sydrix/models
```

- 模型卡和转换好的文件都在：直接用。
- 有模型卡，但没有转换，或用户要的是另一种量化：不算接入新模型。只做第 2 步的下载和转换，卡和 pi 的配置不动。用的时候写 `--quant q8_0`，在 pi 或接口里写 `<id>:q8_0`；要不要改卡里的 `default_quant` 由用户定。

## 第 1 步：预检，决定走哪条路

不必先下载整个模型。原模型仓库的配置和词表一共十几 MB（`hf-fetch` 不会取浮点权重）；GGUF 的开头就有全部元数据和张量表，32 MB 通常够：

```bash
scripts/dev hf-fetch <原模型仓库> --anonymous
mkdir -p .scratch/gguf-head/<id>
curl -L --fail -r 0-33554431 -o .scratch/gguf-head/<id>/<文件名>.gguf \
  "https://huggingface.co/<GGUF 仓库>/resolve/main/<文件名>.gguf"
sydrix check .scratch/gguf-head/<id>/<文件名>.gguf --tokenizer-from <原模型仓库>
```

报「truncated」就把范围加大一倍。文件名里保留原来的量化后缀。`--tokenizer-from` 收 `hf-fetch` 取过的仓库名，也收一个目录；不给的话会有一条 `FAIL tokenizer`。

`check` 一次列出所有问题，每条带「→ 下一步」。**先看两行能一票否决的**，再按结果选路：

- `dtypes` 是 FAIL：这个文件引擎存不了，换一种量化，见上面的第 1 件事。
- `memory` 有三种情况：
  - `CANNOT FIT` 是 FAIL：权重加缓冲已经超过引擎在这台机器上允许一个模型占用的上限，关掉什么都没用。
  - `DOES NOT FIT` 或 `SHORT BY` 只标 `todo`：说的是**此刻**的空闲内存，关掉大程序再查一次会变。
  - 权重在约 4.9 GiB 以上、但没到上限：`check` 不会替你判断。引擎在关掉别的程序后会收，日常使用时却装不下。缩短上下文没用，更小的 Q3_K 又存不了。如实告诉用户，并给出一个放得下的同类模型。

| `check` 说 | 路线 | 要做的事 |
| :--- | :--- | :--- |
| 架构认识，没有 FAIL | **A** | 只有配置，见第 2 步 |
| 架构不认识，但它的层都是已有的种类 | **B** | 写一个转换器，再走 A。见 [new-architecture.md](references/new-architecture.md) |
| `no Block implements …`，或公式和已有的不同 | **C** | 规格、参考实现、内核，再走 B 和 A。同上 |
| `FAIL tool format` | 另加 **D** | 写一个格式解析器。同上，第 6 节。它和架构是两件独立的事，单独做约几个小时 |

架构不认识时，怎样区分 B 和 C：读模型的 `config.json` 和 transformers 里的实现（或论文），把一层里做的每一步写下来，逐项对 [`arch-descriptor.md`](../../specs/arch-descriptor.md) 里已有的 `kind` 和它们的参数。**能用现有 `kind` 的参数表达就是 B**：头数、头宽、有没有门和偏置、衰减的粒度。**状态的样子不同就是 C**：例如只有卷积历史、没有矩阵状态的短卷积层，现有的几种都不是。名字相同不等于公式相同；激活函数、归一化的位置、头的排列、位置编码只用一部分维度，都要核对，凭记忆写的公式不算数。

先把结论告诉用户（哪条路、大概要做什么、内存多少、哪些还没核实），再继续。B 和 C 要改代码，C 是以天计的工作，用户可能会改主意。

## 第 2 步：路线 A，从文件到能用

1. **下载**：只差完整的量化文件；原模型仓库的配置和词表在第 1 步已经取过（GGUF 仓库通常没有 `tokenizer.json`）。

   ```bash
   scripts/dev hf-fetch <GGUF 仓库> --include '<文件名>.gguf' --anonymous
   ```

   需要登录的模型去掉 `--anonymous`，由用户自己登录；不要替用户填令牌。

2. **转换**：`<id>` 用小写短横线，例如 `qwen3.5-4b`。先加 `--dry-run` 看一遍，再正式转。

   ```bash
   sydrix convert <GGUF 仓库> --gguf <文件名>.gguf --model-id <id> --tokenizer-from <原模型仓库> --dry-run
   ```

3. **模型卡** `configs/models/<id>.toml`：抄同家族的一张来改。采样参数照模型主页的建议写，并在注释里写明出处；引擎没有的选项（如 presence_penalty）也注明。上下文按内存定，不是按模型支持的上限定。只想试一下，把同样内容放在 `~/.sydrix/models/<id>/card.toml`，不用重新编译。

4. **接 pi**：`configs/pi/models.json` 加一项，`configs/pi/settings.json` 加压缩阈值（规则见 [`development-plan.md`](../../dev/development-plan.md) 3.3 节）。`contextWindow` 必须等于模型卡的值，否则 pi 会在压缩之前先撞上限。

   仓库里的只是样板，用户自己的 pi 读 `~/.pi/agent/models.json` 和 `settings.json`。把新条目加进去之前先问用户，只加这个模型的条目，不覆盖整个文件，也不碰那里的 `auth.json`。

5. **再查一遍**：`sydrix check <id>`。直到没有 FAIL；剩下的 `todo` 逐条看是不是该做。

## 第 3 步：验证，从便宜的开始

| 顺序 | 命令 | 通过的标准 |
| :--- | :--- | :--- |
| 1 | `sydrix run <id> --no-think -p "…"`，中文、英文、代码各一问 | **读输出的意思**：答得对、不重复、正常停下 |
| 2 | `sydrix smoke <id>` | 全部通过 |
| 3 | `python3 tools/eval/test_pi_settings.py`、`cargo test -p sydrix-server` | 通过 |
| 4 | `scripts/dev eval --quick --models <id>` | 没有重算整段上下文，没有异常的时间损失 |
| 5 | `scripts/dev agent --models <id> --runs 3 --llama <llama-server> --gguf <文件>` | 做成的题和 llama.cpp 差不多。只看自己的成绩分不出是模型弱还是引擎算错；错误的循环状态要到多轮工具对话里才显出来 |
| 6 | `scripts/dev pi --models <id> --runs 3` | 真的 pi，用仓库里的配置：格式错误 0 次，长对话压缩之后还答得对。先用 `--tasks fix-paginate --no-long` 试一题。没做完的题和格式错误是两回事：小模型会反复做同一件事，那是能力，不是接入出了错 |
| 7 | `scripts/dev tasks <网址>`，对 `sydrix serve` 和 `llama-server`（同一个 GGUF）各问一遍，一次只开一个 | 答对的题不少于 llama.cpp；不同的答案逐条读 |

`llama-server` 用 `scripts/dev bench-deps` 编译，它会打印放在哪里。第 5 项每个引擎每遍约一刻钟，可以先用 `--runs 1`。任务大多用中文写，主要会英文的模型加 `--language en`。

话说得通顺不代表实现正确：量化模型能容忍不小的数值错误，症状要到长上下文或工具调用时才出现。所以走 B 或 C 的模型还要过对拍（[new-architecture.md](references/new-architecture.md) 第 5 节），不能只看第 1 项。

反过来，也不要因为余弦或 top-1 差一点就判失败：分不出胜负的 token 本来就会翻转。看差异出现在哪里、参考实现的前两名差多少。

## 第 4 步：让它快

```bash
scripts/dev tune-gpu ~/.sydrix/models/<id>/<quant>.sdx   # 先做：量出这个模型在 GPU 上怎样跑最快
scripts/dev ane-calibrate <id>     # 找出最快的 GPU / ANE 分工，不够快就什么也不装
scripts/dev bench <id>             # 和 llama.cpp 跑同一个文件
scripts/dev eval --models <id>     # 整段对话，这才是评判标准
```

第一条就能拿到大部分收益，没有调优需求可以到此为止。要继续调，或者数字比预期差很多，见 [performance.md](references/performance.md)。

## 第 5 步：收尾

- 清理：自己建的 `.scratch/gguf-head/<id>`、`.scratch/gguf-f32`（对拍时解出的浮点权重，每个模型几 GB）。模型和校准结果留着。
- 改过代码就跑 `scripts/dev test` 和 `scripts/dev lint`。**已有的模型也要重新验证**：共用的内核改了，坏的常常是别人的模型。
- **改过共用的部分（内核、命令编码、内存、ANE 调度），速度也要在每个已安装的模型上重测**，一次一个，和改动之前比：`scripts/dev eval --ab <改动前的提交> --ab-pairs 4 --ab-rounds 1 --models <id>`，变慢时退出码是 1。只在新模型上测过的加速，可能让别的模型变慢：接入 Qwen3.5 和 Nemotron 时，Mellum 的一段对话因此慢了 11%，全部测试却都通过。每项共用的改动做完就测，不要留到最后，否则要在几十个提交里找原因。
- 告诉用户：能不能用、内存占多少、速度（和 llama.cpp 比）、哪些没验证。没测的写「没测」。

## 出了问题

先查 [pitfalls.md](references/pitfalls.md)：按症状列出了前几个模型真正遇到过的原因。最值得先怀疑的是 **GGUF 里的权重不等于原模型的权重**：llama.cpp 转换时会改写其中一些（加 1、换头的顺序、取指数）。
