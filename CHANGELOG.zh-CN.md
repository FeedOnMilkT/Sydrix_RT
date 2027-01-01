# 更新日志

[English](CHANGELOG.md) · 简体中文

## 未发布

### 引擎

- `serve`、`run`、`mem` 新增 `--drafts`，默认关闭，目前只在 Qwen3.5-4B 上测过：引擎从对话已有的内容里猜接下来的一两个 token，用一次前向验证。改文件的 agent 会大量重写它读过的内容。回答不变，除非两个候选接近到由舍入误差决定先后；提示词分批不同时，原来就有这种情况。每段对话多占 5.3 MiB 内存；猜了不划算的地方会自己停下。
- 用 `--drafts` 时，模型自带的 MTP 块（多 token 预测）会猜对话里还没有的文字。每次前向之前，引擎按各自以往的收益，在抄上下文、MTP 块和不猜之间选一个。这个块只在用 `--drafts` 时加载。
- C ABI：会话标志 `SDX_SESSION_DRAFTS` 和函数 `sdx_session_drafts()`，后者给出前向次数、猜的和猜对的 token 数；加载标志 `SDX_LOAD_DRAFT_HEAD`。版本仍是 8。
- `sydrix bench` 和 `serve`、`run` 一样使用模型卡里的 `squeeze_mib`：内存不够时，先让 macOS 压缩闲置程序占的内存，不再拒绝 `serve` 能加载的模型。开发工具也一样。

### 模型

- `sydrix add-mtp` 把 GGUF 文件里的 MTP 块加到已转换的模型上，写成新文件：其余部分逐字节照搬，校准也一起带过去（[快速开始](docs/guide/quick-start.zh-CN.md)）。
- 装有 `q4_k_m_mtp` 时，`qwen3.5-4b` 默认用它。没有它时一切照旧。

## 0.1.0-beta.2 — 2026-12-31

单个请求出错不再连累后面的请求，Mellum 少占内存，一次算少量 token 更快。beta.1 转换的模型、校准结果和存盘的对话都能继续用；行为和以前不同的地方标了**行为变化**。

### 服务

- 工具调用的参数边写边发。以前要等整个文件写完，客户端在那之前什么都不显示。
- 有循环状态的模型（例如 Qwen3.5-4B）收到新的用户消息时，从缓存接着算。以前会把整段对话重读一遍；一轮里工具调用很多（约 15 次以上）时，现在仍会重读。
- 客户端离开后不再占着模型：它的提示词停止处理，已经处理完的部分留在缓存里。
- 参数写错的请求返回 `400`，不再清掉之前那段对话的缓存。
- **行为变化**：不支持、又会改变回答的字段返回 `400`，例如带 JSON schema 的 `response_format`、`tool_choice: "required"`。以前会被忽略。
- **行为变化**：来自其他网站页面的请求、用了不认识的主机名的请求返回 `403`。代理的名字用 `--allow-host` 放行。
- 收到 `SIGTERM` 或 Ctrl-C 时，结束正在进行的回答，释放内存，以 0 退出。
- 引擎出错之后，下一个请求会重新加载模型；中途断掉的流以错误结束。
- `--session-cache` 现在支持所有模型，包括 Qwen3.5-4B、Nemotron、Ling 这些有循环状态的。以前存下的对话照常能用。

### 内存

- **行为变化**：Qwen3.5-4B 差一点内存时，`serve` 和 `run` 先请 macOS 压缩闲置程序的内存，不再立刻拒绝；Mellum 和 Ling 原来就是这样。不会结束任何程序。最多压缩多少由模型卡的 `squeeze_mib` 决定。
- 模型或对话因内存不足被拒绝时，提示里的数字对得上了。以前显示的是平时的余量，不是判断时实际用的较低的那个。如果是看门狗不让增长，提示会写出原因。
- 内存紧张时，如果权重恰好在被使用的那一刻放开，它占的内存会多算到 30 秒，而不是 9 秒，这期间别的申请可能被拒绝。

### 引擎

- GPU 不能运行引擎时（例如虚拟机里的 GPU），在为模型腾内存之前就会说明原因，`sydrix selftest` 也会报告。以前自检在那里会通过。
- 一次算 3 到 8 个 token 时，每个权重只读一遍，用时约减半：M2 Pro 上 Qwen3.5-4B 算 4 个 token 从 63.0 降到 29.0 ms。处理提示词和平常的生成很少遇到这种情况，这是为推测解码做的准备。`matmul` 的调度字段 `few_min_rows`、`rows_per_sg_x3`、`rows_per_sg_x4` 可调。
- q4_k 和 q5_k 的矩阵换了一种读法，每个线程占用的寄存器更少：Qwen3.5-4B 和 Mellum 逐个 token 生成的 GPU 时间少 2%，一次两个 token 的少 13%。

### 模型

- `sydrix requantize` 把已转换的文件复制成新文件，其中指定的 `q8_0` 张量重新量化为 `q5_0`，其余逐字节照搬。**会损失精度**；转换本身仍然无损。`--dry-run` 先看计划。
- **行为变化**：装有 `q4_k_m_d5` 时，`mellum2.1-12b-thinking` 默认用它。它由 `sydrix requantize` 从作者的文件生成，少占 0.60 GiB 内存（[快速开始](docs/guide/quick-start.zh-CN.md)）。没有它时一切照旧。
- 模型的默认文件没有安装、而恰好只装了另一个时，`serve`、`run` 等命令改用那一个，不再拒绝。

### 开发

- `scripts/dev test` 在一组测试失败后仍会跑完其余的，结尾列出跳过的测试和原因。
- 每个 PR 都由 GitHub 跑 lint 和测试。
- `scripts/dev reopen` 测量对话从盘上恢复时，下一个回答要等多久。

### C ABI

- **C ABI 8**：`sdx_session_state_info` 多一个参数 `out_carry_bytes`，不再拒绝有循环状态的模型。
- 新增 `sdx_session_carry_export`、`sdx_session_carry_import`、`sdx_session_kept`、`sdx_session_prefill_while` 和 `sdx_sampling_check`。

## 0.1.0-beta.1 — 2026-12-26

第一个公开版本。只为 M2 Pro（16 GB）编写和实测过。

### 能做什么

- 运行量化好的 GGUF 模型，逐位转换成 `.sdx`：Qwen3.5-4B、Nemotron-3-Nano-4B、Ling-3.0-tiny、Mellum2.1-12B-A2.5B（instruct 和 thinking）、Qwen3 0.6B、1.7B 和 4B。
- 按本机实测的结果，把提示词的处理分给 GPU 和神经引擎（`scripts/dev tune-gpu`、`scripts/dev ane-calibrate`）。
- 所有内存都记账，放不下的模型直接拒绝，内存紧张时退让。
- 提供 OpenAI 兼容接口，支持流式输出、工具调用和思考过程；模型按需加载，闲置后释放。
- 在转换前后检查模型（`sydrix check`）。

### 与上一个开发版本相比

- **删除**：把权重写进图里的神经引擎路径（`ane-calibrate --baked-in`、`--ane int4`）和 Core AI 后端。所有模型都改用运行时传入权重的图。
- **C ABI 7**：去掉 `SDX_ANE_INT4` 和 `sdx_model_info.shared_layers`；`SDX_ANE_OFF` 是 2。
- `sydrix` 会在自己旁边找 GPU 内核，所以可以打成包分发。

### 已知局限

见[局限](README.zh-CN.md#局限)和[待办](README.zh-CN.md#待办)。
