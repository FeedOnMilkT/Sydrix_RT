# 更新日志

[English](CHANGELOG.md) · 简体中文

## 未发布

### 服务

- 客户端离开后不再占着模型：它的提示词停止处理，已经处理完的部分留在缓存里。
- 参数写错的请求返回 `400`，不再清掉之前那段对话的缓存。
- **行为变化**：不支持、又会改变回答的字段返回 `400`，例如带 JSON schema 的 `response_format`、`tool_choice: "required"`。以前会被忽略。
- **行为变化**：来自其他网站页面的请求、用了不认识的主机名的请求返回 `403`。代理的名字用 `--allow-host` 放行。
- 收到 `SIGTERM` 或 Ctrl-C 时，结束正在进行的回答，释放内存，以 0 退出。
- 引擎出错之后，下一个请求会重新加载模型；中途断掉的流以错误结束。

### C ABI

- 新增 `sdx_session_prefill_while` 和 `sdx_sampling_check`。版本号仍是 7。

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
