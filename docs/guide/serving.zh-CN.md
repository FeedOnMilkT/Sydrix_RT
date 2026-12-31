---
title: "部署服务"
slug: "serving-zh-cn"
source: "local"
status: "accepted"
updated: "2026-12-30"
tags: [guide, server, api, deployment, agent, troubleshooting]
summary: "运行 sydrix serve：模型何时加载和释放、接口与字段、接入 pi 和其他客户端、登录时启动，以及出问题时怎么办。"
---

# 部署服务

[English](serving.md) · 简体中文

```bash
sydrix serve                 # 所有已安装的模型，按需加载
sydrix serve qwen3.5-4b      # 只服务一个模型，启动时就加载
```

服务监听 `http://127.0.0.1:8765`。它**没有身份验证**：请保持在本机地址上；要让别的机器访问，就在前面加一个带访问控制的代理。

网页不能使用它：来自其他网站页面的请求，或者用了服务不认识的主机名的请求，都会得到 `403`。这台 Mac 自己提供的页面（`http://localhost:…`）可以使用。如果代理会把自己的名字传过来，用 `--allow-host <名字>` 放行。

Ctrl-C 和 `SIGTERM` 会停止服务：正在进行的回答以错误结束，内存随之释放。再发一次信号会立刻退出。

## 模型何时加载

| | `sydrix serve` | `sydrix serve <模型>` |
| :--- | :--- | :--- |
| 加载 | 请求里写的模型，先释放上一个 | 指定的模型，启动时加载 |
| 请求别的模型 | 切换过去 | 返回 `404` |
| 释放内存 | 5 分钟没有请求之后 | `dedicated` 不释放，`companion` 5 分钟后释放 |

`--unload-after <分钟>` 改变最后一行，`0` 表示一直保留。切换到大模型要 6–9 秒。同一时间只有一个模型、一个回答在进行，其余请求排队。

常用选项：

| 选项 | 作用 |
| :--- | :--- |
| `--profile companion` | 给别的工作留余地：最多占 GPU 40% 的时间，内存不到一半 |
| `--ctx <token 数>` | 换一个上下文长度，不用模型卡里的 |
| `--ane off` | 只用 GPU |
| `--drafts` | 猜出接下来的 token，一次前向核对几个：重复上文的（例如正在改的代码），以及模型文件里有 [MTP 块](quick-start.zh-CN.md#加上-mtp-块给---drafts-用可选)时由它预测的。文字不变，除非两个候选几乎并列。只有 Qwen3.5-4B 和稠密的 Qwen3 能用，其他模型忽略它 |
| `--session-cache` | 把对话存盘，重启后不用重新处理提示词。文件不加密。最多占 8 GiB，满了先删最久没用的对话；用 `--session-cache-size <GiB>` 改上限 |
| `--host`、`--port` | 换地址 |
| `--allow-host <名字>` | 客户端访问服务时用的另一个名字，例如代理的名字；可以写多次 |

## 接口

| 地址 | |
| :--- | :--- |
| `POST /v1/chat/completions` | OpenAI 对话接口，支持 `stream` |
| `GET /v1/models` | 已安装的模型及其上下文长度 |
| `GET /health` | 返回 `ok` |
| `GET /sydrix/presence` | 客户端在可能提问期间保持的连接；最后一个断开后释放模型 |

会用到的请求字段：`model`、`messages`、`tools`、`tool_choice`（`"auto"` 或 `"none"`）、`stream`、`stream_options`、`max_tokens` 或 `max_completion_tokens`、`temperature`、`top_p`、`top_k`、`min_p`、`repetition_penalty`、`seed`、`stop`。没写的取自模型卡。

流式输出时，工具调用分段发送，和 OpenAI 一样：第一段带 `id` 和名字，后面各段是 `arguments` 的续文。流结束时参数不完整（`finish_reason` 为 `length`，或模型把调用写坏了），它就一定不是合法的 JSON，所以执行之前要先检查。

- **指定量化**：`"model": "qwen3.5-4b:q8_0"`。
- **思考**默认打开。关闭用 `"enable_thinking": false`、`"reasoning_effort": "none"` 或 `"chat_template_kwargs": {"enable_thinking": false}`。
- **不支持**：`n` 大于 1、强制调用工具的 `tool_choice`、`parallel_tool_calls: false`、文本以外的 `response_format`、`logprobs`、`logit_bias`、频率惩罚和存在惩罚、图像、向量、旧的 completions 接口。会改变回答的字段返回 `400`；不影响回答的字段（如 `user`、`store`）会被忽略。
- **客户端离开之后**，模型就让给下一个请求，提示词还没处理完时也一样。

| 状态码 | 含义 |
| :--- | :--- |
| `400` | 请求里有错误的或不支持的内容，错误信息会指出是哪一项 |
| `400`，`context_length_exceeded` | 对话超过了上下文长度 |
| `403` | 请求来自其他网站的页面，或用了不认识的主机名，见 `--allow-host` |
| `404`，`model_not_found` | 这里没有这个模型，或服务是为别的模型启动的 |
| `503`，带 `Retry-After` | 此刻内存不够，或引擎出错，稍后再试 |
| `503`，"the server is stopping" | 服务正在停止 |

## 接入编程代理

**pi。** 把 [`configs/pi/models.json`](../../configs/pi/models.json) 里的 provider 加进 `~/.pi/agent/models.json`，把 [`configs/pi/settings.json`](../../configs/pi/settings.json) 里的压缩阈值加进 `~/.pi/agent/settings.json`，与已有内容合并，不要整个覆盖。两个[扩展](../../configs/pi/extensions/)可选：一个在 pi 关闭时释放模型，一个把工具返回的内容控制在本地模型装得下的长度。

**其他 OpenAI 兼容客户端。** 地址填 `http://127.0.0.1:8765/v1`，API key 任意，模型 id 从 `/v1/models` 里选。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local")
reply = client.chat.completions.create(
    model="qwen3.5-4b", messages=[{"role": "user", "content": "你好！"}]
)
print(reply.choices[0].message.content)
```

## 登录时启动

存为 `~/Library/LaunchAgents/local.sydrix.serve.plist`，把路径换成你的 `sydrix` 的完整路径：

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>local.sydrix.serve</string>
  <key>ProgramArguments</key>
  <array><string>/path/to/sydrix</string><string>serve</string></array>
  <key>RunAtLoad</key><true/>
  <key>StandardErrorPath</key><string>/tmp/sydrix.log</string>
</dict>
</plist>
```

```bash
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.sydrix.serve.plist
```

`launchctl bootout gui/$(id -u)/local.sydrix.serve` 停止它。没有加载模型时，服务几乎不占内存。

## 排查问题

| 现象 | 怎么办 |
| :--- | :--- |
| `DOES NOT FIT`、`503`，或拒绝加载 | 关掉大程序再试。`sydrix mem <模型>` 给出估算，`sydrix check <模型>` 说明到底能不能装下。不要绕过它：内存不够时整台 Mac 都会卡住。 |
| 加载前一直等待 | 另一个 Sydrix 进程占着 GPU。`scripts/dev gpu-status` 列出它们，`scripts/dev gpu-stop` 结束它们。 |
| 日志里有 `default schedule` | 这个模型还没有在这台 Mac 上测过：`scripts/dev tune-gpu`。 |
| 日志说只用 GPU | 没有神经引擎的图，或内存放不下。原因写在同一行。 |
| `metallib not found` | 缺少 `sydrix.metallib`。源码编译：装好 Metal Toolchain 再编译一次；预编译包：两个文件放在同一个文件夹。 |
| macOS 拒绝打开程序 | 它是用浏览器下载的，且没有经过公证。改用 `gh` 下载，或自己编译。 |
| `unsupported model_type`、`no Block implements …` | 还不支持这种架构，见[扩展与移植](../dev/extending.md)。 |
| 一直思考，不给答案 | 有些模型遇到简单问题也会反复推敲，Qwen3.5-4B 尤其明显。关闭思考，或设 `max_tokens` 让它停下。 |
| 回答不正常 | 运行 `sydrix smoke <模型>`。如果不通过，请提 issue，附上输出、芯片型号和 macOS 版本。 |
