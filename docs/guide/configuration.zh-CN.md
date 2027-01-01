---
title: "配置"
slug: "configuration-zh-cn"
source: "local"
status: "accepted"
updated: "2026-12-26"
tags: [guide, configuration, model-card, profile, memory]
summary: "不改代码就能设置的一切：模型卡、资源档位、内存限制、调度描述符、环境变量，以及文件放在哪里。"
---

# 配置

[English](configuration.md) · 简体中文

这里的设置都不需要重新编译。命令行或请求里写的优先，其次是模型卡，最后是默认值。

## 模型卡

模型卡保存模型文件里读不到的东西。内置的卡在 [`configs/models/`](../../configs/models/)。**要改一张卡或加一个模型，就在模型旁边放一个 `card.toml`**，它会整张取代内置的卡。

`~/.sydrix/models/qwen3.5-4b/card.toml`：

```toml
[model]
id = "qwen3.5-4b"               # 与文件夹同名
chat_format = "function_xml"    # 模型怎样写工具调用
default_quant = "q4_k_m"        # 装了几个文件时用哪个；只有一个时总是用它

[sampling]                      # 请求里没写时用
temperature = 0.6
top_p = 0.95
top_k = 20
min_p = 0.0

[sampling.no_think]             # 可省略：关闭思考时用
temperature = 0.7
top_p = 0.8
top_k = 20

[profiles.dedicated]
max_context = 32768             # token 数，加载模型时一次分配

[profiles.companion]
max_context = 8192
```

`sydrix check <模型>` 会告诉你卡写得对不对。`[model]` 或 `[profiles]` 里拼错的名字会报错，不会悄悄用默认值。

档位里还有两个设置，让模型在内存不够时也能启动：

| 设置 | 含义 |
| :--- | :--- |
| `min_headroom_mib` | 模型需要其余全部内存时，最少给系统留多少。16 GB 的机器默认 1 GiB。调低能启动更大的模型，也离卡死更近，只适合几乎要占满整台机器的模型。 |
| `squeeze_mib` | 内存不够时，加载模型的程序（`serve`、`run`、`bench` 和开发工具）先请 macOS 压缩闲置程序的内存，最多这么多。不会结束任何程序；内存够用时什么都不做。 |

## 资源档位

| | `dedicated`（默认） | `companion` |
| :--- | :--- | :--- |
| 适合 | 模型优先 | 模型在你工作时陪跑 |
| 引擎最多占用的内存 | Metal 建议值的 90% | 整机内存的 7/16 |
| 给系统留出 | 至少 2 GiB，必要时降到 1 GiB | 至少 4 GiB |
| 单次 GPU 工作最长 | 50 ms | 4 ms，保证动画流畅 |
| GPU 时间 | 不限 | 40% |
| 闲置的模型 | 保留 | 5 分钟后释放 |

`companion` 的数字是在 M2 Pro 上测出来的。每条命令都可以用 `--profile` 选档位。

## 调度描述符

`~/.sydrix/calib/<芯片>/<模型>/<量化>.schedule.json` 写明 GPU 怎样跑这个模型、神经引擎分走什么。它由 `scripts/dev tune-gpu` 和 `scripts/dev ane-calibrate` 写入，引擎加载模型时读取。它只影响速度，不影响模型：没有这个文件时，引擎用默认值，并在日志里说明。删掉它就回到默认值。每个字段见[规格](../specs/schedule.md)。

## 环境变量

| 变量 | 默认值 | |
| :--- | :--- | :--- |
| `SYDRIX_HOME` | `~/.sydrix` | 模型、校准结果、缓存 |
| `HF_HUB_CACHE` | `$SYDRIX_HOME/hf-cache` | `convert` 和 `check` 在这里找下载好的仓库 |
| `SYDRIX_MEMORY_WAIT` | `0` | 别的 Sydrix 进程占着 GPU 时等多少秒 |
| `SYDRIX_DEBUG_TOKENS` | | 设为 `1` 会打印每个请求的 token，其中包含对话内容 |

## 文件位置

```
~/.sydrix/
  models/<模型>/         <量化>.sdx、分词器文件、card.toml（可选）
  calib/<芯片>/<模型>/   调度描述符和神经引擎的图
  hf-cache/              下载的文件，转换后可以删
  cache/                 --session-cache 存的对话；用 `sydrix cache clear` 清空
  run/                   现在有哪些进程在用 GPU
  tools/                 scripts/dev bench 用的 llama.cpp
```

要删除一个模型，删掉 `models/` 和 `calib/<芯片>/` 下它的文件夹。
