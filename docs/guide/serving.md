---
title: "Serving"
slug: "serving"
source: "local"
status: "accepted"
updated: "2026-12-30"
tags: [guide, server, api, deployment, agent, troubleshooting]
summary: "Running sydrix serve: how models load and unload, the API and its fields, use with pi and other clients, starting it at login, and what to do when something goes wrong."
---

# Serving

English · [简体中文](serving.zh-CN.md)

```bash
sydrix serve                 # every installed model, on demand
sydrix serve qwen3.5-4b      # one model, loaded right away
```

The server listens on `http://127.0.0.1:8765`. It has **no authentication**: keep it on the local address, and put a proxy with access control in front of it if other machines have to reach it.

Web pages cannot use it: a request is refused with `403` if it comes from a page of another site, or under a host name that the server does not know. Pages served from this Mac (`http://localhost:…`) are let through. If a proxy passes on its own name, allow it with `--allow-host <name>`.

Ctrl-C and `SIGTERM` stop the server: running answers end with an error, and the memory is freed. A second signal ends it at once.

## When models are loaded

| | `sydrix serve` | `sydrix serve <model>` |
| :--- | :--- | :--- |
| Loads | what a request names; the last model is freed first | the named model, at the start |
| Requests for another model | switch to it | are refused with `404` |
| Frees the memory | after 5 minutes without a request | never with `dedicated`, after 5 minutes with `companion` |

`--unload-after <minutes>` changes the last row; `0` keeps the model. Switching to a large model takes 6–9 seconds. There is one model and one running answer at a time, and further requests wait.

Useful options:

| Option | Effect |
| :--- | :--- |
| `--profile companion` | leaves room for other work: at most 40% of the GPU's time and less than half of the memory |
| `--ctx <tokens>` | another context length than the model card's |
| `--ane off` | GPU alone |
| `--drafts` | guesses tokens and checks several in one pass: those that repeat the conversation, such as code that is being edited, and, if the model's file has an [MTP block](quick-start.md#with-the-mtp-block-for---drafts-optional), those that the block predicts. The text is the same, but for candidates that are nearly tied. Only Qwen3.5-4B and the dense Qwen3 models can do it; others ignore it |
| `--session-cache` | keeps conversations on disk, so that they continue without a new prefill after a restart. Not encrypted. The least recently used conversations go when there are more than 8 GiB of them; `--session-cache-size <GiB>` sets another limit |
| `--host`, `--port` | another address |
| `--allow-host <name>` | another name by which clients reach the server, such as a proxy's; can be given more than once |

## API

| Endpoint | |
| :--- | :--- |
| `POST /v1/chat/completions` | the OpenAI chat API, with `stream` |
| `GET /v1/models` | installed models and their context lengths |
| `GET /health` | `ok` |
| `GET /sydrix/presence` | a connection that a client holds while it may ask something; when the last one closes, the model is freed |

Fields of a request that are used: `model`, `messages`, `tools`, `tool_choice` (`"auto"` or `"none"`), `stream`, `stream_options`, `max_tokens` or `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `seed`, `stop`. What a request leaves out comes from the model card.

In a stream, a tool call comes in pieces, as from OpenAI: the first has its `id` and name, the others more of its `arguments`. Arguments that are not whole when the stream ends (`finish_reason` `length`, or a call that the model wrote badly) are never valid JSON, so check them before running a call.

- **A specific quantization**: `"model": "qwen3.5-4b:q8_0"`.
- **Thinking** is on by default. Turn it off with `"enable_thinking": false`, `"reasoning_effort": "none"` or `"chat_template_kwargs": {"enable_thinking": false}`.
- **Not supported**: `n` above 1, a `tool_choice` that forces a call, `parallel_tool_calls: false`, `response_format` other than text, `logprobs`, `logit_bias`, frequency and presence penalties, images, embeddings, the older completions endpoint. Fields that would change the answer are refused with `400`; those that would not, such as `user` or `store`, are ignored.
- **A client that leaves** frees the model for the next request, also while its prompt is still being processed.

| Status | Meaning |
| :--- | :--- |
| `400` | something in the request is wrong or not supported; the message names it |
| `400`, `context_length_exceeded` | the conversation is longer than the context |
| `403` | the request comes from a web page of another site, or under an unknown host name; see `--allow-host` |
| `404`, `model_not_found` | no such model here, or the server was started for another one |
| `503` with `Retry-After` | not enough memory at the moment, or the engine failed; try again |
| `503`, "the server is stopping" | it was told to stop |

## Use with agents

**pi.** Copy the provider from [`configs/pi/models.json`](../../configs/pi/models.json) into `~/.pi/agent/models.json`, and the compaction limits from [`configs/pi/settings.json`](../../configs/pi/settings.json) into `~/.pi/agent/settings.json`. Merge them into what is there. The two [extensions](../../configs/pi/extensions/) are optional: one frees the model when pi closes, the other keeps tool results small enough for a local context.

**Any other OpenAI-compatible client.** Base URL `http://127.0.0.1:8765/v1`, any API key, and a model id from `/v1/models`.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local")
reply = client.chat.completions.create(
    model="qwen3.5-4b", messages=[{"role": "user", "content": "Hello!"}]
)
print(reply.choices[0].message.content)
```

## Start at login

Save this as `~/Library/LaunchAgents/local.sydrix.serve.plist`, with the full path of your `sydrix`:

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

`launchctl bootout gui/$(id -u)/local.sydrix.serve` stops it. Without a model in use the server takes next to no memory.

## Troubleshooting

| Symptom | What to do |
| :--- | :--- |
| `DOES NOT FIT`, `503`, or loading is refused | Close large programs and try again. `sydrix mem <model>` shows the estimate, `sydrix check <model>` whether it can ever fit. Do not work around it: with too little memory the whole Mac stalls. |
| It waits before loading | Another Sydrix process has the GPU. `scripts/dev gpu-status` lists them, `scripts/dev gpu-stop` ends them. |
| `default schedule` in the log | The model has not been measured on this Mac: `scripts/dev tune-gpu`. |
| The log says that the GPU works alone | There are no Neural Engine graphs, or no memory for them. The reason is in the same line. |
| `metallib not found` | `sydrix.metallib` is missing. In a build from source, install the Metal Toolchain and build again; from a package, keep both files in one folder. |
| macOS refuses to open the program | It was downloaded by a browser and is not notarized. Download it with `gh`, or build it. |
| `unsupported model_type`, `no Block implements …` | The architecture is not supported yet; see [Extending](../dev/extending.md). |
| It thinks and never answers | Some models, Qwen3.5-4B above all, can go round in circles even on easy questions. Turn thinking off, or set `max_tokens` so that it ends. |
| Strange answers | Run `sydrix smoke <model>`. If that fails, open an issue with its output, the chip and the macOS version. |
