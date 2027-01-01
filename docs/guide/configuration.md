---
title: "Configuration"
slug: "configuration"
source: "local"
status: "accepted"
updated: "2026-12-26"
tags: [guide, configuration, model-card, profile, memory]
summary: "Everything that can be set without changing code: model cards, resource profiles, memory limits, schedules, environment variables, and where files are kept."
---

# Configuration

English · [简体中文](configuration.zh-CN.md)

Nothing here needs a new build. What a program is told on the command line or in a request comes first, then the model's card, then the default.

## Model cards

A card holds what cannot be read from the model file. Built-in cards are in [`configs/models/`](../../configs/models/). **To change one, or to add a model, put a `card.toml` next to the model**; it replaces the built-in card as a whole.

`~/.sydrix/models/qwen3.5-4b/card.toml`:

```toml
[model]
id = "qwen3.5-4b"               # the same as the folder's name
chat_format = "function_xml"    # how the model writes tool calls
default_quant = "q4_k_m"        # when several files are installed; a single one is always used

[sampling]                      # when a request does not say
temperature = 0.6
top_p = 0.95
top_k = 20
min_p = 0.0

[sampling.no_think]             # optional: with thinking turned off
temperature = 0.7
top_p = 0.8
top_k = 20

[profiles.dedicated]
max_context = 32768             # tokens; allocated when the model is loaded

[profiles.companion]
max_context = 8192
```

`sydrix check <model>` tells you whether a card is right. A misspelt name in `[model]` or `[profiles]` is an error, not a silent default.

Two more settings of a profile help a model to start when memory is short:

| Setting | Meaning |
| :--- | :--- |
| `min_headroom_mib` | the least memory left to the system when the model needs the rest. The default with 16 GB is 1 GiB. Lower means that a larger model starts, and that the Mac is closer to stalling: only for models that need nearly the whole machine. |
| `squeeze_mib` | when memory is short, whatever loads the model (`serve`, `run`, `bench` and the development tools) first asks macOS to compress up to this much memory of idle programs. No program is ended, and with enough memory nothing happens. |

## Profiles

| | `dedicated` (default) | `companion` |
| :--- | :--- | :--- |
| Meant for | the model comes first | the model runs next to your work |
| Memory of the engine, at most | 90% of what Metal recommends | 7/16 of the machine's memory |
| Left to the system | 2 GiB or more, down to 1 GiB if needed | 4 GiB or more |
| Longest piece of GPU work | 50 ms | 4 ms, so that animations stay smooth |
| GPU time | unlimited | 40% |
| Idle model | stays | freed after 5 minutes |

The numbers of `companion` were measured on an M2 Pro. Choose a profile with `--profile`, for every command.

## Schedules

`~/.sydrix/calib/<chip>/<model>/<quant>.schedule.json` says how the GPU works through a model and what the Neural Engine takes. `scripts/dev tune-gpu` and `scripts/dev ane-calibrate` write it, and the engine reads it when it loads the model. It affects the speed and not the model: without the file, the engine takes defaults and says so in the log. Delete it to go back to them. The [specification](../specs/schedule.md) describes every field.

## Environment variables

| Variable | Default | |
| :--- | :--- | :--- |
| `SYDRIX_HOME` | `~/.sydrix` | models, calibration, caches |
| `HF_HUB_CACHE` | `$SYDRIX_HOME/hf-cache` | where `convert` and `check` look for downloaded repositories |
| `SYDRIX_MEMORY_WAIT` | `0` | seconds to wait for the GPU when another Sydrix process has it |
| `SYDRIX_DEBUG_TOKENS` | | `1` prints the tokens of every request; they contain the conversation |

## Files

```
~/.sydrix/
  models/<model>/        <quant>.sdx, tokenizer files, card.toml (optional)
  calib/<chip>/<model>/  schedules and Neural Engine graphs
  hf-cache/              downloads; can be deleted after the conversion
  cache/                 conversations stored by --session-cache; `sydrix cache clear`
  run/                   which processes use the GPU now
  tools/                 llama.cpp for scripts/dev bench
```

To remove a model, delete its folder under `models/` and `calib/<chip>/`.
