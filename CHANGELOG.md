# Changelog

English · [简体中文](CHANGELOG.zh-CN.md)

## Unreleased

### C ABI

- Added `sdx_session_prefill_while` and `sdx_sampling_check`. The version stays 7.

## 0.1.0-beta.1 — 2026-12-26

The first public version. Written for and measured on an M2 Pro with 16 GB.

### What it does

- Runs quantized GGUF models, converted bit for bit to `.sdx`: Qwen3.5-4B, Nemotron-3-Nano-4B, Ling-3.0-tiny, Mellum2.1-12B-A2.5B (instruct and thinking), Qwen3 0.6B, 1.7B and 4B.
- Splits the processing of prompts between GPU and Neural Engine, as measured on the Mac at hand (`scripts/dev tune-gpu`, `scripts/dev ane-calibrate`).
- Keeps account of all memory, refuses models that do not fit, and backs off under pressure.
- Serves an OpenAI-compatible API with streaming, tool calls and reasoning; loads models on demand and frees them when idle.
- Checks models before and after conversion (`sydrix check`).

### Changed since the last development version

- **Removed:** Neural Engine graphs with weights baked in (`ane-calibrate --baked-in`, `--ane int4`) and the Core AI backend. Every model uses graphs that get their weights at run time.
- **C ABI 7:** `SDX_ANE_INT4` and `sdx_model_info.shared_layers` are gone; `SDX_ANE_OFF` is 2.
- `sydrix` finds its GPU kernels next to itself, so that it can be shipped as a package.

### Known limits

See [Limitations](README.md#limitations) and [To do](README.md#to-do).
