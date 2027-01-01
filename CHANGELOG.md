# Changelog

English · [简体中文](CHANGELOG.zh-CN.md)

## Unreleased

### Engine

- `--drafts` for `serve`, `run` and `mem`, off by default and so far measured with Qwen3.5-4B only: the engine guesses the next one or two tokens from what the conversation already contains and checks them in one forward pass. An agent that edits files writes much of what it has read. The answer stays the same, except where two candidates are so close that rounding decides, as it already does between a short and a long prompt pass. It takes 5.3 MiB more memory for a conversation, and stops guessing where it does not pay.
- With `--drafts`, the MTP block of a model (multi-token prediction) guesses text that the conversation does not contain yet. The engine chooses for every pass between a copy, the block and no guess, by what each of them has been worth. The block is loaded only with `--drafts`.
- C ABI: the session flag `SDX_SESSION_DRAFTS` and the function `sdx_session_drafts()`, which counts passes, guessed and right tokens, and the load flag `SDX_LOAD_DRAFT_HEAD`. The version stays 8.
- `sydrix bench` uses the card's `squeeze_mib` as `serve` and `run` do: when memory is short, macOS first compresses what idle programs hold, and a model that `serve` loads is no longer refused. The development tools do the same.

### Models

- `sydrix add-mtp` adds the MTP block of a GGUF file to a converted model, as a new file: everything else is copied byte for byte, and the calibration goes with it ([quick start](docs/guide/quick-start.md)).
- `qwen3.5-4b` uses the file `q4_k_m_mtp` by default when it is installed. Without it nothing changes.

## 0.1.0-beta.2 — 2026-12-31

A server that recovers from what goes wrong with one request, less memory for Mellum, and faster passes of a few tokens. Converted models, calibrations and stored conversations of beta.1 keep working; what behaves differently is marked **Changed**.

### Server

- The arguments of a tool call are streamed while the model writes them. A client used to show nothing until a long file was complete.
- With models that have recurrent state, such as Qwen3.5-4B, a new message of the user continues from the cache. The whole conversation used to be read again, and still is after a turn with many tool calls (about 15).
- A client that leaves no longer keeps the model busy: the processing of its prompt stops, and what is done of it stays in the cache.
- A request with a wrong value is refused with `400` and no longer clears the cache of the conversation before it.
- **Changed:** fields that the server does not support and that would change the answer, such as `response_format` with a JSON schema or `tool_choice: "required"`, are refused with `400`. They used to be ignored.
- **Changed:** requests from web pages of other sites and under unknown host names are refused with `403`. `--allow-host` lets the name of a proxy through.
- `SIGTERM` and Ctrl-C end running answers, free the memory and exit with 0.
- After a failure of the engine the next request loads the model again, and a stream that was cut off ends with an error.
- `--session-cache` now works for every model, also for those with recurrent state such as Qwen3.5-4B, Nemotron and Ling. Conversations stored before stay valid.

### Memory

- **Changed:** when memory is a little short for Qwen3.5-4B, `serve` and `run` first ask macOS to compress memory of idle programs, as they do for Mellum and Ling, instead of refusing at once. No program is ended. `squeeze_mib` in the model card sets how much.
- When a model or a conversation is refused for lack of memory, the numbers in the message add up. The headroom shown was the usual one, not the lower one that the decision was made with. If the watchdog stopped the growth, the message says why.
- When the weights were let go under memory pressure at the very moment they were used, the memory they took was counted for up to 30 s instead of 9 s, and something else could be refused in that time.

### Engine

- A GPU that cannot run the engine, such as that of a virtual machine, is named as the reason before any memory is freed for the model, and `sydrix selftest` reports it. The self-test used to pass there.
- A forward pass of 3 to 8 tokens reads each weight once and takes about half the time: 4 tokens of Qwen3.5-4B 29.0 instead of 63.0 ms on an M2 Pro. Prompts and normal decoding hardly make such passes; it is the groundwork for speculative decoding. The schedule fields `few_min_rows`, `rows_per_sg_x3` and `rows_per_sg_x4` of `matmul` tune it.
- Matrices in q4_k and q5_k are read in a layout that needs fewer registers for each thread: decoding one token of Qwen3.5-4B or Mellum takes 2% less GPU time, a pass of two tokens 13% less.

### Models

- `sydrix requantize` writes a copy of a converted file in which chosen `q8_0` tensors are quantized to `q5_0`, everything else byte for byte. **It loses precision**; conversion stays lossless. `--dry-run` shows the plan.
- **Changed:** `mellum2.1-12b-thinking` uses the file `q4_k_m_d5` by default when it is installed. `sydrix requantize` makes it out of the makers' file; it takes 0.60 GiB less memory ([quick start](docs/guide/quick-start.md)). Without it nothing changes.
- When the default file of a model is not installed and exactly one other is, `serve`, `run` and the other commands use that one instead of refusing.

### Development

- `scripts/dev test` runs every suite even if one fails, and ends with a list of the tests that were skipped, and why.
- GitHub runs lint and tests for every pull request.
- `scripts/dev reopen` measures how long the next answer takes when a conversation comes back from disk.

### C ABI

- **C ABI 8**: `sdx_session_state_info` has one more parameter, `out_carry_bytes`, and no longer refuses models with recurrent state.
- Added `sdx_session_carry_export`, `sdx_session_carry_import`, `sdx_session_kept`, `sdx_session_prefill_while` and `sdx_sampling_check`.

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
