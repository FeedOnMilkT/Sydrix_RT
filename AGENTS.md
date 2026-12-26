# Sydrix_RT — Guide for Agents (Single Source of Truth)

> The canonical instruction file for **all AI models and coding agents** that work in this repository. `CLAUDE.md` and `GEMINI.md` point here.

## 1. The project

- **Sydrix_RT** is a native LLM inference engine for Apple Silicon: C++20 and `metal-cpp` behind a C ABI, with a Rust front end. It is written for and measured on an M2 Pro with 16 GB of unified memory.
- **What "fast" means here**: the goal is the highest possible *heterogeneous* inference efficiency on unified memory, measured over a stretch of real inference (many turns, prefill and decode mixed, growing context) with the bubbles that GPU + ANE cooperation creates. Peak tok/s and the ideal rate or occupancy of a single unit are diagnostics, never goals.

## 2. What to read

| For | Read |
| :--- | :--- |
| Building, running, deploying | [`docs/guide/`](docs/guide/quick-start.md), or the skill [`quick-start`](docs/skills/quick-start/SKILL.md) |
| **Any change** | [`docs/dev/development-conventions.md`](docs/dev/development-conventions.md) — **mandatory**: layout, persistent and temporary files, naming, code, documents, tests, rules for agents |
| A new chip, profile, dtype, Block, model family or chat format | [`docs/dev/extending.md`](docs/dev/extending.md), and for a model the skill [`onboard-model`](docs/skills/onboard-model/SKILL.md) |
| Formats and interfaces | [`docs/specs/`](docs/specs/); an interface and its specification change in the same commit |

`ADR-NNN` in code and documents is the number of an internal decision record. The records are not published.

**If your checkout has `docs/kb/`, read `docs/kb/AGENTS.md` first.** It holds the internal knowledge base and has rules of its own. Nothing from it goes into a published file.

## 3. Rules that are easy to break

1. **Temporary files go to `.scratch/`**, never to the root of the repository or to a source directory.
2. **One heavy GPU job at a time.** Two models at once can freeze a 16 GB machine. Look at `scripts/dev gpu-status` first.
3. **The engine knows no model by name.** Whatever is special about one becomes a field of the descriptor or a new Block.
4. **Speed is judged by whole conversations with a calibrated engine** (`scripts/dev eval`, `scripts/dev guard`), not by a kernel or by tok/s.
5. **Report what you did not check**, including the tests that were skipped.
