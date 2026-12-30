# Sydrix_RT: development rules

Sydrix_RT is an LLM inference engine for Apple Silicon: a C++20 and Metal engine behind a C ABI, and a Rust front end. These rules hold for everyone who changes it, people and coding agents.

## Read first

| For | Read |
| :--- | :--- |
| any change | [`development-conventions.md`](docs/dev/development-conventions.md): layout, naming, code style, tests. **Mandatory.** |
| a new chip, kernel, dtype, architecture or chat format | [`extending.md`](docs/dev/extending.md): the one place to edit for each |
| a new model | the skill [`onboard-model`](docs/skills/onboard-model/SKILL.md) |
| file formats and the C ABI | [`docs/specs/`](docs/specs/) |
| building and running | [`quick-start.md`](docs/guide/quick-start.md) |

## Commands

```bash
scripts/dev build    # engine and Rust workspace
scripts/dev test     # everything; ends with a list of what was skipped, such as tests of absent models
scripts/dev lint
scripts/dev guard    # after a change of the engine: did an installed model get slower?
```

## Design

1. **The engine knows no model by name.** Whatever is special about one is a field of the architecture descriptor or a Block.
2. **Modules depend downwards only**: `capi → runtime → blocks → backends → format → core`. `scripts/check_layers.py` checks it.
3. **The C ABI is the only boundary between the languages.** Tokenizers, templates, tool calls and HTTP belong to Rust; the engine sees token ids.
4. **No allocation while generating.** Buffers are allocated with the session, and every byte is booked in the memory ledger first.
5. **Differences between chips are data**, in the schedule descriptor and `ResourcePolicy`, not branches in the code.
6. **An interface and its specification change in the same commit.**

## Working on it

1. **One heavy GPU job at a time.** Two models at once can freeze a 16 GB Mac. Look at `scripts/dev gpu-status` first.
2. **Every kernel has a test against a plain CPU reference.** `engine/tests/commands/*.txt` record the GPU commands of every kind of model; if they change and you did not mean to, something is wrong.
3. **Speed is judged by whole conversations with a calibrated engine** (`scripts/dev eval`), not by a single kernel or by peak tokens per second.
4. **Temporary files go to `.scratch/`**, never to the root or a source directory. Weights stay outside the repository.
5. **Code and comments are in English.** Commits follow Conventional Commits, one thing each.
6. **Say what you did not check**, including skipped tests.
