# CLAUDE.md

Read [`AGENTS.md`](AGENTS.md) as the single source of truth for the rules of `Sydrix_RT`.

## Quick start for Claude

1. **Internal knowledge base**: if `docs/kb/` exists, read `docs/kb/AGENTS.md` and `docs/kb/INDEX.md` first, then open only the needed files.
2. **Follow the conventions**: before creating any file, read [`docs/dev/development-conventions.md`](docs/dev/development-conventions.md) (repo layout, `.scratch/` for temporary output).
3. **Subagents (mandatory)**: Every subagent you launch (Agent/Task tool, any `subagent_type`) MUST run on the **Haiku** model — pass `model: "haiku"` explicitly; `.claude/settings.json` also sets `CLAUDE_CODE_SUBAGENT_MODEL=haiku` as the default. Do **not** cap their thinking effort: never lower `effort` to save cost; for non-trivial work set `effort` to `high` or `max`. (A `fork` subagent always inherits the main model and is therefore not to be used.)
