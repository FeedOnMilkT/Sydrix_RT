# CLAUDE.md

Read [`AGENTS.md`](AGENTS.md) as the single source of truth for `Sydrix_RT` project rules and knowledge base maintenance.

## Quick Start for Claude

1. **Query Knowledge Base**: Always read [`docs/kb/INDEX.md`](docs/kb/INDEX.md) first, then open only the needed Markdown files under `docs/kb/`.
2. **Sync from Google Drive**:
   - If `gdrive` CLI is available in shell, run `python3 scripts/sync_kb.py --dry-run` / `python3 scripts/sync_kb.py`.
   - If using your connected Google Drive MCP / connector, follow **Option B** in [`AGENTS.md`](AGENTS.md) using the folder IDs and state in [`docs/kb/.sync-manifest.json`](docs/kb/.sync-manifest.json).
3. **Maintain Consistency**: Keep English `kebab-case.md` filenames, YAML frontmatter, `docs/kb/INDEX.md`, and `docs/kb/.sync-manifest.json` in sync. Store local engineering notes/ADRs in `docs/kb/decisions/` (never in `docs/kb/docs/`).
4. **Follow Dev Conventions**: Before creating any file, read [`docs/dev/development-conventions.md`](docs/dev/development-conventions.md) (repo layout, `.scratch/` for temporary output). Phase goals live in [`docs/dev/development-plan.md`](docs/dev/development-plan.md).
5. **Subagents (mandatory)**: Every subagent you launch (Agent/Task tool, any `subagent_type`) MUST run on the **Haiku** model — pass `model: "haiku"` explicitly; `.claude/settings.json` also sets `CLAUDE_CODE_SUBAGENT_MODEL=haiku` as the default. Do **not** cap their thinking effort: never lower `effort` to save cost; for non-trivial work set `effort` to `high` or `max`. (A `fork` subagent always inherits the main model and is therefore not to be used.)
