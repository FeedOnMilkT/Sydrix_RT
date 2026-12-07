# GEMINI.md

Read [`AGENTS.md`](AGENTS.md) as the single source of truth for `Sydrix_RT` project rules and knowledge base maintenance.

## Quick Start for Gemini

1. **Query Knowledge Base**: Always read [`docs/kb/INDEX.md`](docs/kb/INDEX.md) first, then open only the needed Markdown files under `docs/kb/`.
2. **Sync from Google Drive**: Run `python3 scripts/sync_kb.py --dry-run` then `python3 scripts/sync_kb.py` (uses `gdrive readonly` with automatic rate-limit backoff) and update `docs/kb/INDEX.md` if new files appear.
3. **Maintain Consistency**: Keep English `kebab-case.md` filenames, YAML frontmatter, `docs/kb/INDEX.md`, and `docs/kb/.sync-manifest.json` in sync. Store local engineering notes/ADRs in `docs/kb/decisions/` (never in `docs/kb/docs/`).
4. **Follow Dev Conventions**: Before creating any file, read [`docs/dev/development-conventions.md`](docs/dev/development-conventions.md) (repo layout, `.scratch/` for temporary output). Phase goals live in [`docs/dev/development-plan.md`](docs/dev/development-plan.md).
