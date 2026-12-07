# Sydrix_RT Knowledge Base Rule

Follow `AGENTS.md` at the repository root as the single source of truth for knowledge base access and maintenance:

- Always read `docs/kb/INDEX.md` before searching or scanning `docs/kb/`.
- Sync from Google Drive (`1lTLFEP6lAkLHRUUQgHMHPXjDmONOUlPw`) via `python3 scripts/sync_kb.py` (or the connected Google Drive tool when `gdrive` CLI is unavailable), following `docs/kb/.sync-manifest.json`.
- Use lowercase English `kebab-case.md` filenames, keep YAML frontmatter complete, and update `docs/kb/INDEX.md` and `docs/kb/.sync-manifest.json` whenever files change.
- Place local engineering decisions and benchmarks in `docs/kb/decisions/`, not in `docs/kb/docs/`.
- Follow `docs/dev/development-conventions.md` for repo layout and file lifecycle; write all temporary output to `.scratch/`, never to the repo root or source directories.
