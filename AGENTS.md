# Sydrix_RT — Agent & Knowledge Base Guide (Single Source of Truth)

> This file is the canonical instruction file for **all AI models and coding agents** working in this repository (Gemini, Claude, Antigravity, Claude Code, Gemini CLI). `CLAUDE.md`, `GEMINI.md`, and `.agents/rules/knowledge-base.md` all point here.

## 1. Project Overview

- **Project**: `Sydrix_RT` — a lightweight, native Apple Silicon Metal inference engine (C++20 + `metal-cpp`, targeting Apple M2 Pro with 16 GB unified memory / 200 GB/s bandwidth).
- **What "fast" means here**: the goal is the highest possible *heterogeneous* inference efficiency on unified memory, measured over a stretch of real inference (many turns, prefill and decode mixed, growing context) with the bubbles that GPU + ANE cooperation creates. Peak tok/s and the ideal rate or occupancy of a single unit are diagnostics, never goals ([ADR-011](docs/kb/decisions/adr-011-evaluation-framework.md) ⑥).
- **Knowledge Base Root**: `docs/kb/`
- **Primary Google Drive Source**: `本地推理引擎研发资料` (`1lTLFEP6lAkLHRUUQgHMHPXjDmONOUlPw`)
  - `docs/` folder ID: `1-EEdcP0NPmVq8WnrLhKsRItV_LY5HQ5v` → maps to `docs/kb/docs/`
  - `thesis/` folder ID: `14sczMDUxheul2rJYZB2HS8nP9GhXavXQ` → maps to `docs/kb/thesis/notes/` (Markdown summaries) & `docs/kb/thesis/raw/` (gitignored PDFs)

- **Development Plan**: [`docs/dev/development-plan.md`](docs/dev/development-plan.md) — BaseRT-blueprint architecture (C++20 engine + C ABI + Rust frontend), resource profiles (`dedicated` / `companion`), model decoupling, phased milestones.
- **Handoffs**: [`docs/dev/handoffs/`](docs/dev/handoffs/) — dated session snapshots (`YYYY-MM-DD-<topic>.md`). **When resuming work, read the newest one first.**
- **Development Conventions**: [`docs/dev/development-conventions.md`](docs/dev/development-conventions.md) — **mandatory** repo layout, persistent vs. temporary file rules (`.scratch/`, `build/`, `$SYDRIX_HOME`), naming, code/doc/test standards, agent behavior rules.
- **Extending & Porting**: [`docs/dev/extending.md`](docs/dev/extending.md) — the one table to edit per extension point (chip, resource profile, dtype, Block, model family, chat format) and how to bring up another Apple Silicon Mac.

---

## 2. How to Query the Knowledge Base

1. **Always read `docs/kb/INDEX.md` first** before scanning `docs/kb/` recursively.
2. Pick only the relevant file(s) from the index table and read them directly.
3. All KB files are standard UTF-8 Markdown with English filenames (`kebab-case.md`) and YAML frontmatter so any model can grep/read them with zero proprietary dependencies.

---

## 3. Directory Ownership & Anti-Overwrite Rules

| Directory | Source | Git Tracked? | Rules |
| :--- | :--- | :--- | :--- |
| `docs/kb/docs/` | Synced from Drive `docs/` | Yes | Treat as Drive mirror + YAML frontmatter. Do not place local-only notes here; they may be overwritten on re-sync. |
| `docs/kb/thesis/notes/` | Summarized from Drive `thesis/` | Yes | Structured Markdown reading notes for papers/PDFs. |
| `docs/kb/thesis/raw/` | Downloaded from Drive `thesis/` | **No** (`.gitignore`) | Local PDF/binary cache only. |
| `docs/kb/decisions/` | Local engineering work | Yes | ADRs, kernel benchmarks, precision audits. Never touched by Drive sync. |
| `docs/dev/` , `docs/specs/` | Local engineering governance | Yes | Plan, conventions, interface/format specs. Outside the KB sync scope; frontmatter per `development-conventions.md` §6. |
| `docs/brand/` | Local design work | Yes | Logo sets (SVG originals + exported PNG); [`docs/brand/README.md`](docs/brand/README.md) names the one in use. Outside the KB sync scope. |

> Paper notes in `docs/kb/thesis/notes/` may also come from papers read outside Drive; mark them `source_drive_id: "local"` and do not add them to `.sync-manifest.json`.
>
> For everything outside `docs/kb/` (source tree layout, temporary files, naming), follow [`docs/dev/development-conventions.md`](docs/dev/development-conventions.md). **Never write scratch/temporary output into the repo root or source directories — use `.scratch/`.**

---

## 4. How to Sync from Google Drive (Gemini & Claude)

Drive sync is **one-way (Drive → Local Repo)** and incremental based on `docs/kb/.sync-manifest.json` (`drive_modified`).

### Option A: Environments with `gdrive` CLI (e.g. Antigravity — Gemini or Claude)
```bash
python3 scripts/sync_kb.py --dry-run   # Preview changes
python3 scripts/sync_kb.py             # Incremental sync with rate-limit backoff
```
After syncing, update `docs/kb/INDEX.md` for any newly added files or updated summaries.

### Option B: Environments with Google Drive MCP / Native Connector (e.g. Claude Code / Claude Desktop)
If `gdrive` CLI is not installed, use your connected Google Drive tool directly:
1. Read `docs/kb/.sync-manifest.json` to get the folder IDs and last known `drive_modified` timestamps.
2. List `docs/` (`1-EEdcP0NPmVq8WnrLhKsRItV_LY5HQ5v`) and `thesis/` (`14sczMDUxheul2rJYZB2HS8nP9GhXavXQ`).
3. For any new or modified file (`modifiedTime != drive_modified`):
   - Export Google Docs to Markdown under `docs/kb/docs/<english-slug>.md` with the YAML frontmatter schema below.
   - For new PDFs in `thesis/`, create/update a Markdown reading note in `docs/kb/thesis/notes/<english-slug>.md`.
4. Update `docs/kb/.sync-manifest.json` (`drive_modified`, `last_synced`, metadata) and `docs/kb/INDEX.md`.

---

## 5. Document & Maintenance Contract

Every Markdown file in `docs/kb/` must start with YAML frontmatter:

```yaml
---
title: "Full Original Title"
slug: "english-kebab-case-slug"
source_drive_id: "<drive_file_id_or_local>"
source_url: "<drive_url_if_applicable>"
source_folder: "docs | thesis | decisions"
drive_modified: "<ISO-8601 UTC timestamp>"
last_synced: "<ISO-8601 local timestamp>"
tags: [tag1, tag2]
summary: "One-sentence summary for INDEX.md"
---
```

**Checklist whenever you add or update any KB file:**
- [ ] Filename is lowercase English `kebab-case.md`.
- [ ] YAML frontmatter is complete and valid.
- [ ] `docs/kb/INDEX.md` table row is added or updated.
- [ ] If synced from Drive, `docs/kb/.sync-manifest.json` is updated with the new `drive_modified` and `last_synced`.
