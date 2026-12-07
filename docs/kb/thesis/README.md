# Thesis & Paper Notes (`docs/kb/thesis/`)

This directory tracks papers, technical reports, and official PDFs sourced from the Google Drive `thesis/` folder (`14sczMDUxheul2rJYZB2HS8nP9GhXavXQ`).

## Layout

- `notes/` — Structured English-named Markdown reading notes (`*.md`) committed to Git so both Gemini and Claude can search and cite them without re-parsing large PDFs.
- `raw/` — Local cache of downloaded PDFs (gitignored except `.gitkeep`).

## Adding a Paper Note

When a new PDF appears in Google Drive `thesis/`:
1. Download to `docs/kb/thesis/raw/<slug>.pdf` (if needed locally).
2. Create `docs/kb/thesis/notes/<slug>.md` with the standard YAML frontmatter (`title`, `source_drive_id`, `source_url`, `source_folder: "thesis"`, `drive_modified`, `last_synced`, `tags`, `summary`).
3. Register the entry in `docs/kb/INDEX.md` and `docs/kb/.sync-manifest.json`.
