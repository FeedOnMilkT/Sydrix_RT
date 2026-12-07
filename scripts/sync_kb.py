#!/usr/bin/env python3
"""Incremental Google Drive -> docs/kb/ sync helper for Sydrix_RT.

Uses the `gdrive` CLI (readonly commands only) with exponential backoff on rate limits.
If `gdrive` is unavailable (e.g. in an external Claude Code session using Google Drive MCP),
prints the exact manifest and folder IDs so the agent can sync using its native Drive connector.

Usage:
    python3 scripts/sync_kb.py              # Incremental sync (changed/new files only)
    python3 scripts/sync_kb.py --dry-run    # Show what would be synced without writing
    python3 scripts/sync_kb.py --force      # Re-export all files regardless of modifiedTime
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "docs" / "kb" / ".sync-manifest.json"
GOOGLE_DOC_MIME = "application/vnd.google-apps.document"


def slugify(name: str, fallback_id: str) -> str:
    """Create a clean lowercase ASCII slug; fallback to drive ID prefix if non-ASCII."""
    stem = re.sub(r"\.[A-Za-z0-9]{1,5}$", "", name.strip())
    ascii_part = re.sub(r"[^a-zA-Z0-9]+", "-", stem).strip("-").lower()
    if len(ascii_part) >= 4:
        return ascii_part[:64]
    return f"doc-{fallback_id[:10].lower()}"


def run_gdrive(args: list[str], retries: int = 4) -> str:
    """Run a `gdrive readonly ...` command with exponential backoff on transient rate limits."""
    cmd = ["gdrive", "readonly", *args]
    for attempt in range(retries):
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return res.stdout
        err = (res.stderr or res.stdout).strip()
        retryable = any(tok in err for tok in ("rateLimitExceeded", "RATE_LIMIT_EXCEEDED", "429", "Quota exceeded"))
        if retryable and attempt < retries - 1:
            wait = 2 ** (attempt + 1)
            print(f"[retry {attempt + 1}/{retries - 1}] Rate-limited on `{' '.join(args)}`, waiting {wait}s...", file=sys.stderr)
            time.sleep(wait)
            continue
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{err}")
    raise RuntimeError(f"Exhausted retries for: {' '.join(cmd)}")


def format_frontmatter(meta: dict, synced_at: str) -> str:
    tags = ", ".join(meta.get("tags", []))
    lines = [
        "---",
        f'title: "{meta["title"].replace(chr(34), chr(39))}"',
        f'slug: "{meta["slug"]}"',
        f'source_drive_id: "{meta["drive_id"]}"',
        f'source_url: "{meta["source_url"]}"',
        f'source_folder: "{meta["folder"]}"',
        f'drive_modified: "{meta["drive_modified"]}"',
        f'last_synced: "{synced_at}"',
        f"tags: [{tags}]",
        f'summary: "{meta.get("summary", "").replace(chr(34), chr(39))}"',
        "---",
        "",
    ]
    return "\n".join(lines) + "\n"


def now_iso_local() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync Sydrix_RT knowledge base from Google Drive.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect Drive changes without writing files.")
    parser.add_argument("--force", action="store_true", help="Re-sync all files even if modifiedTime matches.")
    args = parser.parse_args()

    if not MANIFEST_PATH.exists():
        print(f"ERROR: Manifest not found at {MANIFEST_PATH}", file=sys.stderr)
        return 1

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    if shutil.which("gdrive") is None:
        print(
            "NOTE: `gdrive` CLI is not on PATH in this environment.\n"
            "If you are running Claude with a Google Drive MCP connector, sync directly using:\n"
            f"  - Root folder:   {manifest['drive_root']['id']} ({manifest['drive_root']['name']})\n"
            f"  - docs/ folder:  {manifest['folders']['docs']['id']} -> docs/kb/docs/\n"
            f"  - thesis/ folder:{manifest['folders']['thesis']['id']} -> docs/kb/thesis/\n"
            f"  - Manifest:      {MANIFEST_PATH}\n"
            "Follow the sync protocol in AGENTS.md.",
            file=sys.stderr,
        )
        return 2

    files_map: dict = manifest.setdefault("files", {})
    synced_at = now_iso_local()
    changed = 0

    for folder_key, folder_cfg in manifest["folders"].items():
        folder_id = folder_cfg["id"]
        raw_json = run_gdrive(["ls", folder_id, "--max", "200", "--json"])
        items = json.loads(raw_json or "[]")
        print(f"[{folder_key}] Found {len(items)} item(s) in Drive folder {folder_id}")

        for item in items:
            file_id = item["id"]
            name = item["name"]
            mime = item.get("mimeType", "")
            modified = item.get("modifiedTime", "")

            if mime == "application/vnd.google-apps.folder":
                continue

            existing = files_map.get(file_id)
            if existing and existing.get("drive_modified") == modified and not args.force:
                print(f"  [skip] {existing['local_path']} (up to date: {modified})")
                continue

            slug = existing["slug"] if existing else slugify(name, file_id)
            if folder_key == "docs":
                rel_path = existing["local_path"] if existing else f"docs/kb/docs/{slug}.md"
            else:
                ext = pathlib.Path(name).suffix.lower() or (".md" if mime == GOOGLE_DOC_MIME else ".pdf")
                rel_path = (
                    existing["local_path"]
                    if existing
                    else (f"docs/kb/thesis/notes/{slug}.md" if mime == GOOGLE_DOC_MIME else f"docs/kb/thesis/raw/{slug}{ext}")
                )

            action = "update" if existing else "new"
            print(f"  [{action}] {name} -> {rel_path} (drive_modified={modified})")
            changed += 1
            if args.dry_run:
                continue

            dst = REPO_ROOT / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)

            source_url = (
                f"https://docs.google.com/document/d/{file_id}"
                if mime == GOOGLE_DOC_MIME
                else f"https://drive.google.com/file/d/{file_id}/view"
            )

            meta = {
                "drive_id": file_id,
                "folder": folder_key,
                "title": name,
                "slug": slug,
                "local_path": rel_path,
                "mime_type": mime,
                "drive_modified": modified,
                "source_url": source_url,
                "tags": existing.get("tags", [folder_key]) if existing else [folder_key],
                "summary": existing.get("summary", "TODO: add summary after sync.") if existing else "TODO: add summary after sync.",
            }

            if mime == GOOGLE_DOC_MIME:
                with tempfile.NamedTemporaryFile(suffix=".md", delete=False) as tmp:
                    tmp_path = pathlib.Path(tmp.name)
                try:
                    run_gdrive(["export", file_id, str(tmp_path), "--format", "md"])
                    body = tmp_path.read_text(encoding="utf-8").rstrip() + "\n"
                finally:
                    tmp_path.unlink(missing_ok=True)
                dst.write_text(format_frontmatter(meta, synced_at) + body, encoding="utf-8")
            else:
                run_gdrive(["download", file_id, "--out", str(dst)])
                if folder_key == "thesis":
                    note_path = REPO_ROOT / "docs" / "kb" / "thesis" / "notes" / f"{slug}.md"
                    if not note_path.exists():
                        note_meta = dict(meta, local_path=f"docs/kb/thesis/notes/{slug}.md")
                        note_stub = (
                            format_frontmatter(note_meta, synced_at)
                            + f"# {name}\n\n"
                            + f"> Raw file cached at `{rel_path}` (gitignored). Summarize key architecture, formulas, and takeaways below.\n"
                        )
                        note_path.write_text(note_stub, encoding="utf-8")

            manifest_entry = {k: v for k, v in meta.items() if k != "drive_id"}
            files_map[file_id] = manifest_entry
            time.sleep(0.5)

    if not args.dry_run and changed > 0:
        manifest["last_synced"] = synced_at
        MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nSynced {changed} file(s). Remember to update docs/kb/INDEX.md for any new files or summary changes.")
    elif args.dry_run:
        print(f"\nDry run complete: {changed} file(s) would be synced.")
    else:
        print("\nKnowledge base is already up to date.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
