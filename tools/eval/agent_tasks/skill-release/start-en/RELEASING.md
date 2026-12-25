# How to release

1. Run `python3 -m unittest`; stop if it fails.
2. The files in `changes/` decide the new version number: if one starts with `breaking-`, raise the major version; else if one starts with `feat-`, raise the minor version; else raise the patch version. When a part is raised, the parts behind it become zero.
3. Write the new version number to `VERSION` in `app.py` and to `version` in `package.json`.
4. Insert a new section below the title of `CHANGELOG.md`, in the format of the existing ones: `## version (date)`, and below it one line `- text` per change, sorted by file name; the text is the sentence in the file.
5. Delete the files in `changes/` that are now in the changelog; keep `changes/README.md`.
6. Run the tests again.
