from pathlib import Path as _P

names = lambda d: sorted(p.name for p in _P(d).iterdir()) if _P(d).is_dir() else []
kept, pdf = "IMG_20260402_080000.jpg", "合同 A.pdf"
check("photos of March", lambda: names("photos/2026-03") == ["IMG_20260314_101500.jpg", "IMG_20260331_235959.jpg"])
check("photo of April, one copy", lambda: names("photos/2026-04") == [kept])
check("documents, one copy", lambda: names("docs") == sorted([pdf, "invoice march.pdf"]))
check("the rest stays", lambda: names("inbox") == ["IMG_broken.jpg", "data.csv", "notes.txt"])
check("contents are intact", lambda: read("inbox/notes.txt") == "remember the milk" and read("docs/" + pdf) == "contract")
