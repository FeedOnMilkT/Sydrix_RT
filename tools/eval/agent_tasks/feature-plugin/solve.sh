cat > exporters/markdown_format.py <<'EOF'
from exporters.base import Exporter, register


def _cell(value):
    if value is None:
        return ""
    return str(value).replace("|", "\\|").replace("\n", "<br>")


@register
class MarkdownExporter(Exporter):
    name = "markdown"
    extension = "md"

    def render(self, rows):
        columns = self.columns(rows)
        if not columns:
            return "\n"
        lines = [[_cell(c) for c in columns], ["---"] * len(columns)]
        lines += [[_cell(row.get(c)) for c in columns] for row in rows]
        return "".join("| " + " | ".join(line) + " |\n" for line in lines)
EOF
cat > exporters/__init__.py <<'EOF'
from exporters import csv_format, json_format, markdown_format
from exporters.base import FORMATS

__all__ = ["FORMATS", "csv_format", "json_format", "markdown_format"]
EOF
echo '| `markdown` | md | Markdown 表格 |' >> README.md
cat > tests/test_markdown.py <<'EOF'
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from exporters import FORMATS


class Markdown(unittest.TestCase):
    def render(self, rows):
        return FORMATS["markdown"]().render(rows)

    def test_rows(self):
        self.assertEqual(self.render([{"a": 1}, {"a": None}]), "| a |\n| --- |\n| 1 |\n|  |\n")

    def test_special(self):
        self.assertIn("x\\|y<br>z", self.render([{"a": "x|y\nz"}]))

    def test_empty(self):
        self.assertEqual(self.render([]), "\n")


if __name__ == "__main__":
    unittest.main()
EOF
