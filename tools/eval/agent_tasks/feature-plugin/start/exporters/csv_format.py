import csv
import io

from exporters.base import Exporter, register


@register
class CsvExporter(Exporter):
    name = "csv"
    extension = "csv"

    def render(self, rows):
        out = io.StringIO()
        writer = csv.DictWriter(out, self.columns(rows), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return out.getvalue()
