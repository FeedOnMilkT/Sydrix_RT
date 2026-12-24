import json

from exporters.base import Exporter, register


@register
class JsonExporter(Exporter):
    name = "json"
    extension = "json"

    def render(self, rows):
        return "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
