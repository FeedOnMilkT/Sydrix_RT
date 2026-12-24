FORMATS = {}


def register(cls):
    """Makes a format available under its `name`."""
    if cls.name in FORMATS:
        raise ValueError(f"format {cls.name} exists already")
    FORMATS[cls.name] = cls
    return cls


class Exporter:
    name = ""
    extension = ""

    def columns(self, rows):
        """Every key of every row, in the order of appearance."""
        return list(dict.fromkeys(k for row in rows for k in row))

    def render(self, rows):
        """The whole text. A row may lack some of the columns."""
        raise NotImplementedError
