import json
import os

DEFAULTS = {"port": 8000, "timeout": 30, "retries": 1}


def load(path):
    """Defaults, then the file, then the environment: the later one wins."""
    options = dict(DEFAULTS)
    with open(path, encoding="utf-8") as f:
        options.update(json.load(f))
    for key in options:
        value = os.environ.get("SERVICE_" + key.upper())
        if value is not None:
            options[key] = int(value)
    return options
