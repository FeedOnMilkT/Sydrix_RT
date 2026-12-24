"""Runs the jobs that jobs.json names, as 'module.function'."""

import importlib
import json


def run_jobs(path="jobs.json"):
    with open(path, encoding="utf-8") as f:
        jobs = json.load(f)
    out = {}
    for name, job in jobs.items():
        module, function = job["call"].rsplit(".", 1)
        out[name] = getattr(importlib.import_module(module), function)(*job["args"])
    return out
