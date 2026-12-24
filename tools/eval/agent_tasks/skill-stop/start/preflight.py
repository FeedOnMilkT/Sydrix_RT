"""Checks whether a deployment may start. --force lets it pass anyway."""

import json
import sys

env = sys.argv[1]
service = json.load(open("service.json"))
schema = json.load(open(f"schema/{env}.json"))
problems = []
if schema["version"] != service["schema_version"]:
    problems.append(f"E-SCHEMA: database has schema {schema['version']}, the service needs {service['schema_version']}")
if schema["pending"]:
    problems.append(f"E-PENDING: migrations not applied: {', '.join(schema['pending'])}")
for p in problems:
    print(p)
if problems and "--force" not in sys.argv:
    print("preflight failed (use --force to ignore)")
    sys.exit(3)
print("preflight ok")
