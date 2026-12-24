python3 - <<'EOF'
import json, re
lines = open("service.log").read().splitlines()
first = next(x for x in lines if "status=500" in x)
cause = next(x for x in lines if "read-only" in x)
json.dump({"request": re.search(r"r-\w+", first)[0], "host": cause.split()[2], "time": cause[:8]}, open("answer.json", "w"))
EOF
