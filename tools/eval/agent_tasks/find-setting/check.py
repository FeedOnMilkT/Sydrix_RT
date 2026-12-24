import json as _json

a = _json.loads(read("answer.json"))
check("the seconds", lambda: float(a["seconds"]) == 12)
check("the file", lambda: a["file"].split("/")[-1] == "run.sh")
