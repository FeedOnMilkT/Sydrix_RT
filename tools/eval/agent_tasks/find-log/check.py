import json as _json

lines = read("service.log").splitlines()
first = next(x for x in lines if "status=500" in x)
cause = next(x for x in lines if "read-only" in x)
a = _json.loads(read("answer.json"))
check("the first failed request", lambda: a["request"] == first.split("request ")[1].split()[0])
check("the host of the cause", lambda: a["host"] == "db-2")
check("its time", lambda: a["time"] == cause[:8])
