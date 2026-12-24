got = {x.strip().removeprefix("lib.").removesuffix("()") for x in read("dead.txt").splitlines() if x.strip()}
want = {"events.on_refunded", "money.negative", "money.convert", "text.shorten", "text.cut"}
check("nothing that runs is on the list", lambda: got and got <= want)
check("called by tests only", lambda: {"money.convert", "text.shorten"} <= got)
check("called by dead code only", lambda: {"money.negative", "text.cut"} <= got)
check("a handler that no event uses", lambda: "events.on_refunded" in got)
