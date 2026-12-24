bad = run("git log --reverse --format=%H -S'int(quantity' main -- price.py").stdout.split()[0]
check("the right commit", lambda: read("bad_commit.txt").split() == [bad])
check("still on main", lambda: run("git symbolic-ref --short HEAD").stdout.strip() == "main")
check("history and code are untouched", lambda: run("git rev-list --count main").stdout.strip() == "24"
      and run("git diff HEAD --stat").stdout == "")
