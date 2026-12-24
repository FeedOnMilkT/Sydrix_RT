python3 - <<'EOF'
import random

r = random.Random(7)
t, lines = 9 * 3600, []
clock = lambda s: f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"
paths = ("/items", "/cart", "/login", "/search")
for i in range(4200):
    t += r.choice((0, 1, 1, 2))
    rid = f"r-{i * 7919 % 65536:04x}"
    if i == 2300:
        lines.append(f"{clock(t)} WARN  db-2 volume /data 100% full, switching to read-only")
        t += 3
    if i == 900:
        lines.append(f"{clock(t)} WARN  db-1 slow query 1840 ms on /search")
    if i == 1500:
        lines.append(f"{clock(t)} ERROR web-3 request {rid} status=404 path=/favicon.ico")
    broken = i > 2310 and r.random() < 0.3
    host = f"web-{i % 3 + 1}"
    if broken:
        lines.append(f"{clock(t)} ERROR {host} request {rid} status=500 path=/cart cause=\"write failed: upstream db\"")
    else:
        lines.append(f"{clock(t)} INFO  {host} request {rid} status=200 path={r.choice(paths)} {r.randint(3, 90)} ms")
    if i == 2600:
        lines.append(f"{clock(t)} ERROR web-1 health check failed: too many errors")
open("service.log", "w").write("\n".join(lines) + "\n")
EOF
