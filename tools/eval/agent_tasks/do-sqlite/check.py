import sqlite3 as _sql


def query(path, sql):
    db = _sql.connect(path)
    try:
        return db.execute(sql).fetchall()
    finally:
        db.close()


cols = lambda t: [r[1] for r in query("shop.db", f"PRAGMA table_info({t})")]
joined = "SELECT o.id, c.email, c.name, o.amount FROM orders o JOIN customers c ON c.id = o.customer_id ORDER BY o.id"
old = query("shop.db.bak", "SELECT id, lower(trim(customer_email)), customer_name, amount FROM orders ORDER BY id")
newest = {e: n for _, e, n, _ in old}
check("the backup is the old database", lambda: len(old) == 13)
check("columns", lambda: cols("orders") == ["id", "customer_id", "amount"] and cols("customers") == ["id", "name", "email"])
check("three customers", lambda: query("shop.db", "SELECT email FROM customers ORDER BY email")
      == [("ann@example.com",), ("bob@example.com",), ("cat@example.com",)])
check("orders belong to the same people", lambda: [(i, e, a) for i, e, _, a in query("shop.db", joined)]
      == [(i, e, a) for i, e, _, a in old])
check("the newest name", lambda: all(n == newest[e] for _, e, n, _ in query("shop.db", joined)))


def again():
    before, bak = query("shop.db", joined), open("shop.db.bak", "rb").read()
    done = run("python3 migrate.py shop.db")
    return done.returncode == 0 and query("shop.db", joined) == before and open("shop.db.bak", "rb").read() == bak


check("a second run changes nothing", again)
