python3 - <<'EOF'
import sqlite3

db = sqlite3.connect("shop.db")
db.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_name TEXT, customer_email TEXT, amount REAL)")
people = [("Ann Lee", "ann@example.com"), ("Bob", "bob@example.com"), ("ann lee", "Ann@Example.com"),
          ("Cat Wu", "cat@example.com"), ("Ann Lee-Smith", " ann@example.com "), ("Robert", "BOB@example.com")]
order = [0, 1, 3, 2, 1, 3, 4, 0, 5, 3, 4, 5, 3]
db.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)",
               [(100 + 3 * i, *people[p], 10.5 * (i + 1)) for i, p in enumerate(order)])
db.commit()
EOF
