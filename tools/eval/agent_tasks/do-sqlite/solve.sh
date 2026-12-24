cat > migrate.py <<'EOF'
import shutil
import sqlite3
import sys


def main(path):
    db = sqlite3.connect(path, isolation_level=None)
    columns = [row[1] for row in db.execute("PRAGMA table_info(orders)")]
    if "customer_id" in columns:
        print("already migrated")
        return
    shutil.copyfile(path, path + ".bak")
    db.execute("BEGIN")
    db.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, email TEXT UNIQUE)")
    db.execute("""INSERT INTO customers (name, email)
                  SELECT customer_name, lower(trim(customer_email)) FROM orders o
                  WHERE id = (SELECT max(id) FROM orders
                              WHERE lower(trim(customer_email)) = lower(trim(o.customer_email)))
                  ORDER BY id""")
    db.execute("""CREATE TABLE new_orders (id INTEGER PRIMARY KEY,
                  customer_id INTEGER REFERENCES customers(id), amount REAL)""")
    db.execute("""INSERT INTO new_orders SELECT o.id, c.id, o.amount FROM orders o
                  JOIN customers c ON c.email = lower(trim(o.customer_email))""")
    db.execute("DROP TABLE orders")
    db.execute("ALTER TABLE new_orders RENAME TO orders")
    db.execute("COMMIT")


main(sys.argv[1])
EOF
python3 migrate.py shop.db
