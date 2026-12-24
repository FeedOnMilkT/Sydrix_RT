from decimal import Decimal as D

money, tax, cart = load("shop.money"), load("shop.tax"), load("shop.cart")
check("the tests pass", lambda: run("python3 -m unittest discover -q tests").returncode == 0)
check("rounds half up", lambda: [money.to_cents(D(x)) for x in ("0.125", "0.135", "2.345", "1.004")]
      == [D("0.13"), D("0.14"), D("2.35"), D("1.00")])
check("the tax too", lambda: tax.tax_of(D("0.50"), "food") == D("0.05"))
check("and the discount", lambda: (c := cart.Cart(50), c.add("a", "0.25"), c.net())[2] == D("0.13"))
check("still shows thousands", lambda: money.show(D("1234.5")) == "1,234.50")
