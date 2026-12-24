from decimal import Decimal

from shop.money import parse, to_cents
from shop.tax import tax_of


class Cart:
    def __init__(self, discount_percent=0):
        self.lines = []
        self.discount_percent = Decimal(discount_percent)

    def add(self, name, price, kind="other", count=1):
        self.lines.append((name, parse(price), kind, count))

    def line_total(self, line):
        _, price, _, count = line
        return to_cents(price * count * (100 - self.discount_percent) / 100)

    def net(self):
        return sum((self.line_total(x) for x in self.lines), Decimal(0))

    def tax(self):
        return sum((tax_of(self.line_total(x), x[2]) for x in self.lines), Decimal(0))
