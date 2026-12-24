from decimal import Decimal

from shop.money import to_cents

RATES = {"food": Decimal("0.09"), "books": Decimal("0"), "other": Decimal("0.13")}


def tax_of(amount, kind):
    return to_cents(amount * RATES.get(kind, RATES["other"]))
