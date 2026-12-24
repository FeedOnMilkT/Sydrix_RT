from decimal import Decimal


def parse(text):
    """Reads an amount such as '1,234.50'."""
    return Decimal(text.replace(",", ""))


def to_cents(amount):
    """Rounds to two places, as described in the README."""
    return round(amount, 2)


def show(amount):
    return f"{to_cents(amount):,.2f}"
