def parse(value):
    return round(float(value) * 100)


def show(value):
    return with_symbol(parse(value))


def with_symbol(cents):
    return f"{cents / 100:.2f} EUR"


def negative(value):
    return with_symbol(-abs(parse(value)))


def convert(value, rate):
    return round(parse(value) * rate)
