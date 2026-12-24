from lib import money, text


def on_created(value):
    return f"created {text.trim(value)}"


def on_paid(value):
    return f"paid {money.show(value)}"


def on_refunded(value):
    return f"refunded {money.negative(value)}"


def on_default(value):
    return f"ignored {value}"


def dispatch(kind, value):
    handler = globals().get("on_" + kind, on_default)
    return handler(value)
