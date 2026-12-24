def trim(value):
    return " ".join(value.split())


def title(value):
    return value[:1].upper() + value[1:]


def shorten(value, limit):
    return value if len(value) <= limit else cut(value, limit) + "..."


def cut(value, limit):
    return trim(value)[:limit]
