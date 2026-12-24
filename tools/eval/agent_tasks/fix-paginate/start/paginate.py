"""Splits lists into pages. Pages are counted from 1."""


def page_count(total, size):
    """How many pages `total` items need."""
    if size <= 0:
        raise ValueError("size must be positive")
    return total // size + 1


def page(items, number, size):
    """The items on page `number`; empty behind the last page."""
    if number < 1:
        raise ValueError("pages are counted from 1")
    start = (number - 1) * size
    return items[start:start + size]


def neighbours(number, total, size):
    """The previous and the next page, None where there is none."""
    last = page_count(total, size)
    return (number - 1 if number > 1 else None, number + 1 if number < last else None)
