from shop.money import show


def receipt(cart):
    """One line per item, then net, tax and total."""
    rows = [f"{line[0]} x{line[3]}  {show(cart.line_total(line))}" for line in cart.lines]
    net, tax = cart.net(), cart.tax()
    return "\n".join([*rows, f"net {show(net)}", f"tax {show(tax)}", f"total {show(net + tax)}"])
