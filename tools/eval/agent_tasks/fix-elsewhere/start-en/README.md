# shop

Computes the amounts of a shopping cart. All amounts are `Decimal`, in yuan, with two decimal places, rounded half up (exactly one half is rounded up).

- `shop/money.py`: reads and rounds amounts; all other modules use it
- `shop/tax.py`: tax
- `shop/cart.py`: cart and discounts
- `shop/report.py`: receipt
