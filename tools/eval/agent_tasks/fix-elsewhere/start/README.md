# shop

计算购物车的金额。金额都是 `Decimal`，单位元，保留两位小数，四舍五入（正好一半时进位）。

- `shop/money.py`：金额的读入和取整，别的模块都用它
- `shop/tax.py`：税
- `shop/cart.py`：购物车和折扣
- `shop/report.py`：小票
