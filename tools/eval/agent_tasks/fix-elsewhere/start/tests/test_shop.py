import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from shop.cart import Cart
from shop.report import receipt


class Shop(unittest.TestCase):
    def test_plain(self):
        cart = Cart()
        cart.add("book", "20.00", "books", 2)
        self.assertEqual(cart.net() + cart.tax(), 40)

    def test_receipt(self):
        cart = Cart(discount_percent=50)
        cart.add("tea", "12.25", "food")
        cart.add("pen", "3.00")
        self.assertEqual(
            receipt(cart).splitlines(),
            ["tea x1  6.13", "pen x1  1.50", "net 7.63", "tax 0.75", "total 8.38"],
        )


if __name__ == "__main__":
    unittest.main()
