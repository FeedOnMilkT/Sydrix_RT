import unittest

from lib import money, text


class Lib(unittest.TestCase):
    def test_shorten(self):
        self.assertEqual(text.shorten("a  long text", 6), "a long...")

    def test_convert(self):
        self.assertEqual(money.convert("2", 1.5), 300)


if __name__ == "__main__":
    unittest.main()
