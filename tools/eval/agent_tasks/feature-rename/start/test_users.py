import unittest

from greet import greet, greet_all
from users import fetch_user


class Users(unittest.TestCase):
    def test_fetch(self):
        self.assertEqual(fetch_user(2), "bob")
        self.assertIsNone(fetch_user(9))

    def test_greet(self):
        self.assertEqual(greet(1), "Hello, ann!")
        self.assertEqual(len(greet_all()), 3)


if __name__ == "__main__":
    unittest.main()
