import unittest

from paginate import neighbours, page, page_count


class Paginate(unittest.TestCase):
    def test_page(self):
        self.assertEqual(page(list("abcde"), 1, 2), ["a", "b"])
        self.assertEqual(page(list("abcde"), 3, 2), ["e"])
        self.assertEqual(page(list("abcde"), 4, 2), [])

    def test_count(self):
        self.assertEqual(page_count(5, 2), 3)
        self.assertEqual(page_count(4, 2), 2)

    def test_neighbours(self):
        self.assertEqual(neighbours(2, 4, 2), (1, None))


if __name__ == "__main__":
    unittest.main()
