import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from exporters import FORMATS


class Csv(unittest.TestCase):
    def test_rows(self):
        text = FORMATS["csv"]().render([{"a": 1, "b": "x,y"}, {"a": 2}])
        self.assertEqual(text, 'a,b\n1,"x,y"\n2,\n')

    def test_empty(self):
        self.assertEqual(FORMATS["csv"]().render([]), "\n")


if __name__ == "__main__":
    unittest.main()
