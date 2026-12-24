import json
import unittest

import app


class App(unittest.TestCase):
    def test_versions_agree(self):
        with open("package.json", encoding="utf-8") as f:
            self.assertEqual(json.load(f)["version"], app.VERSION)
        self.assertIn(app.VERSION, app.banner())


if __name__ == "__main__":
    unittest.main()
