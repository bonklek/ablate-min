import hashlib
import unittest
from unittest.mock import patch

from weight_class import history, weight_class


class WeightClasses(unittest.TestCase):
    def test_boundaries(self):
        with self.assertRaises(ValueError):
            weight_class(0)
        self.assertEqual(weight_class(1), ("Featherweight", "<600"))
        self.assertEqual(weight_class(599), ("Featherweight", "<600"))
        for lower, name in [(600, "Lightweight"), (800, "Welterweight"),
                            (1000, "Middleweight"), (1200, "Light Heavyweight"),
                            (1400, "Heavyweight"), (1600, "Heavyweight"), (4000, "Heavyweight")]:
            for size in [lower, lower + 199]:
                self.assertEqual(weight_class(size), (name, f"{lower}–{lower + 199}"))

    @patch("weight_class.subprocess.check_output", return_value=b"x" * 599)
    def test_asset_precedence(self, read):
        release = dict(tag_name="v1.0.0", html_url="https://example.org", assets=[])
        self.assertIn("Featherweight", history([release]))
        asset = dict(name="ablate.py", size=600, digest="sha256:other")
        release["assets"].append(asset)
        self.assertIn("Lightweight", history([release]))
        self.assertIn("600 | 599 | asset differs", history([release]))
        asset.update(size=599)
        self.assertIn("asset differs", history([release]))
        asset.update(digest="sha256:" + hashlib.sha256(read.return_value).hexdigest())
        self.assertIn("asset matches tag", history([release]))
