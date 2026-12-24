#!/usr/bin/env python3
"""Regression tests: single-file HTML preview generator."""
import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gp_tool  # noqa: E402
from test_export import SPEC  # noqa: E402


class TestPreview(unittest.TestCase):
    def test_embedded_data_and_no_external_refs(self):
        html = gp_tool.build_preview_html(SPEC)
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)
        m = re.search(r"const SPEC = (\{.*?\});\nlet actx", html, re.S)
        self.assertIsNotNone(m)
        data = json.loads(m.group(1))
        self.assertEqual(len(data["tracks"]), 2)
        self.assertEqual(data["tracks"][0]["tuning"], [64, 59, 55, 50, 45, 40])
        self.assertEqual(data["tracks"][1]["tuning"], [43, 38, 33, 28])
        self.assertEqual(data["tracks"][0]["capo"], 2)
        bar1 = data["tracks"][0]["measures"][0]
        self.assertEqual(bar1["section"], "Intro")
        self.assertEqual(bar1["confidence"], 0.9)
        self.assertEqual(bar1["chords"], [[0.0, "F#m7"]])
        # triplet beat durations precomputed in beats
        self.assertAlmostEqual(bar1["beats"][1]["d"], 1 / 3, places=5)
        # bend flag carried for display marker
        self.assertEqual(bar1["beats"][2]["n"][0][2], 1)

    def test_script_breakout_escaped(self):
        evil = json.loads(json.dumps(SPEC))
        evil["title"] = "</script><script>alert(1)</script>"
        html = gp_tool.build_preview_html(evil)
        self.assertEqual(html.count("</script>"), 1)  # only the real closing tag
        self.assertIn("&lt;/script&gt;", html)

    def test_controls_present(self):
        html = gp_tool.build_preview_html(SPEC)
        for token in ('id="lowonly"', 'id="lowth"', 'id="tempo"', 'id="playAll"',
                      'id="clickAll"', "ksBuffer", "confColor"):
            self.assertIn(token, html)


if __name__ == "__main__":
    unittest.main()
