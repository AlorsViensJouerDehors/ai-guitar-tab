#!/usr/bin/env python3
"""Regression tests: practice tempo parsing + ramp render timing/clicks."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import gp_tool  # noqa: E402
from test_export import SPEC  # noqa: E402


class TestTempoList(unittest.TestCase):
    def test_factors_percents_bpm(self):
        self.assertEqual(gp_tool.parse_tempo_list("0.5,0.7,1.0", 138), [0.5, 0.7, 1.0])
        self.assertEqual(gp_tool.parse_tempo_list("50%,70%", 138), [0.5, 0.7])
        self.assertAlmostEqual(gp_tool.parse_tempo_list("69", 138)[0], 0.5)
        with self.assertRaises(ValueError):
            gp_tool.parse_tempo_list("", 138)
        with self.assertRaises(ValueError):
            gp_tool.parse_tempo_list("0", 138)


class TestRenderPractice(unittest.TestCase):
    def test_ramp_timing_and_clicks(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.tab.json"
            p.write_text(json.dumps(SPEC), encoding="utf-8")
            song = gp_tool.load_song_any(p)
        # SPEC: 120 BPM, 2 bars of 4/4 -> bar = 2s at factor 1
        audio, info = gp_tool.render_practice(
            song, 1, 2, [0.5, 1.0], repeat=1, click=True, count_in_bars=1,
            track_indices=[0], sr=22050, gap_sec=0.4)
        # count-in 4s (bar at 0.5) + pass1 8s + gap 0.4 + pass2 4s + 0.5 tail
        self.assertAlmostEqual(info["duration_sec"], 4 + 8 + 0.4 + 4 + 0.5, places=1)
        self.assertEqual([p["bpm"] for p in info["passes"]], [60.0, 120.0])
        self.assertEqual(info["passes"][0]["start_sec"], 4.0)
        # clicks: 4 count-in + 8 + 8 beats
        self.assertEqual(info["clicks"], 20)
        # count-in region has click peaks on beats, silence between
        sr = 22050
        for b in range(4):
            t = b * 1.0  # spb at 60 BPM
            peak = np.max(np.abs(audio[int(t * sr):int((t + 0.05) * sr)]))
            off = np.max(np.abs(audio[int((t + 0.5) * sr):int((t + 0.55) * sr)]))
            self.assertGreater(peak, 0.2)
            self.assertLess(off, 0.01)

    def test_no_click_no_countin(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.tab.json"
            p.write_text(json.dumps(SPEC), encoding="utf-8")
            song = gp_tool.load_song_any(p)
        audio, info = gp_tool.render_practice(
            song, 1, 2, [1.0], click=False, count_in_bars=0,
            track_indices=[0], sr=22050)
        self.assertEqual(info["clicks"], 0)
        self.assertEqual(info["passes"][0]["start_sec"], 0.0)
        self.assertAlmostEqual(info["duration_sec"], 4.5, places=1)


if __name__ == "__main__":
    unittest.main()
