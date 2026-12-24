#!/usr/bin/env python3
"""Regression tests: optional Beat This! backend conversion + fallback.

The model itself is not exercised (optional user-installed package, weights
not bundled); the pure beats->grid conversion and the dispatch/fallback
contract are.
"""
import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import numpy as np  # noqa: E402
import audio_prep as ap  # noqa: E402


class TestGridFromBeats(unittest.TestCase):
    def test_known_tempo_and_downbeat(self):
        bpm_true, offset = 138.12, 0.143
        beat_dur = 60.0 / bpm_true
        rng = np.random.default_rng(7)
        beats = offset + np.arange(200) * beat_dur + rng.normal(0, 0.004, 200)
        downbeats = beats[::4]
        grid = ap.grid_from_beats_downbeats(beats, downbeats, beats_per_bar=4)
        self.assertAlmostEqual(grid["bpm"], bpm_true, delta=0.15)
        self.assertAlmostEqual(grid["first_downbeat_sec"], offset, delta=0.02)
        self.assertEqual(grid["beat_times"][0], grid["first_downbeat_sec"])
        self.assertEqual(len(grid["downbeat_times"]), 50)
        self.assertLess(grid["tempo_jitter_ms"], 15)

    def test_outlier_beat_rejected(self):
        beats = list(np.arange(40) * 0.5)
        beats[17] += 0.2  # spurious shift
        grid = ap.grid_from_beats_downbeats(beats, beats[::4], beats_per_bar=4)
        self.assertAlmostEqual(grid["bpm"], 120.0, delta=0.5)

    def test_too_few_beats(self):
        with self.assertRaises(ValueError):
            ap.grid_from_beats_downbeats([0.0, 0.5], [0.0])


class TestBackendDispatch(unittest.TestCase):
    def test_librosa_default_unchanged(self):
        grid = ap.select_beat_grid("librosa", lambda: {"bpm": 120.0},
                                   lambda: self.fail("must not be called"))
        self.assertEqual(grid["beat_backend"], "librosa")

    def test_fallback_records_reason(self):
        def boom():
            raise ImportError("beat_this is not installed")
        grid = ap.select_beat_grid("beat-this", lambda: {"bpm": 138.12}, boom)
        self.assertEqual(grid["bpm"], 138.12)
        self.assertEqual(grid["beat_backend"], "librosa")
        self.assertIn("not installed", grid["beat_backend_fallback"])

    def test_success_path(self):
        grid = ap.select_beat_grid("auto", lambda: {"bpm": 1.0},
                                   lambda: {"bpm": 138.0, "beat_backend": "beat-this"})
        self.assertEqual(grid["beat_backend"], "beat-this")

    @unittest.skipIf(importlib.util.find_spec("beat_this") is not None,
                     "beat_this installed; missing-package path not applicable")
    def test_missing_package_message(self):
        with self.assertRaises(ImportError) as ctx:
            ap.estimate_beat_grid_beat_this(Path("song.flac"))
        self.assertIn("pip install beat-this", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
