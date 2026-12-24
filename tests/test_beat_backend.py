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

    def test_auto_librosa_primary_beat_this_cross_check(self):
        # auto must NOT switch grid source: measured small0 downbeat
        # phase was +2 beats off on both test songs. Librosa stays
        # primary; Beat This! only alarms via beat_cross_check.
        librosa = {"bpm": 138.12, "first_downbeat_sec": 0.1895,
                   "beat_dur_sec": 0.4344, "bar_dur_sec": 1.7376,
                   "beats_per_bar": 4}
        beat_this = {"bpm": 137.99, "first_downbeat_sec": 0.9979,
                     "beat_dur_sec": 0.4348, "bar_dur_sec": 1.7393,
                     "beats_per_bar": 4, "beat_backend": "beat-this"}
        grid = ap.select_beat_grid("auto", lambda: dict(librosa),
                                   lambda: dict(beat_this))
        self.assertEqual(grid["beat_backend"], "librosa")
        self.assertEqual(grid["bpm"], 138.12)
        self.assertIsNotNone(grid["beat_cross_check"]["warning"])
        self.assertIn("phase", grid["beat_cross_check"]["warning"])
        # agreeing second opinion: no alarm
        agree = dict(beat_this, bpm=138.0, first_downbeat_sec=0.20)
        grid = ap.select_beat_grid("auto", lambda: dict(librosa),
                                   lambda: dict(agree))
        self.assertIsNone(grid["beat_cross_check"]["warning"])

    def test_explicit_beat_this_cross_checked_by_librosa(self):
        librosa = {"bpm": 129.99, "first_downbeat_sec": 2.8355,
                   "beat_dur_sec": 0.4616, "bar_dur_sec": 1.8463,
                   "beats_per_bar": 4}
        beat_this = {"bpm": 130.35, "first_downbeat_sec": 2.1222,
                     "beat_dur_sec": 0.4603, "bar_dur_sec": 1.8412,
                     "beats_per_bar": 4, "beat_backend": "beat-this"}
        grid = ap.select_beat_grid("beat-this", lambda: dict(librosa),
                                   lambda: dict(beat_this))
        self.assertEqual(grid["beat_backend"], "beat-this")
        self.assertEqual(grid["bpm"], 130.35)
        self.assertIsNotNone(grid["beat_cross_check"]["warning"])

    @unittest.skipIf(importlib.util.find_spec("beat_this") is not None,
                     "beat_this installed; missing-package path not applicable")
    def test_missing_package_message(self):
        with self.assertRaises(ImportError) as ctx:
            ap.estimate_beat_grid_beat_this(Path("song.flac"))
        self.assertIn("pip install beat-this", str(ctx.exception))


class TestBeatGuardrails(unittest.TestCase):
    """Guardrails from the small0 A/B: half-time grid (69.74 BPM for a
    138 BPM song), +2-beat downbeat phase, 126-239ms phantom jitter."""

    def test_half_time_octave_corrected(self):
        bpm_true = 138.12
        bd = 60.0 / bpm_true
        rng = np.random.default_rng(3)
        # tracker beats every 2 beats, downbeats every bar (+2 phase)
        beats = 1.4 + np.arange(120) * 2 * bd + rng.normal(0, 0.003, 120)
        downbeats = 1.4 + 2 * bd + np.arange(60) * 4 * bd
        grid = ap.grid_from_beats_downbeats(beats, downbeats, beats_per_bar=4,
                                            first_sound_sec=1.38)
        self.assertAlmostEqual(grid["bpm"], bpm_true, delta=0.5)
        corr = grid["beat_octave_correction"]
        self.assertEqual(corr["kind"], "half_time")
        self.assertAlmostEqual(corr["raw_bpm"], bpm_true / 2, delta=0.5)
        self.assertNotIn("downbeat_spacing_warning", grid)
        self.assertLess(grid["tempo_jitter_ms"], 15)

    def test_double_time_octave_corrected(self):
        bd = 0.5  # 120 BPM, tracker beats every half beat
        beats = 0.3 + np.arange(320) * bd / 2
        downbeats = 0.3 + np.arange(40) * 4 * bd
        grid = ap.grid_from_beats_downbeats(beats, downbeats, beats_per_bar=4)
        self.assertAlmostEqual(grid["bpm"], 120.0, delta=0.5)
        self.assertEqual(grid["beat_octave_correction"]["kind"], "double_time")

    def test_anchor_circular_mean_near_first_sound(self):
        # downbeats only start at 6.3s (sparse intro); phase is 0.3 mod
        # 2.0s bar. Anchor must come from the phase, shifted to
        # first_sound -- not downbeats[0].
        beats = 0.3 + np.arange(80) * 0.5
        downbeats = 6.3 + np.arange(15) * 2.0
        grid = ap.grid_from_beats_downbeats(beats, downbeats, beats_per_bar=4,
                                            first_sound_sec=0.35)
        self.assertAlmostEqual(grid["first_downbeat_sec"], 0.3, delta=0.02)
        grid = ap.grid_from_beats_downbeats(beats, downbeats, beats_per_bar=4,
                                            first_sound_sec=4.35)
        self.assertAlmostEqual(grid["first_downbeat_sec"], 4.3, delta=0.02)

    def test_jitter_inlier_ignores_intro_outliers(self):
        rng = np.random.default_rng(5)
        beats = list(0.3 + np.arange(200) * 0.5 + rng.normal(0, 0.003, 200))
        beats += [0.3 + i * 0.5 + 0.13 for i in range(12)]  # intro junk
        grid = ap.grid_from_beats_downbeats(sorted(beats), beats[::4],
                                            beats_per_bar=4)
        self.assertLess(grid["tempo_jitter_ms"], 15)
        self.assertLess(grid["tempo_jitter_inlier_fraction"], 1.0)
        self.assertEqual(grid["tempo_stability"], "rock-steady")

    def test_cross_check_thresholds(self):
        primary = {"bpm": 130.0, "first_downbeat_sec": 2.0,
                   "beat_dur_sec": 60.0 / 130.0, "bar_dur_sec": 240.0 / 130.0,
                   "beats_per_bar": 4}
        bd = primary["beat_dur_sec"]
        # +2 beat phase, BPM agrees: alarm (the measured failure)
        sec = dict(primary, first_downbeat_sec=2.0 + 2 * bd)
        check = ap.beat_grid_cross_check(primary, sec)
        self.assertAlmostEqual(check["phase_diff_beats"], 2.0, delta=0.01)
        self.assertIsNotNone(check["warning"])
        # BPM 2% off, phase agrees: alarm
        sec = dict(primary, bpm=132.6)
        self.assertIsNotNone(ap.beat_grid_cross_check(primary, sec)["warning"])
        # half-beat phase / 0.5% BPM: no alarm
        sec = dict(primary, bpm=130.65, first_downbeat_sec=2.0 + 0.5 * bd)
        self.assertIsNone(ap.beat_grid_cross_check(primary, sec)["warning"])


if __name__ == "__main__":
    unittest.main()
