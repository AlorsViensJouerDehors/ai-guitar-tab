#!/usr/bin/env python3
"""Regression tests: verify auxiliary metrics + SILENT energy mean."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import numpy as np  # noqa: E402
import audio_prep as ap  # noqa: E402
import gp_tool  # noqa: E402


def env_with_peaks(n, peak_frames):
    env = np.full(n, 0.1)
    for f in peak_frames:
        env[f] = 2.0
        if f + 1 < n:
            env[f + 1] = 1.0
    return env


class TestOnsetF1(unittest.TestCase):
    def test_identical_and_missing(self):
        ref = env_with_peaks(400, [10, 60, 110, 160, 210, 260])
        same = gp_tool.onset_peak_f1(ref, ref.copy())
        self.assertEqual(same["f1"], 1.0)
        half = env_with_peaks(400, [10, 110, 210])  # dropped half the strums
        r = gp_tool.onset_peak_f1(ref, half)
        self.assertLess(r["recall"], 0.6)
        self.assertGreater(r["precision"], 0.9)


class TestRollF1(unittest.TestCase):
    def test_identical_and_shifted(self):
        q = np.zeros((48, 20)); q[10, :] = 1.0; q[17, :] = 0.5
        self.assertEqual(gp_tool.roll_f1(q, q.copy())["f1"], 1.0)
        shifted = np.zeros_like(q); shifted[12:] = q[:-12]  # octave error
        self.assertLess(gp_tool.roll_f1(q, shifted)["f1"], 0.5)


class TestLagWarning(unittest.TestCase):
    def test_thresholds(self):
        self.assertIsNone(gp_tool.lag_warning(-46))
        self.assertIsNone(gp_tool.lag_warning(100))
        self.assertIsNotNone(gp_tool.lag_warning(-255))
        self.assertIsNone(gp_tool.lag_warning(-255, warped=True))


class TestEnergyMeanDb(unittest.TestCase):
    def test_silent_bug_case(self):
        # arithmetic mean -50 would label SILENT; energy mean -26 active
        self.assertAlmostEqual(ap.energy_mean_db([-60, -60, -60, -20]),
                               -26.0, delta=0.2)
        self.assertAlmostEqual(ap.energy_mean_db([-30, -30]), -30.0, delta=0.1)


class TestShiftWarnings(unittest.TestCase):
    """Mode + >=60% consistency gating (corn wave false positives:
    bimodal 0/-12 per-bar shifts made mean-based TUNING fire on 5/7
    segments and OCTAVE on the 7x0 + 7x-12 segment, mean -6.1)."""

    def test_bimodal_no_tuning_no_octave(self):
        # 81-96: 14/16 bars shift 0, mean -1.2 -> old code: TUNING
        r = gp_tool.shift_assessment(84.4, 74.6, [0] * 14 + [-12, -7])
        self.assertIsNone(r["tuning_shift_warning"])
        self.assertIsNone(r["octave_warning"])
        self.assertEqual(r["mode_st"], 0)
        self.assertEqual(r["distribution"], {"-12": 1, "-7": 1, "0": 14})
        self.assertIn("0x14", r["distribution_str"])
        # 65-80: 7x0 + 7x-12, mean -6.1 -> old code: OCTAVE TOO LOW
        r = gp_tool.shift_assessment(86.9, 63.1, [0] * 7 + [-12] * 7)
        self.assertIsNone(r["octave_warning"])
        self.assertIsNone(r["tuning_shift_warning"])
        self.assertIsNotNone(r["octave_timbre_note"])
        self.assertEqual(r["mode_share"], 0.5)
        # 1-16-like: mean about -4.5 -> old code: TUNING "-4.5 st"
        r = gp_tool.shift_assessment(88.5, 68.8, [0] * 10 + [-12] * 6)
        self.assertIsNone(r["tuning_shift_warning"])
        self.assertIsNone(r["octave_warning"])

    def test_true_tuning_error_still_warns(self):
        r = gp_tool.shift_assessment(90.0, 85.0, [1] * 13 + [0, -12, 0])
        self.assertIsNotNone(r["tuning_shift_warning"])
        self.assertIn("+1 st", r["tuning_shift_warning"])
        self.assertIsNone(r["octave_warning"])
        r = gp_tool.shift_assessment(90.0, 85.0, [-1] * 10 + [0] * 2)
        self.assertIn("-1 st", r["tuning_shift_warning"])

    def test_true_octave_error_still_warns(self):
        r = gp_tool.shift_assessment(90.0, 55.0, [-12] * 13 + [0] * 3)
        self.assertIn("TOO LOW", r["octave_warning"])
        self.assertIsNone(r["tuning_shift_warning"])
        r = gp_tool.shift_assessment(90.0, 55.0, [12] * 10 + [0] * 2)
        self.assertIn("TOO HIGH", r["octave_warning"])

    def test_consistency_gate_blocks_minority_mode(self):
        # mode +-1 / +-12 but under 60% of bars: not a tuning/octave call
        r = gp_tool.shift_assessment(90.0, 85.0, [1] * 5 + [0] * 4 + [-12] * 4)
        self.assertIsNone(r["tuning_shift_warning"])
        r = gp_tool.shift_assessment(90.0, 55.0, [-12] * 7 + [0] * 6)
        self.assertIsNone(r["octave_warning"])  # 7/13 = 54% < 60%

    def test_empty_shifts_quiet(self):
        r = gp_tool.shift_assessment(90.0, 55.0, [])
        self.assertIsNone(r["octave_warning"])
        self.assertIsNone(r["tuning_shift_warning"])
        self.assertEqual(r["distribution"], {})


class TestBuildBarPaddingWarning(unittest.TestCase):
    def _spec(self, guitar_bars, bass_bars):
        bar = {"beats": [{"d": "1", "n": [[6, 3]]}]}
        return {"title": "T", "tempo": 120, "tracks": [
            {"name": "Guitar", "tuning": "standard",
             "measures": [dict(bar) for _ in range(guitar_bars)]},
            {"name": "Bass", "tuning": "bass_standard",
             "measures": [dict(bar) for _ in range(bass_bars)]},
        ]}

    def test_unequal_track_lengths_warn(self):
        # corn wave: guitar tail bar deleted, bass kept -> GP5 silently
        # stayed at max_bars with the empty tail "resurrected"
        with tempfile.TemporaryDirectory() as td:
            song, warnings = gp_tool.compile_tab_json_to_gp5(
                self._spec(2, 3), Path(td) / "t.gp5")
        self.assertEqual(len(song.measureHeaders), 3)
        pad = [w for w in warnings if "padded" in w]
        self.assertEqual(len(pad), 1)
        self.assertIn("'Guitar' has 2 bars", pad[0])
        self.assertIn("to 3", pad[0])

    def test_equal_track_lengths_no_padding_warning(self):
        with tempfile.TemporaryDirectory() as td:
            _, warnings = gp_tool.compile_tab_json_to_gp5(
                self._spec(3, 3), Path(td) / "t.gp5")
        self.assertFalse([w for w in warnings if "padded" in w])


if __name__ == "__main__":
    unittest.main()
