#!/usr/bin/env python3
"""Regression tests: verify auxiliary metrics + SILENT energy mean."""
import sys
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


if __name__ == "__main__":
    unittest.main()
