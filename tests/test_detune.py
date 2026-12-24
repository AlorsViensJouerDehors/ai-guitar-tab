#!/usr/bin/env python3
"""Global detune detection + resample correction (G-route).

Synthetic harmonic chords at known detune are the absolute-accuracy
oracle (measured <=1c); the two reference songs only give delta
precision (baseline tuning unknown), so they are not fixtures here.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import numpy as np  # noqa: E402
import audio_prep as ap  # noqa: E402

SR = 22050


def harmonic_chords(cents: float) -> np.ndarray:
    chords = [[40, 47, 52, 56, 59, 64], [45, 52, 57, 61, 64],
              [50, 57, 62, 66], [43, 50, 55, 59, 62],
              [47, 54, 59, 63], [40, 47, 52, 56, 59, 64]]
    out = []
    for ch in chords * 2:
        seg = np.zeros(int(1.2 * SR), dtype=np.float64)
        for i, midi in enumerate(ch):
            f0 = 440.0 * 2 ** ((midi - 69) / 12) * 2 ** (cents / 1200)
            t = np.arange(int(1.2 * SR)) / SR
            tone = sum((1.0 / k) * np.exp(-2.5 * t) *
                       np.sin(2 * np.pi * k * f0 * t + 0.3 * k)
                       for k in range(1, 9) if k * f0 < SR / 2 - 100)
            s = int(i * 0.03 * SR)
            seg[s:s + len(tone)] += tone[:len(seg) - s]
        out.append(seg)
    y = np.concatenate(out)
    return (y / np.max(np.abs(y)) * 0.8).astype(np.float32)


class TestEstimateDetune(unittest.TestCase):
    def test_known_detunes(self):
        for cents in (0, 32, -43):
            r = ap.estimate_detune(harmonic_chords(cents), sr=SR)
            self.assertAlmostEqual(r["cents"], cents, delta=3.0,
                                   msg=f"true {cents}c -> {r}")
            self.assertGreaterEqual(r["confidence"], 0.40)

    def test_warning_levels(self):
        self.assertEqual(ap.estimate_detune(
            harmonic_chords(32), sr=SR)["level"], "warning")
        amb = ap.estimate_detune(harmonic_chords(-43), sr=SR)
        self.assertEqual(amb["level"], "ambiguous")
        self.assertIn("midpoint", amb["warning"])
        self.assertEqual(ap.estimate_detune(
            harmonic_chords(0), sr=SR)["level"], "ok")

    def test_silence_and_noise_unreliable(self):
        self.assertEqual(ap.estimate_detune(
            np.zeros(SR * 5, dtype=np.float32), sr=SR)["level"],
            "unreliable")
        rng = np.random.default_rng(0)
        noise = (rng.standard_normal(SR * 10) * 0.1).astype(np.float32)
        r = ap.estimate_detune(noise, sr=SR)
        self.assertEqual(r["level"], "unreliable")
        self.assertIsNone(r["warning"])


class TestAssessment(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(ap.detune_assessment(10, 0.7, 4.0)["level"], "ok")
        self.assertEqual(ap.detune_assessment(20, 0.7, 4.0)["level"], "note")
        w = ap.detune_assessment(32, 0.7, 4.0)
        self.assertEqual(w["level"], "warning")
        self.assertIn("--detune-cents 32", w["warning"])
        self.assertEqual(ap.detune_assessment(-44, 0.7, 4.0)["level"],
                         "ambiguous")

    def test_unreliable_never_warns(self):
        for conf, runner in ((0.27, 4.0), (0.7, 1.1), (0.47, 1.37)):
            r = ap.detune_assessment(45, conf, runner)
            self.assertEqual(r["level"], "unreliable")
            self.assertIsNone(r["warning"])

    def test_wrap(self):
        self.assertEqual(ap.wrap_cents(56), -44)
        self.assertEqual(ap.wrap_cents(-56), 44)
        self.assertEqual(ap.wrap_cents(50), 50)
        self.assertEqual(ap.wrap_cents(-50), 50)


class TestCorrection(unittest.TestCase):
    def test_roundtrip_to_zero(self):
        y = harmonic_chords(32)
        est = ap.estimate_detune(y, sr=SR)["cents"]
        corrected, scale = ap.apply_detune_correction(y, SR, est)
        self.assertAlmostEqual(
            ap.estimate_detune(corrected, sr=SR)["cents"], 0.0, delta=3.0)
        self.assertAlmostEqual(scale, 2 ** (-est / 1200), places=6)

    def test_event_time_mapping(self):
        imp = np.zeros(SR * 20, dtype=np.float32)
        imp[10 * SR] = 1.0
        corrected, scale = ap.apply_detune_correction(imp, SR, 40)
        t_peak = int(np.argmax(np.abs(corrected))) / SR
        self.assertAlmostEqual(t_peak * scale, 10.0, delta=0.01)

    def test_range_and_zero(self):
        y = harmonic_chords(0)
        same, scale = ap.apply_detune_correction(y, SR, 0)
        self.assertIs(same, y)
        self.assertEqual(scale, 1.0)
        with self.assertRaises(ValueError):
            ap.apply_detune_correction(y, SR, 101)
        # midpoint flip (-44c reading corrected as +56c) is expressible
        _, scale = ap.apply_detune_correction(y, SR, 56)
        self.assertLess(scale, 1.0)


if __name__ == "__main__":
    unittest.main()
