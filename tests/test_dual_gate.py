#!/usr/bin/env python3
"""Dual-guitar gate regression: slot8 feature + stereo strong/weak levels.

Window tuples (bars, slot8 exclusive_frac, slot8 notes/bar, lr_corr,
side/mid dB) are the measured 4-bar windows of the two calibration
songs (exp-dualgtr): ruchang has a true dual-guitar chorus at bars
81-96; corn wave is near-mono single guitar throughout. The gate must
fire strong exactly on 81-96 and nowhere else. Sample size is tiny
(4 positive windows, 1 song) -- these tests pin behaviour, they do
not prove generalisation.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import numpy as np  # noqa: E402
import audio_prep as ap  # noqa: E402
import transcribe_notes as tn  # noqa: E402

RUCHANG = [('1-4', 0.287, 20.0, 0.867, -11.59), ('5-8', 0.346, 20.25, 0.891, -12.42), ('9-12', 0.354, 28.25, 0.867, -11.46), ('13-16', 0.356, 29.5, 0.88, -11.88), ('17-20', 0.306, 24.5, 0.815, -9.91), ('21-24', 0.313, 20.75, 0.835, -10.59), ('25-28', 0.252, 25.75, 0.865, -11.37), ('29-32', 0.363, 20.0, 0.857, -11.18), ('33-36', 0.288, 26.0, 0.872, -11.73), ('37-40', 0.339, 28.0, 0.829, -10.42), ('41-44', 0.292, 24.0, 0.874, -11.85), ('45-48', 0.346, 26.75, 0.869, -11.78), ('49-52', 0.294, 29.75, 0.863, -11.32), ('53-56', 0.295, 22.0, 0.883, -12.05), ('57-60', 0.628, 10.75, 0.806, -9.87), ('61-64', 0.6, 11.25, 0.905, -13.0), ('65-68', 0.28, 23.25, 0.892, -12.5), ('69-72', 0.303, 27.25, 0.865, -11.64), ('73-76', 0.276, 19.0, 0.834, -10.49), ('77-80', 0.368, 23.75, 0.837, -10.63), ('81-84', 0.568, 18.5, 0.209, -1.82), ('85-88', 0.517, 14.5, 0.415, -4.7), ('89-92', 0.709, 19.75, 0.198, -1.72), ('93-96', 0.556, 13.5, 0.389, -4.39), ('97-100', 0.553, 9.5, 0.693, -10.26), ('101-104', 0.528, 9.0, 0.912, -13.56), ('105-107', 0.6, 1.67, 0.941, -15.04)]
CORNWAVE = [('1-4', 0.13, 19.25, 0.964, -17.32), ('5-8', 0.142, 26.5, 0.954, -16.32), ('9-12', 0.13, 27.0, 0.958, -16.72), ('13-16', 0.12, 25.0, 0.954, -16.3), ('17-20', 0.1, 17.5, 0.935, -14.8), ('21-24', 0.238, 21.0, 0.922, -13.97), ('25-28', 0.27, 25.0, 0.925, -14.04), ('29-32', 0.209, 22.75, 0.929, -14.57), ('33-36', 0.167, 21.0, 0.969, -18.23), ('37-40', 0.123, 18.25, 0.974, -18.9), ('41-44', 0.156, 19.25, 0.969, -18.14), ('45-48', 0.188, 20.0, 0.96, -17.02), ('49-52', 0.231, 22.75, 0.925, -14.06), ('53-56', 0.301, 23.25, 0.929, -14.36), ('57-60', 0.187, 22.75, 0.929, -14.3), ('61-64', 0.187, 22.75, 0.933, -14.69), ('65-68', 0.304, 19.75, 0.952, -16.22), ('69-72', 0.254, 17.75, 0.953, -16.31), ('73-76', 0.222, 18.0, 0.952, -16.18), ('77-80', 0.347, 18.75, 0.948, -15.67), ('81-84', 0.154, 16.25, 0.97, -18.19), ('85-88', 0.209, 16.75, 0.965, -17.47), ('89-92', 0.361, 15.25, 0.942, -14.1), ('93-96', 0.373, 14.75, 0.941, -13.96), ('97-100', 0.333, 6.0, 0.949, -14.98), ('101-102', 0.0, 1.0, 0.904, -13.72)]


def levels(rows):
    return {bars: tn.classify_dual_window(excl, dens, corr, side)
            for bars, excl, dens, corr, side in rows}


class TestCalibrationSongs(unittest.TestCase):
    def test_ruchang_strong_exactly_chorus2(self):
        lv = levels(RUCHANG)
        self.assertEqual([b for b, v in lv.items() if v == "strong"],
                         ["81-84", "85-88", "89-92", "93-96"])
        self.assertEqual([b for b, v in lv.items() if v == "weak"], [])

    def test_cornwave_no_fire(self):
        lv = levels(CORNWAVE)
        self.assertTrue(all(v == "none" for v in lv.values()), lv)

    def test_weak_when_stereo_not_strong(self):
        # Exclusive/density pass but centred mix -> weak, never strong.
        self.assertEqual(tn.classify_dual_window(0.6, 20.0, 0.9, -12.0),
                         "weak")
        self.assertEqual(tn.classify_dual_window(0.6, 20.0, None, None),
                         "weak")
        # Stereo strong alone (double-track same part) -> none.
        self.assertEqual(tn.classify_dual_window(0.2, 20.0, 0.3, -3.0),
                         "none")
        # Sparse exclusive (breakdown/outro shape) -> none.
        self.assertEqual(tn.classify_dual_window(0.63, 11.0, 0.3, -3.0),
                         "none")


class TestSlotFeature(unittest.TestCase):
    def test_onset_jitter_absorbed_by_half_beat_slots(self):
        # Same notes both channels, R jittered +90ms (raw +-60ms matching
        # would call them exclusive); slot8 set must call them shared.
        bpm, beat = 120.0, 0.5
        left = [{"start": i * beat / 2, "pitch": 45 + (i % 4)}
                for i in range(64)]  # 8 bars of 8ths
        right = [{"start": e["start"] + 0.09, "pitch": e["pitch"]}
                 for e in left]
        gate = tn.dual_guitar_gate(
            left, right, bpm=bpm, offset_sec=0.0,
            stereo_windows=[{"bars": "1-4", "lr_correlation": 0.3,
                             "side_to_mid_db": -3.0},
                            {"bars": "5-8", "lr_correlation": 0.3,
                             "side_to_mid_db": -3.0}])
        self.assertEqual(gate["feature"], "slot8_0.5beat_set")
        for w in gate["windows"]:
            self.assertEqual(w["exclusive_frac"], 0.0, w)
            self.assertEqual(w["level"], "none", w)


class TestAutoChannelPerWindow(unittest.TestCase):
    def test_short_strong_section_not_diluted(self):
        # Whole-song corr high, one strong window -> both.
        info = {"channels": 2, "lr_correlation": 0.85,
                "side_to_mid_db": -11.0,
                "windows4": [{"bars": "1-4", "lr_correlation": 0.9,
                              "side_to_mid_db": -12.0},
                             {"bars": "81-84", "lr_correlation": 0.21,
                              "side_to_mid_db": -1.8}]}
        self.assertEqual(ap.auto_channel_from_stereo(info), "both")
        info["windows4"] = info["windows4"][:1]
        self.assertEqual(ap.auto_channel_from_stereo(info), "mono")

    def test_old_prep_without_windows_falls_back_global(self):
        self.assertEqual(ap.auto_channel_from_stereo(
            {"channels": 2, "lr_correlation": 0.52,
             "side_to_mid_db": -5.0}), "both")
        self.assertEqual(ap.auto_channel_from_stereo(
            {"channels": 2, "lr_correlation": 0.95,
             "side_to_mid_db": -15.6}), "mono")
        self.assertEqual(ap.auto_channel_from_stereo({"channels": 1}),
                         "mono")

    def test_stereo_window_report_alignment(self):
        sr = 22050
        t = np.arange(sr * 16) / sr  # 8 bars at 120 BPM
        mono = np.stack([np.sin(2 * np.pi * 220 * t)] * 2).astype(np.float32)
        wins = ap.stereo_window_report(mono, sr, bpm=120.0, offset_sec=0.0)
        self.assertEqual([w["bars"] for w in wins], ["1-4", "5-8"])
        self.assertTrue(all(not w["stereo_strong"] for w in wins))
        dual = np.stack([np.sin(2 * np.pi * 220 * t),
                         np.sin(2 * np.pi * 330 * t)]).astype(np.float32)
        wins = ap.stereo_window_report(dual, sr, bpm=120.0, offset_sec=0.0)
        self.assertTrue(all(w["stereo_strong"] for w in wins))


if __name__ == "__main__":
    unittest.main()
