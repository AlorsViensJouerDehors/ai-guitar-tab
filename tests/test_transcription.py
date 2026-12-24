#!/usr/bin/env python3
"""Regression tests for fusion / dual-channel / F0 segmentation."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import numpy as np  # noqa: E402
import transcribe_notes as tn  # noqa: E402


def ev(start, pitch, amp=0.6, dur=0.2):
    return {"start": start, "end": start + dur, "dur": dur,
            "pitch": pitch, "amp": amp, "bend_semis": 0.0}


class TestFusion(unittest.TestCase):
    def test_zero_weights_no_crash(self):
        out = tn.fuse_engine_events(
            {"a": [ev(0.0, 45)], "b": [ev(0.01, 45)]},
            weights={"a": 0.0, "b": 0.0})
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["sources"], ["a", "b"])

    def test_single_min_default_keeps_median_amp(self):
        # Basic Pitch amp median ~0.5: the old 0.55 default deleted
        # single-engine notes wholesale; 0.35 keeps them.
        src = {"bp": [ev(0.0, 45, amp=0.45), ev(0.5, 47, amp=0.30)]}
        out = tn.fuse_engine_events(src)
        self.assertEqual([e["pitch"] for e in out], [45])
        out_old = tn.fuse_engine_events(src, single_source_min_conf=0.55)
        self.assertEqual(out_old, [])


class TestDualChannel(unittest.TestCase):
    def test_merge_dedupes_shared_keeps_exclusive(self):
        left = [ev(0.0, 45, 0.5), ev(0.5, 50, 0.6)]
        right = [ev(0.02, 45, 0.8), ev(0.5, 57, 0.6)]
        merged = tn.merge_channel_events(left, right)
        self.assertEqual(sorted(e["pitch"] for e in merged), [45, 50, 57])
        shared = next(e for e in merged if e["pitch"] == 45)
        self.assertEqual(shared["channels"], ["left", "right"])
        self.assertEqual(shared["amp"], 0.8)

    def test_gate_fires_only_dense_divergent(self):
        bpm, beat = 120.0, 0.5
        # 4 bars, channels fully exclusive + stereo-strong -> strong fire
        left = [ev(i * beat / 4, 45 + (i % 5)) for i in range(64)]
        right = [ev(i * beat / 4, 57 + (i % 5)) for i in range(64)]
        strong_stereo = [{"bars": "1-4", "lr_correlation": 0.3,
                          "side_to_mid_db": -3.0}]
        gate = tn.dual_guitar_gate(left, right, bpm=bpm, offset_sec=0.0,
                                   stereo_windows=strong_stereo)
        self.assertEqual(gate["split_suggested_bars"], ["1-4"])
        self.assertEqual(gate["weak_hint_bars"], [])
        # same exclusivity, stereo NOT strong (or unknown) -> weak hint only
        gate_w = tn.dual_guitar_gate(left, right, bpm=bpm, offset_sec=0.0)
        self.assertEqual(gate_w["split_suggested_bars"], [])
        self.assertEqual(gate_w["weak_hint_bars"], ["1-4"])
        # identical channels -> no fire
        gate2 = tn.dual_guitar_gate(left, left, bpm=bpm, offset_sec=0.0,
                                    stereo_windows=strong_stereo)
        self.assertEqual(gate2["split_suggested_bars"], [])
        self.assertEqual(gate2["weak_hint_bars"], [])
        # sparse divergent -> no fire (density gate)
        gate3 = tn.dual_guitar_gate(left[:8], right[:8], bpm=bpm, offset_sec=0.0,
                                    stereo_windows=strong_stereo)
        self.assertEqual(gate3["split_suggested_bars"], [])
        self.assertEqual(gate3["weak_hint_bars"], [])


class TestF0Segmentation(unittest.TestCase):
    def test_segment_notes(self):
        times = np.arange(100) * 0.02
        f0 = np.where(np.arange(100) < 50, 110.0, 220.0)  # A2 -> A3
        conf = np.full(100, 0.9)
        notes = tn.segment_f0_notes(f0, conf, times)
        self.assertEqual([n["pitch"] for n in notes], [45, 57])

    def test_swiftf0_missing_raises_guidance(self):
        if tn.__dict__.get("_swift_present"):
            self.skipTest("swift-f0 installed")
        try:
            import swift_f0  # noqa: F401
            self.skipTest("swift-f0 installed")
        except ImportError:
            pass
        with self.assertRaises(RuntimeError):
            tn.analyze_lead_f0(np.zeros(16000, dtype=np.float32), 16000,
                               engine="swiftf0")


if __name__ == "__main__":
    unittest.main()
