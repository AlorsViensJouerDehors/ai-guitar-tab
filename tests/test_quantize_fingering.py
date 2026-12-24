#!/usr/bin/env python3
"""Regression tests: triplet decomposition, multi-grid quantization, barre."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import gp_tool  # noqa: E402
import transcribe_notes as tn  # noqa: E402
from fretboard_solver import solve_fingering  # noqa: E402

BPM = 138.12
BEAT = 60.0 / BPM


def ev(t, pitch=57, dur=0.15, amp=0.8):
    return {"start": t, "end": t + dur, "dur": dur, "pitch": pitch,
            "amp": amp, "bend_semis": 0.0}


def quantize(onsets, multi):
    evs = [ev(t, pitch=45 + (i % 12)) for i, t in enumerate(onsets)]
    return tn.quantize_events_to_tab_json(
        evs, bpm=BPM, offset_sec=0.0, total_duration_sec=4 * BEAT + 0.01,
        multi_grid=multi)


def notes_out(tab):
    return sum(len(b.get("n", []))
               for m in tab["tracks"][0]["measures"] for b in m["beats"]
               if not any(len(n) > 2 and n[2] == "t" for n in b.get("n", [])))


class TestDecompose(unittest.TestCase):
    def test_triplet_exact(self):
        for ticks, expect in [(320, [(8, False, 3, 2)]),
                              (640, [(4, False, 3, 2)]),
                              (160, [(16, False, 3, 2)])]:
            self.assertEqual(gp_tool.decompose_ticks_to_durations(ticks), expect)

    def test_exact_totals_and_plain_preferred(self):
        for ticks in (960, 480, 3840, 800, 1440, 240, 1920):
            parts = gp_tool.decompose_ticks_to_durations(ticks)
            self.assertEqual(
                sum(gp_tool.duration_ticks(*p) for p in parts), ticks)
        self.assertEqual(gp_tool.decompose_ticks_to_durations(960),
                         [(4, False, 1, 1)])


class TestMultiGrid(unittest.TestCase):
    def test_triplet8(self):
        onsets = [b * BEAT + i * BEAT / 3 for b in range(4) for i in range(3)]
        tab = quantize(onsets, multi=True)
        self.assertEqual(tab["tracks"][0]["measures"][0]["grid"], "triplet8")
        self.assertEqual(notes_out(tab), 12)
        durs = {b["d"] for m in tab["tracks"][0]["measures"] for b in m["beats"]}
        self.assertIn("8t", durs)

    def test_triplet16_no_merging(self):
        onsets = [b * BEAT + i * BEAT / 6 for b in range(4) for i in range(6)]
        tab = quantize(onsets, multi=True)
        self.assertEqual(tab["tracks"][0]["measures"][0]["grid"], "triplet16")
        self.assertEqual(notes_out(tab), 24)

    def test_swing8(self):
        onsets = [b * BEAT + x for b in range(4) for x in (0, 2 * BEAT / 3)]
        tab = quantize(onsets, multi=True)
        self.assertIn(tab["tracks"][0]["measures"][0]["grid"],
                      ("swing8", "triplet8"))
        self.assertEqual(notes_out(tab), 8)

    def test_straight_stays_straight_and_default_unchanged(self):
        onsets = [b * BEAT + i * BEAT / 4 for b in range(4) for i in range(4)]
        tab_m = quantize(onsets, multi=True)
        self.assertIn(tab_m["tracks"][0]["measures"][0]["grid"], ("16th", "8th"))
        tab_d = quantize(onsets, multi=False)
        self.assertNotIn("grid", tab_d["tracks"][0]["measures"][0])
        self.assertEqual(notes_out(tab_d), 16)

    def test_triplet_bar_compiles_to_gp5(self):
        onsets = [i * BEAT / 3 for i in range(12)]
        tab = quantize(onsets, multi=True)
        with tempfile.TemporaryDirectory() as td:
            song, _ = gp_tool.compile_tab_json_to_gp5(tab, Path(td) / "t.gp5")
        self.assertEqual(len(song.measureHeaders),
                         len(tab["tracks"][0]["measures"]))


class TestBarre(unittest.TestCase):
    def test_f_barre_shape(self):
        # F major barre 133211: pitches F2 C3 F3 A3 C4 F4
        solved = solve_fingering(
            [{"pitches": [41, 48, 53, 57, 60, 65], "beat_pos": 0.0}])
        frets = sorted(f for _, f in solved[0])
        self.assertEqual(frets, [1, 1, 1, 2, 3, 3])  # 133211


if __name__ == "__main__":
    unittest.main()
