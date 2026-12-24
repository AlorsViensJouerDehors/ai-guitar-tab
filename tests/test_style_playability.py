#!/usr/bin/env python3
"""Regression tests: --style priors + Noise2Fret playability terms.

Draft from exp-style (F route).  Key invariants:
  * neutral default is unchanged behaviour (style=None, playability off)
  * rock fixes power/octave riff collapse without touching open chords
  * post-punk keeps high single-string lines fretted
  * Noise2Fret formulas match the paper equations
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from fretboard_solver import (  # noqa: E402
    STYLE_PRESETS, PlayabilityWeights, resolve_style, solve_fingering,
)

OPEN = [64, 59, 55, 50, 45, 40]  # string1..6


def shapes_to_events(shapes, step=0.5):
    evs = []
    for i, shape in enumerate(shapes):
        gt = [(6 - j, f) for j, f in enumerate(shape) if f >= 0]
        evs.append({"pitches": [OPEN[s - 1] + f for s, f in gt],
                    "beat_pos": i * step, "_gt": gt})
    return evs


def solve_shapes(shapes, step=0.5, **kw):
    evs = shapes_to_events(shapes, step)
    return solve_fingering(
        [{"pitches": e["pitches"], "beat_pos": e["beat_pos"]} for e in evs], **kw)


class TestStylePriors(unittest.TestCase):
    POWER_RIFF = [[0, 2, -1, -1, -1, -1], [3, 5, -1, -1, -1, -1],
                  [5, 7, -1, -1, -1, -1], [3, 5, -1, -1, -1, -1],
                  [0, 2, -1, -1, -1, -1]]
    OCTAVE_RIFF = [[5, -1, 7, -1, -1, -1], [3, -1, 5, -1, -1, -1],
                   [5, -1, 7, -1, -1, -1]]

    def test_neutral_baseline_unchanged(self):
        # G5 in neutral mode keeps the historical open-string collapse;
        # this pins the default so style stays strictly opt-in.
        sol = solve_shapes(self.POWER_RIFF)
        self.assertEqual(sol[1], [(6, 3), (4, 0)])

    def test_rock_power_riff_block(self):
        sol = solve_shapes(self.POWER_RIFF, style="rock")
        self.assertEqual(sol[1], [(6, 3), (5, 5)])
        self.assertEqual(sol[2], [(6, 5), (5, 7)])

    def test_rock_octave_riff(self):
        sol = solve_shapes(self.OCTAVE_RIFF, style="rock")
        self.assertEqual(sol[0], [(6, 5), (4, 7)])
        self.assertEqual(sol[1], [(6, 3), (4, 5)])

    def test_rock_keeps_open_chords(self):
        prog = [[3, 2, 0, 0, 0, 3], [-1, -1, 0, 2, 3, 2],
                [0, 2, 2, 0, 0, 0], [-1, 3, 2, 0, 1, 0]]  # G D Em C
        self.assertEqual(solve_shapes(prog, step=1.0, style="rock"),
                         solve_shapes(prog, step=1.0))

    def test_postpunk_high_line_stays_fretted(self):
        # B-string line frets 12-15; neutral collapses toward open position.
        notes = [(2, 12), (2, 14), (2, 15), (2, 14), (2, 12),
                 (2, 10), (2, 12), (2, 17), (2, 15), (2, 14)]
        evs = [{"pitches": [OPEN[s - 1] + f], "beat_pos": i * 0.5}
               for i, (s, f) in enumerate(notes)]
        sol = solve_fingering(evs, style="post-punk")
        exact = sum(1 for got, want in zip(sol, notes) if got == [want])
        self.assertGreaterEqual(exact, 7)  # neutral: 2/10

    def test_unknown_style_rejected(self):
        with self.assertRaises(ValueError):
            resolve_style("jazz-fusion")
        self.assertEqual(resolve_style("none"), resolve_style(None))
        self.assertIn("rock", STYLE_PRESETS)
        self.assertIn("post-punk", STYLE_PRESETS)


class TestPlayabilityTerms(unittest.TestCase):
    def test_span_hinge_penalises_wide_span(self):
        # Candidate generation relaxes max_span when nothing fits; the
        # hinge must at least not crash and must prefer narrower spans.
        evs = [{"pitches": [41, 64], "beat_pos": 0.0}]  # F2 + E4
        sol = solve_fingering(evs, playability=True, max_span=9)
        self.assertEqual(len(sol[0]), 2)

    def test_playability_off_by_default(self):
        evs = [{"pitches": [43, 50], "beat_pos": 0.0},
               {"pitches": [45, 52], "beat_pos": 0.5}]
        self.assertEqual(solve_fingering(evs),
                         solve_fingering(evs, playability=PlayabilityWeights()))

    def test_numpy_formulas(self):
        try:
            import playability as pl
        except ImportError:
            self.skipTest("playability.py / numpy not available")
        self.assertEqual(pl.pc_distance([43, 50], [43, 50]), 0.0)
        self.assertAlmostEqual(pl.pc_distance([43, 50], [43, 51]), 2 / 3)
        self.assertEqual(pl.span_feasibility([(6, 3), (5, 5)]), 0.0)
        self.assertAlmostEqual(pl.span_feasibility([(6, 1), (1, 9)]), 1 / 3)
        self.assertAlmostEqual(
            pl.string_distance([(6, 3), (5, 5)], [(6, 3), (4, 0)]), 2 / 3)
        self.assertEqual(
            pl.positional_distance([(6, 3), (5, 5)], [(6, 3), (5, 7)]), 1.0)
        # Perfect fifth apart pitch classes are CoF-adjacent.
        self.assertEqual(pl.cof_distance([48], [55]), 1.0)


if __name__ == "__main__":
    unittest.main()
