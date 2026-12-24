#!/usr/bin/env python3
"""Regression tests for the chord-probe layer (stdlib unittest).

Run: PYTHONPATH=.deps:scripts python3 -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import numpy as np  # noqa: E402
import audio_prep as ap  # noqa: E402


class TestBassPcMapping(unittest.TestCase):
    def test_e1_offset(self):
        # Bass CQT fmin=E1 (MIDI 28, pc=4): a pure E1/E2/E3 stack must
        # land on pc 4, not pc 0 (the old +4-semitone bug).
        b = np.zeros(36)
        b[0] = b[12] = b[24] = 1.0  # E1, E2, E3
        pc = ap.bass_pc_energy(b, fmin_midi=28)
        self.assertEqual(int(np.argmax(pc)), 4)
        self.assertAlmostEqual(float(pc[4]), 3.0)

    def test_a1_root(self):
        b = np.zeros(36)
        b[5] = 2.0  # 28+5 = 33 = A1, pc 9
        self.assertEqual(int(np.argmax(ap.bass_pc_energy(b))), 9)


class TestBank(unittest.TestCase):
    def test_no_mislabelled_drop2(self):
        bank = ap._build_exact_octave_chord_bank()
        for e in bank:
            ivs = [m - e["midis"][0] for m in e["midis"]]
            if e["quality"] == "maj":
                self.assertNotIn(11, ivs, e)  # 11 = maj7, not maj
            if e["quality"] == "min":
                self.assertNotIn(10, ivs, e)  # 10 = m7, not min
        # the voicings still exist, under their true qualities
        quals = {(e["quality"], tuple(m - e["midis"][0] for m in e["midis"]))
                 for e in bank}
        self.assertIn(("maj7", (0, 11, 16, 19)), quals)
        self.assertIn(("m7", (0, 10, 15, 19)), quals)

    def test_explicit_root_pc_and_core_bank(self):
        core = ap._build_exact_octave_chord_bank(bank="core")
        self.assertTrue(core)
        self.assertTrue(all(e["quality"] in ap.CORE_QUALITIES for e in core))
        self.assertTrue(all(e["midis"][0] % 12 == e["root_pc"] for e in core))
        full = ap._build_exact_octave_chord_bank()
        self.assertGreater(len(full), len(core))


class TestScoring(unittest.TestCase):
    def _spec_for(self, midis):
        return ap._harmonic_template_48(midis, profile="geom")

    def test_dedup_by_root_quality(self):
        bank = ap._build_exact_octave_chord_bank()
        scored = ap.score_chord_bank(self._spec_for([45, 52, 57, 61, 64]), bank)
        keys = [(s["root_pc"], s["quality"]) for s in scored]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(scored[0]["chord"], "Amaj")

    def test_quality_prior_penalises_extended(self):
        self.assertEqual(ap.quality_prior_factor("maj", 0.1), 1.0)
        self.assertAlmostEqual(ap.quality_prior_factor("maj7", 0.1), 0.9)
        self.assertAlmostEqual(ap.quality_prior_factor("m11", 0.1), 0.84)
        self.assertEqual(ap.quality_prior_factor("m11", 0.0), 1.0)

    def test_soft_bass_prior_shifts_root(self):
        bank = ap._build_exact_octave_chord_bank(bank="core")
        spec = self._spec_for([45, 52, 57, 61, 64])  # A major voicing
        plain = ap.score_chord_bank(spec, bank, bass_dist=None)
        dist = np.zeros(12); dist[9] = 1.0  # bass says A
        boosted = ap.score_chord_bank(spec, bank, bass_dist=dist, bass_weight=0.2)
        a_plain = next(s for s in plain if s["chord"] == "Amaj")
        a_boost = next(s for s in boosted if s["chord"] == "Amaj")
        self.assertAlmostEqual(a_boost["score_pct"], a_plain["score_pct"] * 1.2, delta=0.2)
        self.assertEqual(a_boost["raw_score_pct"], a_plain["raw_score_pct"])

    def test_confidence_tiers(self):
        self.assertEqual(ap.probe_confidence(0.5, 70), "undecidable")
        self.assertEqual(ap.probe_confidence(2.0, 70), "candidate_set")
        self.assertEqual(ap.probe_confidence(5.0, 60), "trustworthy")
        self.assertEqual(ap.probe_confidence(5.0, 50), "candidate_set")

    def test_geom_is_default_profile(self):
        self.assertIn("geom", ap.HARMONIC_PROFILES)
        v = ap._harmonic_template_48([40, 47, 52])
        self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
