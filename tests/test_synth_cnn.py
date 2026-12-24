#!/usr/bin/env python3
"""Synthetic-CNN interface: default-off, friendly no-weights errors,
mock runner pitch_probs protocol, top-k, per-song calibration.
No real weights, no torch required."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import synth_cnn as sc  # noqa: E402


def mock_runner(stem, windows, weights_path):
    # Deterministic fake: window i favours pitch 40+i (prob .9),
    # its +12 octave harmonic at .75 (the known FP mode), rest .05.
    rows = []
    for i in range(len(windows)):
        row = [0.05] * sc.N_PITCHES
        row[i % sc.N_PITCHES] = 0.9
        if i % sc.N_PITCHES + 12 < sc.N_PITCHES:
            row[i % sc.N_PITCHES + 12] = 0.75
        rows.append(row)
    return rows


GRID = {"bpm": 120.0, "first_downbeat_sec": 0.0}


class TestDefaultOffAndWeights(unittest.TestCase):
    def test_disabled_by_default(self):
        eng = sc.SynthCnnEngine(runner=mock_runner)
        with self.assertRaises(sc.SynthCnnUnavailable) as ctx:
            eng.pitch_probs("guitar.wav", GRID, duration_sec=4.0)
        self.assertIn("default off", str(ctx.exception))

    def test_no_weights_friendly_error(self):
        eng = sc.SynthCnnEngine(enabled=True, env={})
        with self.assertRaises(sc.SynthCnnUnavailable) as ctx:
            eng.pitch_probs("guitar.wav", GRID, duration_sec=4.0)
        msg = str(ctx.exception)
        self.assertIn("no synthetic-CNN weights", msg)
        self.assertIn("must not be redistributed", msg)
        self.assertIn("per-song calibration", msg)

    def test_missing_weights_file_friendly_error(self):
        eng = sc.SynthCnnEngine(enabled=True,
                                weights_path="/nonexistent/model.pt")
        with self.assertRaises(sc.SynthCnnUnavailable) as ctx:
            eng.preflight()
        self.assertIn("not found", str(ctx.exception))
        self.assertIn("nothing is downloaded", str(ctx.exception))

    def test_weights_env_resolution(self):
        with tempfile.TemporaryDirectory() as td:
            w = Path(td) / "mine.pt"
            w.write_bytes(b"fake")
            eng = sc.SynthCnnEngine(
                enabled=True, runner=mock_runner,
                env={sc.WEIGHTS_ENV: str(w)})
            self.assertEqual(eng.weights_path, w)
            eng.preflight()  # must not raise


class TestPitchProbsProtocol(unittest.TestCase):
    def test_mock_runner_end_to_end(self):
        eng = sc.SynthCnnEngine(enabled=True, runner=mock_runner)
        pp = eng.pitch_probs("guitar.wav", GRID, duration_sec=4.0)
        self.assertEqual(pp.n_windows, 9)  # beats at 0..4s, 120 BPM
        self.assertEqual(pp.pitches[0], 40)
        self.assertEqual(pp.pitches[-1], 76)
        self.assertEqual(len(pp.probs[0]), 37)
        top = pp.top_k(0, k=2)
        self.assertEqual(top[0], (40, 0.9))
        self.assertEqual(top[1], (52, 0.75))  # +12 harmonic candidate

    def test_validation_rejects_bad_probs(self):
        with self.assertRaises(ValueError):
            sc.PitchProbs(probs=[[1.5] * 37], window_starts_sec=[0.0])
        with self.assertRaises(ValueError):
            sc.PitchProbs(probs=[[0.5] * 36], window_starts_sec=[0.0])
        with self.assertRaises(ValueError):
            sc.PitchProbs(probs=[[0.5] * 37], window_starts_sec=[0.0, 0.5])

    def test_beat_times_grid(self):
        wins = sc.windows_from_beat_grid({"beat_times": [0.1, 0.6, 1.1]})
        self.assertEqual([w["start_sec"] for w in wins], [0.1, 0.6, 1.1])
        with self.assertRaises(sc.SynthCnnUnavailable):
            sc.windows_from_beat_grid({"bpm": 120.0})


class TestPerSongCalibration(unittest.TestCase):
    def test_threshold_for_target_density(self):
        eng = sc.SynthCnnEngine(enabled=True, runner=mock_runner)
        pp = eng.pitch_probs("guitar.wav", GRID, duration_sec=4.0)
        # Fixed 0.70 keeps 2/window (true + octave FP); calibrating to
        # 1 note/window must raise the threshold above the FP level.
        th_fixed = [len(pp.pitch_set(i, 0.70)) for i in range(pp.n_windows)]
        self.assertTrue(all(n == 2 for n in th_fixed))
        th = sc.threshold_for_target_density(pp, 1.0)
        self.assertGreater(th, 0.75)
        counts = [len(pp.pitch_set(i, th)) for i in range(pp.n_windows)]
        self.assertAlmostEqual(sum(counts) / len(counts), 1.0, delta=0.2)


if __name__ == "__main__":
    unittest.main()
