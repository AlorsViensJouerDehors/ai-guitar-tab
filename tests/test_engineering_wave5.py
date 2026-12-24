#!/usr/bin/env python3
"""Wave-5 engineering fixes: revoice flags, crepe choices, caches,
ORT injection, chord-probe interval load, octave warning gate,
bass octave folding, phrase energy features."""
import argparse
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import numpy as np  # noqa: E402
import audio_prep as ap  # noqa: E402
import fretboard_solver as fs  # noqa: E402
import gp_tool  # noqa: E402
import transcribe_notes as tn  # noqa: E402


def flagged_score(repeat=2):
    # standard tuning: string6 fret0=E2(40) pm, string5 fret2=B2(47) h
    bar = {"beats": [
        {"d": "4", "n": [[6, 0, "pm"], [5, 2, "h"]]},
        {"d": "4", "n": [[6, 3, "b1"]]},
        {"d": "2"},
    ]}
    return {"title": "t", "tempo": 120, "tracks": [{
        "name": "G", "tuning": "standard", "capo": 0,
        "patterns": {"riff": [bar]},
        "arrangement": [{"pattern": "riff", "repeat": repeat}],
    }]}


class TestRevoiceRepeatFlags(unittest.TestCase):
    def test_cross_tuning_repeat_keeps_flags(self):
        # Regression: repeat>=2 + cross-tuning used to drop pm/h/b1 on the
        # second write-back pass over the shared beat dict.
        out = fs.revoice_tab_json(copy.deepcopy(flagged_score(2)),
                                 tuning="drop_d")
        beats = out["tracks"][0]["patterns"]["riff"][0]["beats"]
        flags = sorted(n[2] for b in beats for n in b.get("n", [])
                       if len(n) >= 3)
        self.assertEqual(flags, ["b1", "h", "pm"])
        # pitches preserved under drop_d open strings
        open_p = fs.resolve_tuning("drop_d")
        pitches = sorted(open_p[n[0] - 1] + n[1]
                         for b in beats for n in b.get("n", []))
        self.assertEqual(pitches, [40, 43, 47])

    def test_repeat1_still_keeps_flags(self):
        out = fs.revoice_tab_json(copy.deepcopy(flagged_score(1)),
                                 tuning="eb_standard")
        beats = out["tracks"][0]["patterns"]["riff"][0]["beats"]
        flags = sorted(n[2] for b in beats for n in b.get("n", [])
                       if len(n) >= 3)
        self.assertEqual(flags, ["b1", "h", "pm"])


class TestCrepeModelChoices(unittest.TestCase):
    def test_cli_choices_narrowed(self):
        for script in ("transcribe_notes.py", "tab_pipeline.py"):
            src = (Path(__file__).parent.parent / "scripts" / script).read_text()
            self.assertIn('choices=["tiny", "full"]', src, script)
            self.assertNotIn('"small", "medium", "large"', src, script)

    def test_api_rejects_unknown_model(self):
        with self.assertRaises(ValueError):
            tn.analyze_lead_with_torchcrepe(
                np.zeros(16000, dtype=np.float32), 16000, model="medium")


if __name__ == "__main__":
    unittest.main()
