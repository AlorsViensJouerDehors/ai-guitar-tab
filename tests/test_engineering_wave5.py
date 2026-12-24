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


class TestSeparateCacheSubset(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.audio = Path(self.tmp.name) / "song.flac"
        self.audio.write_bytes(b"fake")
        patcher = mock.patch.object(ap, "CACHE_ROOT",
                                    Path(self.tmp.name) / "stems")
        patcher.start(); self.addCleanup(patcher.stop)
        # pipeline-populated cache: only the 4 pipeline stems
        cache_dir = ap.stem_cache_dir(self.audio, "htdemucs_6s")
        cache_dir.mkdir(parents=True)
        stems = {}
        for name in ap.PIPELINE_STEMS:
            f = cache_dir / f"{name}.wav"; f.write_bytes(b"x")
            stems[name] = str(f)
        (cache_dir / "manifest.json").write_text(json.dumps({"stems": stems}))

    def test_default_hits_pipeline_cache(self):
        m = ap.find_or_separate_stems(self.audio)  # default stems
        self.assertTrue(m["cached"])
        self.assertEqual(set(m["stems"]), set(ap.PIPELINE_STEMS))

    def test_subset_request_hits(self):
        m = ap.find_or_separate_stems(self.audio, stems="guitar,bass")
        self.assertTrue(m["cached"])

    def test_all_still_misses_four_stem_cache(self):
        # explicit --stems all needs vocals/piano: must not pretend hit
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(RuntimeError):
                ap.find_or_separate_stems(self.audio, stems="all",
                                          backend="external")


class TestWorkspaceRoot(unittest.TestCase):
    def test_not_cwd(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            root = ap.resolve_workspace_root(Path("/some/project"))
            self.assertEqual(root, Path("/some/project"))
            root2 = gp_tool.resolve_workspace_root(Path("/some/project"))
            self.assertEqual(root2, Path("/some/project"))

    def test_env_override(self):
        with mock.patch.dict("os.environ",
                             {"AI_GUITAR_TAB_WORKSPACE": "/tmp/ws"}):
            self.assertEqual(ap.resolve_workspace_root(Path("/x")),
                             Path("/tmp/ws"))


class TestPrepCache(unittest.TestCase):
    def test_second_analyze_hits_cache(self):
        import soundfile as sf
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            sr = 22050
            t = np.arange(sr * 8) / sr
            y = (0.3 * np.sin(2 * np.pi * 110 * t)).astype(np.float32)
            # add beat clicks at 120bpm
            for b in np.arange(0.5, 8, 0.5):
                i = int(b * sr); y[i:i + 200] += 0.5
            wav = td / "song.wav"; sf.write(str(wav), y, sr)
            with mock.patch.object(ap, "CACHE_BASE", td / "cache"):
                r1 = ap.analyze_song(wav, no_separate=True)
                self.assertFalse(r1["prep_cached"])
                r2 = ap.analyze_song(wav, no_separate=True)
                self.assertTrue(r2["prep_cached"])
                self.assertEqual(r1["beat_grid"]["bpm"],
                                 r2["beat_grid"]["bpm"])
                # different params -> miss
                r3 = ap.analyze_song(wav, no_separate=True, forced_bpm=90.0)
                self.assertFalse(r3["prep_cached"])
                # opt-out -> miss
                r4 = ap.analyze_song(wav, no_separate=True,
                                     use_prep_cache=False)
                self.assertFalse(r4["prep_cached"])
