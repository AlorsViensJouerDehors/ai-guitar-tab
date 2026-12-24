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
            expected = Path("/some/project").resolve()
            root = ap.resolve_workspace_root(Path("/some/project"))
            self.assertEqual(root, expected)
            root2 = gp_tool.resolve_workspace_root(Path("/some/project"))
            self.assertEqual(root2, expected)

    def test_env_override(self):
        with mock.patch.dict("os.environ",
                             {"AI_GUITAR_TAB_WORKSPACE": "/tmp/ws"}):
            self.assertEqual(ap.resolve_workspace_root(Path("/x")),
                             Path("/tmp/ws").resolve())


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


class TestBasicPitchOrtThreads(unittest.TestCase):
    def test_intra_op_injected(self):
        # Stub basic_pitch.inference.Model + onnxruntime; assert the
        # session is created with intra_op_num_threads=2 and the Model
        # object is assembled for the ONNX backend.
        import types
        calls = {}

        class FakeOpts:
            pass

        class FakeSession:
            def __init__(self, path, sess_options=None, providers=None):
                calls["path"] = path
                calls["intra"] = sess_options.intra_op_num_threads
                calls["providers"] = providers

        fake_ort = types.SimpleNamespace(SessionOptions=FakeOpts,
                                         InferenceSession=FakeSession)

        class FakeModel:
            class MODEL_TYPES:
                ONNX = "onnx"

            def __init__(self, path):
                calls["stock"] = path

        fake_inf = types.SimpleNamespace(Model=FakeModel)
        with mock.patch.dict(sys.modules,
                             {"onnxruntime": fake_ort,
                              "basic_pitch.inference": fake_inf}), \
                mock.patch.dict("os.environ", {}, clear=True):
            m = tn._basic_pitch_model("/tmp/model.onnx", intra_op_threads=2)
        self.assertEqual(calls["intra"], 2)
        self.assertNotIn("stock", calls)
        self.assertEqual(m.model_type, "onnx")
        self.assertIsInstance(m.model, FakeSession)

    def test_env_zero_disables_pinning(self):
        import types
        calls = {}

        class FakeModel:
            class MODEL_TYPES:
                ONNX = "onnx"

            def __init__(self, path):
                calls["stock"] = path

        fake_inf = types.SimpleNamespace(Model=FakeModel)
        with mock.patch.dict(sys.modules,
                             {"basic_pitch.inference": fake_inf}), \
                mock.patch.dict("os.environ",
                                {"AI_GUITAR_TAB_ORT_THREADS": "0"}):
            tn._basic_pitch_model("/tmp/model.onnx", intra_op_threads=2)
        self.assertEqual(calls.get("stock"), "/tmp/model.onnx")


class TestChordProbeIntervalLoad(unittest.TestCase):
    def test_only_target_bars_loaded(self):
        import soundfile as sf
        with tempfile.TemporaryDirectory() as td:
            sr = 22050
            # 64s: E-major-ish chord only in bars 29-32 (56-64s @120bpm)
            y = np.zeros(sr * 64, dtype=np.float32)
            t = np.arange(sr * 8) / sr
            seg = sum(0.2 * np.sin(2 * np.pi * f * t)
                      for f in (82.41, 123.47, 164.81, 207.65))
            y[sr * 56:] = seg.astype(np.float32)
            wav = Path(td) / "g.wav"; sf.write(str(wav), y, sr)
            loads = []
            real_load = ap.load_mono

            def recording_load(path, sr=22050, start=None, end=None):
                loads.append((start, end))
                return real_load(path, sr=sr, start=start, end=end)

            args = argparse.Namespace(
                audio=str(wav), bpm=120.0, beats_per_bar=4,
                bar1_offset=0.0, bars="29,31", beat_range=None,
                roots=None, custom=None, top=5, harmonic_profile="geom",
                bank="full", quality_lambda=0.1, bass_audio=None,
                bass_weight=0.2, beat_times=None, json=True)
            import io, contextlib
            buf = io.StringIO()
            with mock.patch.object(ap, "load_mono", recording_load), \
                    contextlib.redirect_stdout(buf):
                rc = ap.cmd_chord_probe(args)
            self.assertEqual(rc, 0)
            result = json.loads(buf.getvalue())
            self.assertTrue(result["top_chords"])
            # every load is a bounded interval near the target bars,
            # never the whole 64s file
            self.assertTrue(loads)
            for start, end in loads:
                self.assertIsNotNone(start)
                self.assertIsNotNone(end)
                self.assertLess(end - start, 6.0)
                self.assertGreater(start, 50.0)


class TestOctaveWarningGate(unittest.TestCase):
    def test_corn_wave_bright_timbre_no_warning(self):
        # measured false positive: per-bar shifts bimodal 0/-12 (means
        # -4.5..-1.2 by segment); mode is 0, so no octave warning
        for shifts in ([0] * 9 + [-12] * 7, [0] * 14 + [-12, -7],
                       [0] * 16):
            warn, note = gp_tool.octave_assessment(88.5, 68.8, shifts)
            self.assertIsNone(warn, shifts)
            self.assertIsNotNone(note, shifts)

    def test_true_octave_error_warns(self):
        warn, note = gp_tool.octave_assessment(90.0, 55.0, [-12] * 14 + [0] * 2)
        self.assertIn("TOO LOW", warn)
        warn, _ = gp_tool.octave_assessment(90.0, 55.0, [12] * 14 + [0] * 2)
        self.assertIn("TOO HIGH", warn)

    def test_healthy_scores_quiet(self):
        self.assertEqual(gp_tool.octave_assessment(90.0, 82.0, [0] * 16),
                         (None, None))


class TestBassOctaveFolding(unittest.TestCase):
    def ev(self, pitch, amp=0.6):
        return {"start": 0.0, "end": 0.2, "dur": 0.2, "pitch": pitch,
                "amp": amp, "bend_semis": 0.0}

    def test_outliers_folded_median_register_kept(self):
        events = [self.ev(p) for p in (38, 40, 43, 38, 43, 62, 67, 19)]
        out = tn.fold_bass_octaves(events)
        pitches = [e["pitch"] for e in out]
        self.assertEqual(pitches[:5], [38, 40, 43, 38, 43])
        self.assertEqual(pitches[5], 50)   # D4 -> D3
        self.assertEqual(pitches[6], 55)   # folded once into band
        self.assertEqual(pitches[7], 31)   # sub-octave ghost up
        self.assertEqual(out[5]["folded_from"], 62)

    def test_genuine_high_line_untouched(self):
        events = [self.ev(p) for p in (50, 52, 55, 53, 50)]
        out = tn.fold_bass_octaves(events)
        self.assertEqual([e["pitch"] for e in out], [50, 52, 55, 53, 50])
        self.assertTrue(all("folded_from" not in e for e in out))


class TestPhraseEnergyFeatures(unittest.TestCase):
    def _vec(self, drums_db, guitar_db=-20.0, other_db=-25.0):
        bar_vec = np.zeros(12); bar_vec[2] = 1.0  # same chord every bar
        p_bars = [{"guitar_db": guitar_db, "other_db": other_db,
                   "drums_db": drums_db}] * 4
        return ap.phrase_feature_vector([bar_vec] * 4, p_bars)

    def test_drums_entry_splits_same_chroma(self):
        intro = self._vec(drums_db=-64.0)
        verse = self._vec(drums_db=-21.0)
        self.assertLess(float(np.dot(intro, verse)), 0.86)

    def test_same_section_still_matches(self):
        a = self._vec(drums_db=-21.0)
        b = self._vec(drums_db=-24.0, guitar_db=-23.0)
        self.assertGreaterEqual(float(np.dot(a, b)), 0.86)
        c = self._vec(drums_db=-64.0)
        d = self._vec(drums_db=-60.0, guitar_db=-22.0)
        self.assertGreaterEqual(float(np.dot(c, d)), 0.86)


class TestRequirementsSplit(unittest.TestCase):
    def test_split_files(self):
        root = Path(__file__).parent.parent
        names = ["core", "dsp", "transcribe", "separation", "f0",
                 "optional"]
        texts = {}
        for n in names:
            f = root / f"requirements-{n}.txt"
            self.assertTrue(f.exists(), f)
            texts[n] = f.read_text()
        full = (root / "requirements.txt").read_text()
        for n in names[:-1]:  # full = all but optional
            self.assertIn(f"-r requirements-{n}.txt", full)
        self.assertNotIn("requirements-optional", full.split("#")[-1]
                         .replace("except requirements-optional.txt", ""))
        joined = "\n".join(texts.values()) + full
        self.assertNotIn("\ntorchaudio", joined)
        self.assertIn("basic-pitch[onnx]", texts["transcribe"])
        self.assertIn("static-ffmpeg", texts["optional"])
        self.assertNotIn("static-ffmpeg", texts["core"] + texts["dsp"])
        self.assertIn("PyGuitarPro", texts["core"])
