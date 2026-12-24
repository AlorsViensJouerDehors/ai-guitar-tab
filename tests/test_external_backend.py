#!/usr/bin/env python3
"""External backend protocol v1: mock wrapper through the real subprocess
runner (no shell), validation, preflight/licence guidance, string/fret
preservation into the draft, Beat This! checkpoint validation/strict.
No external model code runs and no weights are downloaded: the mock is
this repo's own script."""
import os
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import external_backend as eb  # noqa: E402
import transcribe_notes as tn  # noqa: E402
import audio_prep as ap  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def make_wav(path: Path, dur: float = 4.0, sr: int = 22050) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"".join(struct.pack("<h", 0)
                                for _ in range(int(dur * sr))))


class TestProtocol(unittest.TestCase):
    def test_mock_end_to_end_no_shell(self):
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "in put.wav"  # space in path: no-shell proof
            make_wav(wav)
            env = {"AI_GUITAR_TAB_TRANSCRIBER_CMD":
                   f"{sys.executable} {SCRIPTS}/mock_external_backend.py "
                   "{input} {output}"}
            evs = eb.run_transcriber_cmd(wav, backend="guitab", env=env)
            self.assertEqual(len(evs), 8)
            self.assertEqual(evs[0]["pitch"], 40)
            self.assertEqual((evs[0]["string"], evs[0]["fret"]), (6, 0))
            for e in evs:  # draft-schema required keys
                for k in ("start", "end", "dur", "pitch", "amp", "bend_semis"):
                    self.assertIn(k, e)

    def test_aliases_velocity_and_filter(self):
        raw = {"protocol": 1, "notes": [
            {"onset": 0.0, "offset": 0.5, "midi": 64, "velocity": 127,
             "instrument": "guitar"},
            {"start": 0.5, "end": 1.0, "pitch": 45, "instrument": "bass"}]}
        evs = eb.normalize_events(raw, backend="muscriptor",
                                  instrument_filter="guitar")
        self.assertEqual(len(evs), 1)
        self.assertEqual(evs[0]["amp"], 1.0)

    def test_validation_errors_are_actionable(self):
        for raw, frag in [
                ([{"start": 1, "end": 0.5, "pitch": 64}], "invalid span"),
                ([{"start": 0, "end": 1, "pitch": 200}], "outside MIDI"),
                ([{"start": 0, "end": 1, "pitch": 64.5}], "not an integer"),
                ([{"start": 0, "end": 1}], "start/end/pitch"),
                ([{"start": 0, "end": 1, "pitch": 64, "string": 1}], "together"),
                ([{"start": 0, "end": 1, "pitch": 64, "amp": "loud"}],
                 "non-numeric"),
                ({"protocol": 99, "notes": []}, "unsupported"),
                ("nope", "must be a JSON list")]:
            with self.assertRaises(eb.BackendError) as ctx:
                eb.normalize_events(raw)
            self.assertIn(frag, str(ctx.exception))

    def test_preflight_and_licence_guidance(self):
        pf = eb.preflight("muscriptor", env={})
        self.assertFalse(pf.ok)
        self.assertIn("CC BY-NC", pf.guidance)
        self.assertIn("gated", pf.guidance)
        self.assertIn("hf auth login", pf.guidance)
        pf = eb.preflight("guitab",
                          env={"AI_GUITAR_TAB_TRANSCRIBER_CMD": "x {input}"})
        self.assertFalse(pf.ok)  # missing {output}
        self.assertIn("share-alike", pf.guidance.lower())
        pf = eb.preflight("beat-this", env={}, beat_checkpoint="smal0")
        self.assertFalse(pf.ok)
        self.assertIn("MIT", pf.guidance)
        self.assertTrue(eb.preflight("beat-this", env={},
                                     beat_checkpoint="small0").ok)
        pf = eb.preflight("external",
                          env={"AI_GUITAR_TAB_TRANSCRIBER_CMD":
                               "x {input} {output}"},
                          weights_path="/nonexistent/w.pt")
        self.assertFalse(pf.ok)

    def test_backend_failure_surfaces_stderr(self):
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "a.wav"
            make_wav(wav, 1.0)
            script = Path(td) / "fail.py"
            script.write_text("import sys; sys.stderr.write('boom'); "
                              "sys.exit(3)")
            env = {"AI_GUITAR_TAB_TRANSCRIBER_CMD":
                   f"{sys.executable} {script} {{input}} {{output}}"}
            with self.assertRaises(eb.BackendError) as ctx:
                eb.run_transcriber_cmd(wav, env=env)
            self.assertIn("boom", str(ctx.exception))

    def test_muscriptor_stub_error_has_gated_steps(self):
        # No wrapper configured: stub error, gated steps, no import attempt
        # of any muscriptor package, nothing downloaded.
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(eb.BackendError) as ctx:
                tn.run_external_transcriber(Path("x.wav"), "muscriptor")
        msg = str(ctx.exception)
        self.assertIn("gated", msg)
        self.assertIn("CC BY-NC", msg)
        self.assertIn("AI_GUITAR_TAB_TRANSCRIBER_CMD", msg)

    def test_string_fret_hard_constraint_and_technique_flag(self):
        # Pitch 64 solver-default is string1/fret0; backend says string2/
        # fret5 (59+5=64) with a slide: draft must keep both.
        evs = eb.normalize_events(
            [{"start": 0.0, "end": 0.45, "pitch": 64, "amp": 0.8,
              "string": 2, "fret": 5, "technique": "slide"}],
            backend="guitab")
        draft = tn.quantize_events_to_tab_json(
            evs, bpm=120.0, offset_sec=0.0, total_duration_sec=2.0)
        notes = [n for m in draft["tracks"][0]["measures"]
                 for b in m["beats"] for n in b.get("n", [])]
        self.assertEqual(notes[0][:2], [2, 5])
        self.assertIn("s", notes[0][2])
        # Inconsistent string/fret (open+fret != pitch) falls back to solver
        evs2 = eb.normalize_events(
            [{"start": 0.0, "end": 0.45, "pitch": 64, "amp": 0.8,
              "string": 6, "fret": 0}], backend="guitab")
        draft2 = tn.quantize_events_to_tab_json(
            evs2, bpm=120.0, offset_sec=0.0, total_duration_sec=2.0)
        notes2 = [n for m in draft2["tracks"][0]["measures"]
                  for b in m["beats"] for n in b.get("n", [])]
        self.assertNotEqual(notes2[0][:2], [6, 0])


class TestBeatCheckpointAndStrict(unittest.TestCase):
    def test_checkpoint_validation(self):
        self.assertIsNone(eb.validate_beat_checkpoint("final2"))
        self.assertIsNotNone(eb.validate_beat_checkpoint("final3"))
        self.assertIsNotNone(eb.validate_beat_checkpoint("/nope/x.ckpt"))
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "small0.ckpt"
            ckpt.write_bytes(b"x")
            self.assertIsNone(eb.validate_beat_checkpoint(str(ckpt)))

    def test_strict_propagates_explicit_failure_only(self):
        def boom():
            raise ImportError("beat_this is not installed")
        with self.assertRaises(ImportError):
            ap.select_beat_grid("beat-this", lambda: {"bpm": 1.0}, boom,
                                strict=True)
        # auto still falls back even when strict
        grid = ap.select_beat_grid("auto", lambda: {"bpm": 120.0}, boom,
                                   strict=True)
        self.assertEqual(grid["beat_backend"], "librosa")
        self.assertIn("beat_backend_fallback", grid)

    def test_downbeat_spacing_warning(self):
        import numpy as np
        beats = list(np.arange(80) * 0.5)          # 120 BPM
        downbeats = list(np.arange(0, 80, 3) * 0.5)  # 3-beat spacing, 4/4
        grid = ap.grid_from_beats_downbeats(beats, downbeats,
                                            beats_per_bar=4)
        self.assertIn("downbeat_spacing_warning", grid)
        grid_ok = ap.grid_from_beats_downbeats(
            beats, list(np.arange(0, 80, 4) * 0.5), beats_per_bar=4)
        self.assertNotIn("downbeat_spacing_warning", grid_ok)


if __name__ == "__main__":
    unittest.main()


class TestHarmonicaAndVote(unittest.TestCase):
    def test_harmonica_registry_and_licence_guidance(self):
        info = eb.BACKENDS["harmonica"]
        self.assertFalse(info.weights_bundled)
        pf = eb.preflight("harmonica", env={})
        self.assertFalse(pf.ok)
        self.assertIn("AI_GUITAR_TAB_HARMONICA_CMD", pf.problems[0])
        self.assertIn("non-commercial", pf.guidance)
        self.assertIn("never bundles", pf.guidance)
        # generic template still accepted as fallback
        pf = eb.preflight("harmonica", env={
            "AI_GUITAR_TAB_TRANSCRIBER_CMD": "x {input} {output}"})
        self.assertTrue(pf.ok)

    def test_harmonica_model_size_validation(self):
        env = {"AI_GUITAR_TAB_HARMONICA_CMD": "x {input} {output}"}
        self.assertTrue(eb.preflight("harmonica", env=env,
                                     model_size="medium").ok)
        self.assertTrue(eb.preflight("harmonica", env=env,
                                     model_size="large").ok)
        pf = eb.preflight("harmonica", env=env, model_size="small")
        self.assertFalse(pf.ok)
        self.assertIn("medium", pf.problems[0])

    def test_per_backend_cmd_env_var(self):
        # --vote needs distinct wrappers side by side
        env = {"AI_GUITAR_TAB_HARMONICA_CMD": "h {input} {output}",
               "AI_GUITAR_TAB_EXTERNAL_CMD": "e {input} {output}",
               "AI_GUITAR_TAB_TRANSCRIBER_CMD": "g {input} {output}"}
        self.assertEqual(eb.resolve_cmd_template("harmonica", env)[0],
                         "h {input} {output}")
        self.assertEqual(eb.resolve_cmd_template("external", env)[0],
                         "e {input} {output}")
        self.assertEqual(eb.resolve_cmd_template("guitab", env)[0],
                         "g {input} {output}")  # generic fallback

    def test_harmonica_mock_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "a.wav"
            make_wav(wav)
            env = {"AI_GUITAR_TAB_HARMONICA_CMD":
                   f"{sys.executable} {SCRIPTS}/mock_external_backend.py "
                   "{input} {output}"}
            evs = eb.run_transcriber_cmd(wav, backend="harmonica", env=env)
            self.assertEqual(len(evs), 8)
            self.assertEqual(evs[0]["sources"], ["harmonica"])

    def test_vote_two_of_three(self):
        def ev(start, pitch, conf=0.8):
            return {"start": start, "end": start + 0.4, "dur": 0.4,
                    "pitch": pitch, "amp": conf, "confidence": conf,
                    "bend_semis": 0.0}
        sources = {
            "basic-pitch": [ev(0.0, 64), ev(1.0, 45)],
            "harmonica": [ev(0.03, 64), ev(2.0, 50)],
            "external": [ev(0.01, 64), ev(1.02, 45)],
        }
        out = eb.vote_events(sources, min_votes=2)
        # 64 backed by all three, 45 by two, 50 by one -> dropped
        self.assertEqual([e["pitch"] for e in out], [64, 45])
        self.assertEqual(out[0]["votes"], 3)
        self.assertEqual(out[1]["sources"], ["basic-pitch", "external"])
        # same source twice in a cluster must not self-vote
        dup = {"a": [ev(0.0, 64), ev(0.02, 64)], "b": [ev(5.0, 40)]}
        self.assertEqual(eb.vote_events(dup, min_votes=2), [])
