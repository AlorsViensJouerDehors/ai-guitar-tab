#!/usr/bin/env python3
"""Regression tests: separation cache key includes parameters."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import audio_prep as ap  # noqa: E402


class TestCacheKey(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.audio = Path(self.tmp.name) / "song.flac"
        self.audio.write_bytes(b"fake")
        self.cache = Path(self.tmp.name) / "stems"
        patcher = mock.patch.object(ap, "CACHE_ROOT", self.cache)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_params_change_key(self):
        base = ap.stem_cache_dir(self.audio, "htdemucs_6s")
        self.assertNotEqual(base, ap.stem_cache_dir(
            self.audio, "htdemucs_6s", shifts=2))
        self.assertNotEqual(base, ap.stem_cache_dir(
            self.audio, "htdemucs_6s", overlap=0.5))
        self.assertNotEqual(base, ap.stem_cache_dir(
            self.audio, "htdemucs_6s", segment=7.0))
        self.assertNotEqual(base, ap.stem_cache_dir(
            self.audio, "htdemucs_6s", backend="external"))
        self.assertEqual(base, ap.stem_cache_dir(self.audio, "htdemucs_6s"))

    def _make_legacy(self):
        legacy = ap._legacy_stem_cache_dir(self.audio, "htdemucs_6s")
        legacy.mkdir(parents=True)
        stems = {}
        for name in ("guitar", "bass", "other", "drums"):
            f = legacy / f"{name}.wav"
            f.write_bytes(b"x")
            stems[name] = str(f)
        (legacy / "manifest.json").write_text(json.dumps(
            {"stems": stems, "model": "htdemucs_6s"}))
        return stems

    def test_legacy_adopted_for_defaults_only(self):
        self._make_legacy()
        m = ap.find_or_separate_stems(self.audio, stems="guitar,bass")
        self.assertTrue(m["cached"])
        self.assertTrue(m["adopted_legacy_cache"])
        # Non-default params must NOT silently reuse the legacy stems:
        # external backend without its env template raises on cache miss.
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(RuntimeError):
                ap.find_or_separate_stems(self.audio, stems="guitar",
                                          backend="external")

    def test_auto_backend_resolution_and_registry(self):
        import external_backend as eb
        self.assertIn("roformer-cascade", eb.BACKENDS)
        self.assertIn("unknown", eb.BACKENDS["roformer-cascade"].weights_license.lower())
        with mock.patch.object(ap, "_roformer_cascade_available", return_value=(True, "ok")):
            b, m = ap._resolve_separation_backend("auto", "htdemucs_6s")
            self.assertEqual((b, m), ("roformer-cascade", ap.ROFORMER_CASCADE_MODEL))
        with mock.patch.object(ap, "_roformer_cascade_available", return_value=(False, "no cuda")):
            b, m = ap._resolve_separation_backend("auto", "htdemucs_6s")
            self.assertEqual((b, m), ("demucs", "htdemucs_6s"))
        # Different backend produces distinct cache key
        d_key = ap.stem_cache_dir(self.audio, "htdemucs_6s", backend="demucs")
        r_key = ap.stem_cache_dir(self.audio, ap.ROFORMER_CASCADE_MODEL, backend="roformer-cascade")
        self.assertNotEqual(d_key, r_key)

    def test_roformer_pass2_stem_tag_not_shadowed_by_pass1_other(self):
        # Pass-1 instrumental filenames contain _(Other)_ before the pass-2 stem tag;
        # the parser must pick the final stem tag rather than matching 'other' first.
        cases = {
            "song_(Other)_vocals_mel_band_roformer_(Guitar)_BS-Roformer-SW.wav": "guitar",
            "song_(Other)_vocals_mel_band_roformer_(Bass)_BS-Roformer-SW.wav": "bass",
            "song_(Other)_vocals_mel_band_roformer_(Drums)_BS-Roformer-SW.wav": "drums",
            "song_(Other)_vocals_mel_band_roformer_(Other)_BS-Roformer-SW.wav": "other",
            "song_(Other)_vocals_mel_band_roformer_(Vocals)_BS-Roformer-SW.wav": "vocals",
            "unrelated_file.wav": None,
        }
        for name, expected in cases.items():
            self.assertEqual(ap._extract_roformer_stem_name(name), expected, msg=name)


if __name__ == "__main__":
    unittest.main()
