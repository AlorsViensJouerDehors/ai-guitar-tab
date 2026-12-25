#!/usr/bin/env python3
"""Unit tests for the --vote disagreement radar closed-loop (TRUST/CHECK/CONFLICT,
ASCII badges/details, HTML preview highlights, and triage commands)."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

import external_backend as eb  # noqa: E402
import gp_tool as gp_mod  # noqa: E402
import transcribe_notes as tn  # noqa: E402


def _ev(start: float, pitch: int, conf: float = 0.8) -> dict:
    return {
        "start": start,
        "end": start + 0.4,
        "dur": 0.4,
        "pitch": pitch,
        "amp": conf,
        "confidence": conf,
        "bend_semis": 0.0,
    }


class TestVoteDisagreementRadar(unittest.TestCase):
    def test_vote_events_detailed_keeps_disputed_clusters(self):
        sources = {
            "basic-pitch": [_ev(0.0, 64), _ev(1.0, 45), _ev(2.0, 55)],
            "harmonica": [_ev(0.02, 64), _ev(2.02, 55), _ev(3.0, 60)],
            "external": [_ev(0.01, 64), _ev(1.01, 45), _ev(3.5, 67)],
        }
        res = eb.vote_events_detailed(sources, min_votes=2)
        self.assertEqual(res["total_voters"], 3)
        self.assertEqual(res["min_votes"], 2)
        self.assertEqual([e["pitch"] for e in res["accepted"]], [64, 45, 55])
        self.assertEqual(res["accepted"][0]["votes"], 3)
        self.assertEqual(res["accepted"][0]["vote_total"], 3)
        self.assertEqual([e["pitch"] for e in res["disputed"]], [60, 67])
        self.assertEqual(res["disputed"][0]["sources"], ["harmonica"])
        self.assertEqual(res["disputed"][1]["sources"], ["external"])
        # Legacy vote_events stays identical to accepted list
        self.assertEqual(eb.vote_events(sources, min_votes=2), res["accepted"])

    def test_build_vote_radar_tiers_and_triage_commands(self):
        # 120 BPM, 4/4 -> 2.0 sec per bar, bar 1 starts at 0.0s
        # Bar 1 (0-2s): 2 unanimous (3/3), 0 disputed -> TRUST
        # Bar 2 (2-4s): 1 unanimous (3/3), 1 majority (2/3), 0 disputed -> CHECK (agree=0.80? wait: (1+0.6)/2=0.80 -> add 1 disputed or 2 majority -> CHECK)
        # Bar 3 (4-6s): 0 unanimous, 1 majority (2/3), 2 disputed (1/3) -> CONFLICT
        # Bar 4 (6-8s): empty -> EMPTY
        accepted = [
            {**_ev(0.0, 64), "votes": 3, "vote_total": 3, "sources": ["basic-pitch", "external", "harmonica"]},
            {**_ev(0.5, 67), "votes": 3, "vote_total": 3, "sources": ["basic-pitch", "external", "harmonica"]},
            {**_ev(2.0, 60), "votes": 2, "vote_total": 3, "sources": ["basic-pitch", "harmonica"]},
            {**_ev(2.5, 62), "votes": 2, "vote_total": 3, "sources": ["external", "harmonica"]},
            {**_ev(4.0, 52), "votes": 2, "vote_total": 3, "sources": ["basic-pitch", "harmonica"]},
        ]
        disputed = [
            {**_ev(4.0, 57), "votes": 1, "vote_total": 3, "sources": ["harmonica"]},
            {**_ev(4.5, 61), "votes": 1, "vote_total": 3, "sources": ["external"]},
        ]
        radar = tn.build_vote_radar(
            accepted,
            disputed,
            bpm=120.0,
            offset_sec=0.0,
            n_bars=4,
            beats_per_bar=4,
            total_voters=3,
            min_votes=2,
            voters=["basic-pitch", "external", "harmonica"],
            audio_path="guitar.wav",
            bar1_offset_global=0.5,
        )
        self.assertEqual(radar["tier_counts"], {"TRUST": 1, "CHECK": 1, "CONFLICT": 1, "EMPTY": 1})
        self.assertEqual(radar["trust_bars"], [1])
        self.assertEqual(radar["check_bars"], [2])
        self.assertEqual(radar["conflict_bars"], [3])
        self.assertEqual(radar["top_conflict_bars"], [3])

        bar3 = radar["bars"][2]
        self.assertEqual(bar3["tier"], "CONFLICT")
        self.assertEqual(bar3["disputed"], 2)
        self.assertEqual(len(bar3["disputed_notes"]), 2)
        self.assertEqual(bar3["disputed_notes"][0]["note"], "A3")
        self.assertEqual(bar3["disputed_notes"][0]["sources"], ["harmonica"])

        self.assertEqual(len(radar["triage_commands"]), 1)
        triage = radar["triage_commands"][0]
        self.assertEqual(triage["bars"], "3")
        self.assertIn("audio_prep.py listen", triage["listen_cmd"])
        self.assertIn("audio_prep.py chord-probe", triage["chord_probe_cmd"])
        self.assertIn("--bars 3", triage["chord_probe_cmd"])

    def test_attach_ascii_and_preview_surface_vote_disagreements(self):
        accepted = [
            {**_ev(0.0, 64), "votes": 3, "vote_total": 3, "sources": ["basic-pitch", "external", "harmonica"]},
            {**_ev(2.0, 52), "votes": 2, "vote_total": 3, "sources": ["basic-pitch", "harmonica"]},
        ]
        disputed = [
            {**_ev(2.0, 57), "votes": 1, "vote_total": 3, "sources": ["harmonica"]},
            {**_ev(2.5, 60), "votes": 1, "vote_total": 3, "sources": ["external"]},
        ]
        tab = tn.quantize_events_to_tab_json(
            accepted, bpm=120.0, offset_sec=0.0, total_duration_sec=4.0, beats_per_bar=4,
        )
        radar = tn.build_vote_radar(
            accepted, disputed, bpm=120.0, offset_sec=0.0,
            n_bars=len(tab["tracks"][0]["measures"]),
            voters=["basic-pitch", "external", "harmonica"],
        )
        tn.attach_vote_radar_to_tab_json(tab, radar)

        m1, m2 = tab["tracks"][0]["measures"][:2]
        self.assertEqual(m1["vote"]["tier"], "TRUST")
        self.assertEqual(m2["vote"]["tier"], "CONFLICT")
        self.assertTrue(m2.get("uncertain"))
        self.assertEqual(tab["vote_radar"]["conflict_bars"], [2])

        # ASCII output highlights CONFLICT with [!] and lists disputed notes
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "draft.tab.json"
            p.write_text(json.dumps(tab, ensure_ascii=False), encoding="utf-8")
            args = type("Args", (), {
                "file": str(p), "track": 0, "bars": "1-2", "bars_per_line": 4,
            })()
            buf = io.StringIO()
            with redirect_stdout(buf):
                gp_mod.cmd_ascii(args)
            ascii_out = buf.getvalue()
            self.assertIn("M2[!]", ascii_out)
            self.assertIn("Vote Disagreement Radar", ascii_out)
            self.assertIn("A3(harmonica)", ascii_out)
            self.assertIn("C4(external)", ascii_out)

        # HTML preview embeds vote radar badges, filter, and disputed note payloads
        html_out = gp_mod.build_preview_html(tab)
        self.assertIn("voteonly", html_out)
        self.assertIn("CONFLICT", html_out)
        self.assertIn('"disputed_notes"', html_out)
        self.assertIn("harmonica", html_out)


if __name__ == "__main__":
    unittest.main()
