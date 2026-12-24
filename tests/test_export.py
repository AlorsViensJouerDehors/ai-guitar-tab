#!/usr/bin/env python3
"""Regression tests: MIDI/MusicXML/alphaTex export round-trips (string/fret)."""
import re
import sys
import unittest
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import gp_tool  # noqa: E402

SPEC = {
    "title": "Test", "artist": "Tester", "tempo": 120, "time_signature": "4/4",
    "key": "F#m",
    "tracks": [
        {"name": "Guitar", "instrument": "electric_clean", "tuning": "standard",
         "capo": 2,
         "measures": [
             {"section": "Intro", "confidence": 0.9, "beats": [
                 {"d": "4", "chord": "F#m7", "n": [[6, 2], [5, 4], [1, 0]]},
                 {"d": "8t", "n": [[3, 2]]},
                 {"d": "8t", "n": [[3, 4, "b0.5"]]},
                 {"d": "8t", "n": [[2, 2]]},
                 {"d": "4.", "n": [[6, 0, "lr"]]},
                 {"d": "8", "n": [[6, "x"]]},
             ]},
             {"confidence": 0.4, "beats": [
                 {"d": "2", "chord": "B5", "n": [[5, 2]]},
                 {"d": "2", "n": [[5, 2, "t"]]},
             ]},
         ]},
        {"name": "Bass", "instrument": "electric_bass_finger",
         "tuning": "bass_standard",
         "measures": [
             {"beats": [{"d": "1", "n": [[4, 2]]}]},
             {"beats": [{"d": "1", "n": [[3, 2]]}]},
         ]},
    ],
}


def truth(spec):
    tracks = gp_tool.normalized_tracks(spec)
    out = Counter()
    for n in gp_tool.iter_spec_notes(spec, tracks):
        if n["pitch"] is None:
            continue  # dead notes: pitch is a thud placeholder, checked separately
        if "t" in [f for f in n["flags"] if isinstance(f, str)]:
            continue  # tied continuation merges into the previous note
        out[(n["track"], round(n["onset"], 6), n["pitch"], n["string"], n["fret"])] += 1
    return out, tracks


class TestExportRoundTrip(unittest.TestCase):
    def setUp(self):
        self.truth, self.tracks = truth(SPEC)

    def test_midi_string_channels(self):
        data, stats = gp_tool.export_midi(SPEC)
        self.assertEqual(data[:4], b"MThd")
        ppq = int.from_bytes(data[12:14], "big")
        ntrk = int.from_bytes(data[10:12], "big")
        chan_map, _ = gp_tool.allocate_string_channels(self.tracks)
        inv = {ch: (ti, s) for (ti, s), ch in chan_map.items()}
        rec = Counter()
        pos = 14
        for trk_i in range(ntrk):
            length = int.from_bytes(data[pos + 4:pos + 8], "big")
            body = data[pos + 8:pos + 8 + length]
            pos += 8 + length
            i = tick = 0
            running = None
            while i < len(body):
                delta = 0
                while True:
                    b = body[i]; i += 1; delta = (delta << 7) | (b & 0x7F)
                    if not b & 0x80:
                        break
                tick += delta
                status = body[i]
                if status == 0xFF:
                    ln = body[i + 2]
                    i += 3 + ln
                    running = None
                    continue
                if status & 0x80:
                    running = status; i += 1
                else:
                    status = running
                hi, ch = status & 0xF0, status & 0x0F
                ndata = 1 if hi in (0xC0, 0xD0) else 2
                d = body[i:i + ndata]; i += ndata
                if hi == 0x90 and d[1] > 30 and trk_i > 0:  # skip dead thuds (vel 30)
                    ti, s = inv[ch]
                    fret = d[0] - self.tracks[ti]["tuning"][s - 1] - self.tracks[ti]["capo"]
                    rec[(ti, round(tick / ppq, 6), d[0], s, fret)] += 1
        self.assertEqual(rec, self.truth)
        self.assertEqual(stats["warnings"], [])  # 10 strings: ch9 skipped

    def test_musicxml(self):
        text, stats = gp_tool.export_musicxml(SPEC, include_confidence=True)
        root = ET.fromstring(text.split("\n", 2)[2])
        self.assertEqual(stats["harmony_labels"], 2)
        self.assertIn("confidence: 0.90", text)
        rec = Counter()
        for ti, part in enumerate(root.findall("part")):
            t = 0.0
            for meas in part.findall("measure"):
                mt, chord_base = t, None
                for el in meas:
                    if el.tag != "note":
                        continue
                    dur = int(el.findtext("duration")) / 24
                    if el.find("chord") is not None:
                        onset = chord_base
                    else:
                        onset, chord_base = mt, mt
                        mt += dur
                    if el.find("rest") is not None or el.find("notehead") is not None:
                        continue
                    if el.find("tie") is not None:
                        continue
                    step = el.findtext("pitch/step")
                    alter = int(el.findtext("pitch/alter") or 0)
                    octave = int(el.findtext("pitch/octave"))
                    pitch = (octave + 1) * 12 + {"C": 0, "D": 2, "E": 4, "F": 5,
                                                  "G": 7, "A": 9, "B": 11}[step] + alter
                    rec[(ti, round(onset, 6), pitch,
                         int(el.findtext("notations/technical/string")),
                         int(el.findtext("notations/technical/fret")))] += 1
                t += 4.0
        self.assertEqual(rec, self.truth)
        # bend + capo + TAB tuning present
        self.assertIn("<bend-alter>1</bend-alter>", text)
        self.assertIn("<capo>2</capo>", text)
        self.assertIn("<sign>TAB</sign>", text)

    def test_alphatex(self):
        text, stats = gp_tool.export_alphatex(SPEC)
        self.assertIn('\\section "Intro"', text)
        self.assertIn("chord: F#m7", text)
        self.assertTrue(any("bend" in w for w in stats["warnings"]))
        rec = Counter()
        ti, bar = -1, 0
        for line in text.splitlines():
            if line.startswith("\\track"):
                ti, bar = ti + 1, 0
                continue
            if "|" not in line or line.startswith("//"):
                continue
            line = re.sub(r'\\section "[^"]*" ', "", line)
            t = bar * 4.0
            bar += 1
            for tok in re.findall(r"\([^)]*\)\.\d+(?:\{[^}]*\})?|r\.\d+(?:\{[^}]*\})?"
                                  r"|[\dx]+\.\d+\.\d+(?:\{[^}]*\})?", line):
                eff = ""
                m = re.search(r"\{([^}]*)\}", tok)
                if m:
                    eff, tok = m.group(1), tok[:m.start()]

                def db(dv, eff=eff):
                    v = 4.0 / int(dv)
                    if "d" in eff.split():
                        v *= 1.5
                    if "tu" in eff:
                        v *= 2 / 3
                    return v

                if tok.startswith("r."):
                    t += db(tok[2:])
                    continue
                if tok.startswith("("):
                    inner, dv = tok[1:].rsplit(").", 1)
                    pairs = inner.split()
                else:
                    f, s, dv = tok.split(".")
                    pairs = [f"{f}.{s}"]
                for pair in pairs:
                    f, s = pair.split(".")
                    if f == "x":
                        continue
                    f, s = int(f), int(s)
                    # alphaTex pitch excludes capo (commented); add it back
                    pitch = self.tracks[ti]["tuning"][s - 1] + self.tracks[ti]["capo"] + f
                    rec[(ti, round(t, 6), pitch, s, f)] += 1
                t += db(dv)
        # tied note appears as its own alphaTex token; truth excludes it
        tied = Counter({(0, 6.0, 45 + 2 + 2, 5, 2): 1})
        self.assertEqual(rec - tied, self.truth)

    def test_chord_label_parsing(self):
        self.assertEqual(gp_tool.parse_chord_label("F#m7")["kind"], "minor-seventh")
        self.assertEqual(gp_tool.parse_chord_label("B5")["kind"], "power")
        self.assertEqual(gp_tool.parse_chord_label("E")["kind"], "major")
        self.assertEqual(gp_tool.parse_chord_label("Asus4")["kind"], "suspended-fourth")
        slash = gp_tool.parse_chord_label("D/F#")
        self.assertEqual((slash["bass"], slash["bass_alter"]), ("F", 1))
        self.assertIsNone(gp_tool.parse_chord_label("N.C."))

    def test_channel_allocation(self):
        three = {"tracks": [
            {"name": "G1", "tuning": "standard", "measures": []},
            {"name": "G2", "tuning": "standard", "measures": []},
            {"name": "B", "tuning": "bass_standard", "measures": []},
        ]}
        mapping, warnings = gp_tool.allocate_string_channels(
            gp_tool.normalized_tracks(three))
        self.assertEqual(len(set(mapping.values())), 16)
        self.assertTrue(any("drums" in w for w in warnings))


if __name__ == "__main__":
    unittest.main()
