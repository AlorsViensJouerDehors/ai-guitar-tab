#!/usr/bin/env python3
"""
Guitar Pro 5 (.gp5) Engineering Toolkit for ai-guitar-tab.

Subcommands:
  inspect  <file.gp3/.gp4/.gp5>  Parse & summarize a GP file, optionally export editable tab.json
  ascii    <file.gp5|tab.json>   Render crisp 6-line (or 4-line bass) ASCII tablature
  build    <tab.json> -o <.gp5>  Compile declarative tab.json (patterns+arrangement or measures) -> valid .gp5
  validate <file.gp5>            Verify round-trip parse, bar durations, string/fret bounds & TuxGuitar safety
  render   <file.gp5|tab.json>   Synthesize WAV via FluidSynth + SoundFont (.sf2) (with built-in plucked-string fallback)
  verify   <file.gp5|tab.json>   Score 12-bin Chroma + 48-bin Octave-CQT + Onset vs reference audio + Stereo L/R A/B WAV
  export   <file.gp5|tab.json>   Export MIDI (string-per-channel) / MusicXML / alphaTex, zero new deps
  preview  <file.gp5|tab.json>   Single-file HTML preview (confidence bars, click-to-play KS synth)
  practice <file.gp5|tab.json>   Slow-practice WAV: bar range x tempo list/ramp + click + count-in
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

import guitarpro as gp

# DSP stack (librosa/soundfile/numpy) is imported lazily so ascii/build/validate/inspect
# work with only PyGuitarPro installed. render/verify call _require_dsp() first.
librosa = None  # type: ignore
sf = None  # type: ignore
try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore


def _require_dsp():
    global librosa, sf, np
    if librosa is None:
        import librosa as _librosa
        librosa = _librosa
    if sf is None:
        import soundfile as _sf
        sf = _sf
    if np is None:
        import numpy as _np
        np = _np
    return librosa, sf, np

SKILL_DIR = Path(__file__).resolve().parent.parent


def resolve_workspace_root(skill_dir: Path) -> Path:
    """Workspace root for caches/outputs. Resolution order:
    AI_GUITAR_TAB_WORKSPACE env > agent-skills install layout
    (<ws>/.agents/skills/<skill>) > the skill/project directory itself.

    Deliberately NOT cwd: the old cwd fallback meant running from a
    different directory silently missed the stem/prep cache and
    re-separated whole songs. Set AI_GUITAR_TAB_WORKSPACE (or
    AI_GUITAR_TAB_CACHE for the cache root only) to relocate; point it
    at a previous cwd if you have a legacy .cache/ there."""
    env_ws = os.environ.get("AI_GUITAR_TAB_WORKSPACE")
    if env_ws:
        return Path(env_ws).resolve()
    if skill_dir.parent.name == "skills" and skill_dir.parent.parent.name in {
        ".agents", ".claude", ".cursor", ".codex", ".gemini"
    }:
        return skill_dir.parent.parent.parent
    return skill_dir.resolve()


WORKSPACE_ROOT = resolve_workspace_root(SKILL_DIR)
REF_DIR = SKILL_DIR / "references"
TUNING_DATA = json.loads((REF_DIR / "tunings_and_chords.json").read_text(encoding="utf-8"))


def discover_fluidsynth_lib() -> str | None:
    """Discover FluidSynth shared library across Windows, macOS, and Linux."""
    env_dll = os.environ.get("FLUIDSYNTH_DLL") or os.environ.get("AI_GUITAR_TAB_FLUIDSYNTH")
    if env_dll and Path(env_dll).exists():
        return str(Path(env_dll).resolve())

    local_candidates = [
        WORKSPACE_ROOT / "guitarpro" / "libfluidsynth-3.dll",
        WORKSPACE_ROOT / "guitarpro" / "libfluidsynth.dll",
        Path("C:/Program Files/TuxGuitar/libfluidsynth-3.dll"),
        Path("C:/Program Files (x86)/TuxGuitar/libfluidsynth-3.dll"),
        Path("/opt/homebrew/lib/libfluidsynth.dylib"),
        Path("/usr/local/lib/libfluidsynth.dylib"),
        Path("/usr/lib/x86_64-linux-gnu/libfluidsynth.so.3"),
        Path("/usr/lib/libfluidsynth.so.3"),
    ]
    for cand in local_candidates:
        if cand.exists():
            return str(cand)

    found = ctypes.util.find_library("fluidsynth") or ctypes.util.find_library("libfluidsynth-3")
    return found


def discover_soundfont(override: str | None = None) -> Path | None:
    """Discover a General MIDI SoundFont (.sf2) across workspace, TuxGuitar, or system paths."""
    for raw in [override, os.environ.get("AI_GUITAR_TAB_SF2"), os.environ.get("SOUNDFONT_PATH")]:
        if raw and Path(raw).exists():
            return Path(raw).resolve()

    search_dirs = [
        WORKSPACE_ROOT / "soundfonts",
        SKILL_DIR / "soundfonts",
        WORKSPACE_ROOT / "guitarpro" / "share" / "soundfont",
        Path("C:/Program Files/TuxGuitar/share/soundfont"),
        Path("/usr/share/sounds/sf2"),
        Path("/usr/share/soundfonts"),
        Path("/usr/share/tuxguitar/share/soundfont"),
        Path("/opt/homebrew/share/soundfonts"),
        Path("/Applications/TuxGuitar.app/Contents/MacOS/share/soundfont"),
    ]
    for d in search_dirs:
        if d.is_dir():
            sf2s = sorted(d.glob("*.sf2"))
            if sf2s:
                return sf2s[0]
    return None

QUARTER_TICKS = 960  # GP5 standard ticks per quarter note

# Duration string <-> (value, isDotted, tuplet_enters, tuplet_times)
VALID_DURS = [1, 2, 4, 8, 16, 32]


def parse_duration_spec(spec: str | int) -> tuple[int, bool, int, int]:
    s = str(spec).strip().lower()
    is_dotted = s.endswith(".")
    if is_dotted:
        s = s[:-1]
    is_triplet = s.endswith("t")
    if is_triplet:
        s = s[:-1]
    val = int(s)
    if val not in VALID_DURS:
        raise ValueError(f"Unsupported duration '{spec}'. Use 1, 2, 4, 8, 16, 32 with optional '.' or 't'.")
    enters, times = (3, 2) if is_triplet else (1, 1)
    return val, is_dotted, enters, times


def duration_ticks(val: int, is_dotted: bool = False, enters: int = 1, times: int = 1) -> int:
    base = (QUARTER_TICKS * 4) // val
    if is_dotted:
        base = (base * 3) // 2
    if enters != 1 or times != 1:
        base = int(round(base * times / enters))
    return base


def duration_to_str(dur: gp.Duration) -> str:
    s = str(dur.value)
    if dur.tuplet and dur.tuplet.enters == 3 and dur.tuplet.times == 2:
        s += "t"
    if dur.isDotted:
        s += "."
    return s


def decompose_ticks_to_durations(ticks: int) -> list[tuple[int, bool, int, int]]:
    """Decompose a tick count into legal GP5 durations, exact total.

    Catalog includes triplet durations (4t=640, 8t=320, 16t=160 ticks at
    QUARTER=960); without them triplet spans shrank (8t decomposed to a
    16th, losing 80 ticks). Dynamic programming minimises (piece count,
    triplet count), so plain durations win whenever they tile exactly.
    Remainders below a 32nd (120 ticks) are dropped, as before.
    """
    catalog = [
        (duration_ticks(1), (1, False, 1, 1)),
        (duration_ticks(2, True), (2, True, 1, 1)),
        (duration_ticks(2), (2, False, 1, 1)),
        (duration_ticks(4, True), (4, True, 1, 1)),
        (duration_ticks(4), (4, False, 1, 1)),
        (duration_ticks(8, True), (8, True, 1, 1)),
        (duration_ticks(4, False, 3, 2), (4, False, 3, 2)),
        (duration_ticks(8), (8, False, 1, 1)),
        (duration_ticks(16, True), (16, True, 1, 1)),
        (duration_ticks(8, False, 3, 2), (8, False, 3, 2)),
        (duration_ticks(16), (16, False, 1, 1)),
        (duration_ticks(16, False, 3, 2), (16, False, 3, 2)),
        (duration_ticks(32), (32, False, 1, 1)),
    ]
    total = int(ticks)
    if total < 110:  # below ~32nd note
        return []
    # DP over multiples of 40 ticks (every catalog entry is one).
    unit = 40
    n = total // unit
    INF = (10 ** 9, 10 ** 9)
    best: list[tuple[int, int]] = [INF] * (n + 1)
    choice: list[int] = [-1] * (n + 1)
    best[0] = (0, 0)
    for i in range(1, n + 1):
        for ci, (t_len, spec) in enumerate(catalog):
            step = t_len // unit
            if step <= i and best[i - step] != INF:
                cand = (best[i - step][0] + 1,
                        best[i - step][1] + (1 if spec[2] == 3 else 0))
                if cand < best[i]:
                    best[i] = cand
                    choice[i] = ci
    # Largest exactly-tileable total <= requested (drops <32nd residue).
    target = n
    while target > 0 and best[target] == INF:
        target -= 1
    out: list[tuple[int, bool, int, int]] = []
    while target > 0:
        ci = choice[target]
        out.append(catalog[ci][1])
        target -= catalog[ci][0] // unit
    return out

def parse_time_sig(ts_str: str) -> tuple[int, int]:
    parts = str(ts_str).strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid time signature '{ts_str}', expected e.g. '4/4'")
    return int(parts[0]), int(parts[1])


def resolve_tuning(tuning: str | list[int]) -> list[int]:
    if isinstance(tuning, list):
        return [int(x) for x in tuning]
    key = str(tuning).strip().lower().replace(" ", "_").replace("-", "_")
    if key in TUNING_DATA["tunings"]:
        return list(TUNING_DATA["tunings"][key]["strings_high_to_low"])
    raise ValueError(f"Unknown tuning '{tuning}'. Options: {list(TUNING_DATA['tunings'].keys())}")


def resolve_instrument(inst: str | int) -> int:
    if isinstance(inst, int):
        return max(0, min(127, inst))
    key = str(inst).strip().lower().replace(" ", "_").replace("-", "_")
    if key in TUNING_DATA["gm_instruments"]:
        return int(TUNING_DATA["gm_instruments"][key])
    try:
        return max(0, min(127, int(key)))
    except ValueError:
        return 27  # electric_clean fallback


def parse_key_signature(key_str: str | None) -> gp.KeySignature:
    if not key_str:
        return gp.KeySignature.CMajor
    s = key_str.strip().replace(" ", "")
    if hasattr(gp.KeySignature, s):
        return getattr(gp.KeySignature, s)
    mapping = {
        "C": gp.KeySignature.CMajor, "CMajor": gp.KeySignature.CMajor,
        "Am": gp.KeySignature.AMinor, "AMinor": gp.KeySignature.AMinor,
        "G": gp.KeySignature.GMajor, "GMajor": gp.KeySignature.GMajor,
        "Em": gp.KeySignature.EMinor, "EMinor": gp.KeySignature.EMinor,
        "D": gp.KeySignature.DMajor, "DMajor": gp.KeySignature.DMajor,
        "Bm": gp.KeySignature.BMinor, "BMinor": gp.KeySignature.BMinor,
        "A": gp.KeySignature.AMajor, "AMajor": gp.KeySignature.AMajor,
        "F#m": gp.KeySignature.FMinorSharp, "F#Minor": gp.KeySignature.FMinorSharp,
        "E": gp.KeySignature.EMajor, "EMajor": gp.KeySignature.EMajor,
        "C#m": gp.KeySignature.CMinorSharp, "C#Minor": gp.KeySignature.CMinorSharp,
        "B": gp.KeySignature.BMajor, "BMajor": gp.KeySignature.BMajor,
        "G#m": gp.KeySignature.GMinorSharp, "Abm": gp.KeySignature.AMinorFlat,
        "F": gp.KeySignature.FMajor, "FMajor": gp.KeySignature.FMajor,
        "Dm": gp.KeySignature.DMinor, "DMinor": gp.KeySignature.DMinor,
        "Bb": gp.KeySignature.BMajorFlat, "BbMajor": gp.KeySignature.BMajorFlat,
        "Gm": gp.KeySignature.GMinor, "GMinor": gp.KeySignature.GMinor,
        "Eb": gp.KeySignature.EMajorFlat, "EbMajor": gp.KeySignature.EMajorFlat,
        "Cm": gp.KeySignature.CMinor, "CMinor": gp.KeySignature.CMinor,
        "Ab": gp.KeySignature.AMajorFlat, "AbMajor": gp.KeySignature.AMajorFlat,
        "Fm": gp.KeySignature.FMinor, "FMinor": gp.KeySignature.FMinor,
    }
    return mapping.get(s, gp.KeySignature.CMajor)


def expand_track_measures(track_spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand a track's patterns + arrangement and/or direct measures into a flat measure list."""
    patterns = track_spec.get("patterns", {})
    out: list[dict[str, Any]] = []

    if "arrangement" in track_spec and track_spec["arrangement"]:
        for item in track_spec["arrangement"]:
            section_name = item.get("section") or item.get("marker")
            repeat = int(item.get("repeat", 1))
            if "pattern" in item:
                pat_name = item["pattern"]
                if pat_name not in patterns:
                    raise ValueError(f"Track '{track_spec.get('name')}': unknown pattern '{pat_name}'")
                pat_bars = patterns[pat_name]
                for r in range(repeat):
                    for idx, bar in enumerate(pat_bars):
                        bar_copy = json.loads(json.dumps(bar))
                        if r == 0 and idx == 0 and section_name and not bar_copy.get("section") and not bar_copy.get("marker"):
                            bar_copy["section"] = section_name
                        out.append(bar_copy)
            elif "measures" in item:
                for r in range(repeat):
                    for idx, bar in enumerate(item["measures"]):
                        bar_copy = json.loads(json.dumps(bar))
                        if r == 0 and idx == 0 and section_name and not bar_copy.get("section") and not bar_copy.get("marker"):
                            bar_copy["section"] = section_name
                        out.append(bar_copy)
            else:
                raise ValueError(f"Arrangement item must have 'pattern' or 'measures': {item}")

    if "measures" in track_spec and track_spec["measures"]:
        for bar in track_spec["measures"]:
            out.append(json.loads(json.dumps(bar)))

    return out


def make_bend_effect(flag_or_dict: str | dict[str, Any]) -> gp.BendEffect | None:
    """Build GP5 BendEffect. In PyGuitarPro, BendPoint.value is in quarter-tones (2=half-step, 4=full-step),
    and BendPoint.position ranges 0..12 (gp.BendEffect.maxPosition)."""
    max_pos = gp.BendEffect.maxPosition  # 12
    # 1 semitone = 2 quarter-tones in PyGuitarPro
    qtones_per_semi = 2

    if isinstance(flag_or_dict, dict):
        btype_name = flag_or_dict.get("type", "bend")
        semis = float(flag_or_dict.get("semitones", 2.0))
        val = int(round(semis * qtones_per_semi))
        btype = getattr(gp.BendType, btype_name, gp.BendType.bend)
    else:
        tok = flag_or_dict.lower()
        if tok.startswith("br"):
            btype = gp.BendType.bendRelease
            steps = float(tok[2:] or "1")
        elif tok.startswith("pb"):
            btype = gp.BendType.prebend
            steps = float(tok[2:] or "1")
        elif tok.startswith("b"):
            btype = gp.BendType.bend
            steps = float(tok[1:] or "1")
        else:
            return None
        val = int(round(steps * 2.0 * qtones_per_semi))  # steps is in whole steps (0.5=2 qt, 1=4 qt)

    if btype == gp.BendType.bend:
        pts = [
            gp.BendPoint(position=0, value=0),
            gp.BendPoint(position=max_pos // 2, value=val),
            gp.BendPoint(position=max_pos, value=val),
        ]
    elif btype == gp.BendType.bendRelease:
        pts = [
            gp.BendPoint(position=0, value=0),
            gp.BendPoint(position=max_pos // 3, value=val),
            gp.BendPoint(position=(2 * max_pos) // 3, value=val),
            gp.BendPoint(position=max_pos, value=0),
        ]
    elif btype == gp.BendType.prebend:
        pts = [
            gp.BendPoint(position=0, value=val),
            gp.BendPoint(position=max_pos, value=val),
        ]
    else:
        pts = [gp.BendPoint(position=0, value=0), gp.BendPoint(position=max_pos, value=val)]

    return gp.BendEffect(type=btype, value=val, points=pts)


def apply_note_flags(note: gp.Note, flags: list[str]) -> None:
    eff = note.effect
    for raw in flags:
        tok = raw.strip().lower()
        if not tok:
            continue
        if tok == "pm":
            eff.palmMute = True
        elif tok == "lr":
            eff.letRing = True
        elif tok in ("h", "p", "hp", "ho", "po"):
            eff.hammer = True
        elif tok == "v":
            eff.vibrato = True
        elif tok in ("t", "tie"):
            note.type = gp.NoteType.tie
        elif tok == "x":
            note.type = gp.NoteType.dead
        elif tok == "g":
            eff.ghostNote = True
        elif tok == "ac":
            eff.accentuatedNote = True
        elif tok == "ha":
            eff.heavyAccentuatedNote = True
        elif tok == "st":
            eff.staccato = True
        elif tok == "nh":
            eff.harmonic = gp.NaturalHarmonic()
        elif tok == "ph":
            eff.harmonic = gp.PinchHarmonic()
        elif tok == "s":
            eff.slides.append(gp.SlideType.shiftSlideTo)
        elif tok == "sl":
            eff.slides.append(gp.SlideType.legatoSlideTo)
        elif tok == "s/":
            eff.slides.append(gp.SlideType.intoFromBelow)
        elif tok == "s\\":
            eff.slides.append(gp.SlideType.intoFromAbove)
        elif tok == "/s":
            eff.slides.append(gp.SlideType.outUpwards)
        elif tok == "\\s":
            eff.slides.append(gp.SlideType.outDownwards)
        elif re.match(r"^(b|br|pb)\d*(\.\d+)?$", tok):
            bend = make_bend_effect(tok)
            if bend is not None:
                eff.bend = bend


CYRILLIC_MAP = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "zh",
    "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o",
    "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts",
    "ч": "ch", "ш": "sh", "щ": "shch", "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


def gp5_safe_text(text: str, fallback: str = "") -> str:
    """Ensure GP5 binary header/track/marker strings are 100% cp1252-encodable for TuxGuitar & PyGuitarPro."""
    if not text:
        return fallback
    out_chars: list[str] = []
    for ch in str(text):
        try:
            ch.encode("cp1252")
            out_chars.append(ch)
        except UnicodeEncodeError:
            low = ch.lower()
            if low in CYRILLIC_MAP:
                rep = CYRILLIC_MAP[low]
                out_chars.append(rep.capitalize() if ch.isupper() else rep)
            else:
                out_chars.append("")
    cleaned = re.sub(r"\s+", " ", "".join(out_chars)).strip()
    return cleaned or fallback


def compile_tab_json_to_gp5(spec: dict[str, Any], out_path: Path) -> tuple[gp.Song, list[str]]:
    """Compile a tab.json dict into a GP5 Song object and write to out_path. Returns (song, warnings)."""
    warnings: list[str] = []
    song = gp.Song()
    song.versionTuple = (5, 1, 0)
    song.title = gp5_safe_text(str(spec.get("title", "Untitled")), "Untitled")
    song.subtitle = gp5_safe_text(str(spec.get("subtitle", "")))
    song.artist = gp5_safe_text(str(spec.get("artist", "")))
    song.album = gp5_safe_text(str(spec.get("album", "")))
    song.tab = gp5_safe_text(str(spec.get("tab", "guitar-tab-lab")), "guitar-tab-lab")
    if spec.get("notes"):
        song.notice = [gp5_safe_text(line) for line in str(spec["notes"]).splitlines() if gp5_safe_text(line)]

    base_tempo = int(round(float(spec.get("tempo", 120))))
    song.tempo = max(30, min(300, base_tempo))
    song.key = parse_key_signature(spec.get("key"))
    default_num, default_den = parse_time_sig(spec.get("time_signature", "4/4"))

    raw_tracks = spec.get("tracks", [])
    if not raw_tracks:
        raise ValueError("tab.json must contain at least one track in 'tracks'")

    expanded_tracks: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    max_bars = 0
    for tr_spec in raw_tracks:
        bars = expand_track_measures(tr_spec)
        expanded_tracks.append((tr_spec, bars))
        max_bars = max(max_bars, len(bars))
    if max_bars == 0:
        raise ValueError("No measures found in any track")
    # Shorter tracks are padded with empty bars to max_bars below; that
    # must never be silent -- deleting a tail bar from one track only
    # otherwise "resurrects" it as an empty bar (corn wave bar 102).
    for t_idx, (tr_spec, bars) in enumerate(expanded_tracks):
        if len(bars) < max_bars:
            warnings.append(
                f"track '{tr_spec.get('name', f'Track {t_idx + 1}')}' has "
                f"{len(bars)} bars, padded with empty bars to {max_bars} "
                "(longest track); check for a truncated or extra tail bar")

    # Build unified MeasureHeaders
    headers: list[gp.MeasureHeader] = []
    cur_start = QUARTER_TICKS
    cur_num, cur_den = default_num, default_den

    for m_idx in range(max_bars):
        # Collect header metadata from first track that specifies it
        marker_title = None
        rep_open = False
        rep_close = -1
        for _, bars in expanded_tracks:
            if m_idx < len(bars):
                b = bars[m_idx]
                if b.get("time_signature"):
                    cur_num, cur_den = parse_time_sig(b["time_signature"])
                if not marker_title and (b.get("section") or b.get("marker")):
                    marker_title = str(b.get("section") or b.get("marker"))
                if b.get("repeat_open"):
                    rep_open = True
                if b.get("repeat_close"):
                    rep_close = int(b["repeat_close"])

        ts = gp.TimeSignature(numerator=cur_num, denominator=gp.Duration(value=cur_den))
        marker = gp.Marker(title=gp5_safe_text(marker_title, "Section")) if marker_title else None
        hdr = gp.MeasureHeader(
            number=m_idx + 1,
            start=cur_start,
            keySignature=song.key,
            timeSignature=ts,
            marker=marker,
            isRepeatOpen=rep_open,
            repeatClose=rep_close,
        )
        headers.append(hdr)
        cur_start += (QUARTER_TICKS * 4 * cur_num) // cur_den

    song.measureHeaders = headers
    song.tracks = []

    # Build Tracks
    for t_idx, (tr_spec, bars) in enumerate(expanded_tracks):
        is_perc = bool(tr_spec.get("is_percussion", False))
        open_pitches = resolve_tuning(tr_spec.get("tuning", "standard"))
        strings = [gp.GuitarString(number=i + 1, value=p) for i, p in enumerate(open_pitches)]

        # Assign non-overlapping MIDI channels (avoid channel 9 unless percussion)
        if is_perc:
            ch_a, ch_b = 9, 9
        else:
            slot = t_idx * 2
            if slot >= 8:
                slot += 2  # skip 9
            ch_a = min(15, slot)
            ch_b = min(15, slot + 1 if slot + 1 != 9 else slot + 2)

        channel = gp.MidiChannel(
            channel=ch_a,
            effectChannel=ch_b,
            instrument=resolve_instrument(tr_spec.get("instrument", "electric_clean")),
            volume=int(tr_spec.get("volume", 104)),
            balance=int(tr_spec.get("pan", 64)),
            chorus=int(tr_spec.get("chorus", 0)),
            reverb=int(tr_spec.get("reverb", 0)),
        )

        track = gp.Track(
            song=song,
            number=t_idx + 1,
            fretCount=int(tr_spec.get("fret_count", 24)),
            offset=int(tr_spec.get("capo", 0)),
            isPercussionTrack=is_perc,
            name=gp5_safe_text(str(tr_spec.get("name", f"Track {t_idx + 1}")), f"Track {t_idx + 1}"),
            strings=strings,
            channel=channel,
            measures=[],
        )

        last_fret_on_string: dict[int, int] = {}

        for m_idx, hdr in enumerate(headers):
            bar_len_ticks = (QUARTER_TICKS * 4 * hdr.timeSignature.numerator) // hdr.timeSignature.denominator.value
            measure = gp.Measure(track=track, header=hdr, voices=[])
            v0 = gp.Voice(measure=measure, beats=[])
            v1 = gp.Voice(measure=measure, beats=[])

            bar_spec = bars[m_idx] if m_idx < len(bars) else {"beats": []}
            raw_beats = bar_spec.get("beats", [])
            bar_tempo = bar_spec.get("tempo")

            used_ticks = 0
            cur_beat_start = hdr.start

            for b_idx, b_spec in enumerate(raw_beats):
                d_val, d_dot, d_ent, d_tim = parse_duration_spec(b_spec.get("d", b_spec.get("duration", "8")))
                b_ticks = duration_ticks(d_val, d_dot, d_ent, d_tim)

                if used_ticks + b_ticks > bar_len_ticks + 10:
                    rem = bar_len_ticks - used_ticks
                    if rem < 110:
                        warnings.append(
                            f"Track '{track.name}' Bar {m_idx+1} Beat {b_idx+1}: overflow ({used_ticks + b_ticks} > {bar_len_ticks} ticks), dropped extra beat"
                        )
                        break
                    # Trim to largest fitting duration
                    fit = decompose_ticks_to_durations(rem)
                    if not fit:
                        break
                    d_val, d_dot, d_ent, d_tim = fit[0]
                    b_ticks = duration_ticks(d_val, d_dot, d_ent, d_tim)
                    warnings.append(
                        f"Track '{track.name}' Bar {m_idx+1} Beat {b_idx+1}: clamped beat duration to fit bar"
                    )

                dur_obj = gp.Duration(value=d_val, isDotted=d_dot, tuplet=gp.Tuplet(enters=d_ent, times=d_tim))
                beat_eff = gp.BeatEffect()

                if b_spec.get("strum"):
                    s_dir = str(b_spec["strum"]).lower()
                    if s_dir in ("down", "d"):
                        beat_eff.stroke = gp.BeatStroke(direction=gp.BeatStrokeDirection.down, value=64)
                    elif s_dir in ("up", "u"):
                        beat_eff.stroke = gp.BeatStroke(direction=gp.BeatStrokeDirection.up, value=64)

                if b_spec.get("chord"):
                    ch = gp.Chord(
                        length=len(strings),
                        name=gp5_safe_text(str(b_spec["chord"])),
                        firstFret=1,
                        strings=[-1] * len(strings),
                        show=False,
                        newFormat=True,
                    )
                    beat_eff.chord = ch

                if b_idx == 0 and bar_tempo is not None and t_idx == 0:
                    beat_eff.mixTableChange = gp.MixTableChange(
                        tempo=gp.MixTableItem(value=int(round(float(bar_tempo))), duration=0),
                        tempoName="",
                    )

                raw_notes = b_spec.get("n", b_spec.get("notes", []))
                beat_status = gp.BeatStatus.normal if raw_notes else gp.BeatStatus.rest
                beat_text = gp5_safe_text(str(b_spec["text"])) if b_spec.get("text") else None
                beat = gp.Beat(
                    voice=v0,
                    notes=[],
                    duration=dur_obj,
                    text=beat_text,
                    start=cur_beat_start,
                    effect=beat_eff,
                    status=beat_status,
                )

                default_vel = int(b_spec.get("v", b_spec.get("velocity", 95)))
                beat_pm = bool(b_spec.get("pm", False))
                beat_lr = bool(b_spec.get("lr", False))
                seen_strings: set[int] = set()

                for n_item in raw_notes:
                    if isinstance(n_item, list):
                        s_num = int(n_item[0])
                        fret_raw = n_item[1]
                        flags_raw = n_item[2] if len(n_item) >= 3 else ""
                        flags = flags_raw if isinstance(flags_raw, list) else re.split(r"[\s,]+", str(flags_raw).strip())
                        n_vel = default_vel
                        n_dict: dict[str, Any] = {}
                    elif isinstance(n_item, dict):
                        s_num = int(n_item["string"])
                        fret_raw = n_item.get("fret", 0)
                        flags = []
                        if isinstance(n_item.get("flags"), str):
                            flags = re.split(r"[\s,]+", n_item["flags"].strip())
                        elif isinstance(n_item.get("flags"), list):
                            flags = list(n_item["flags"])
                        n_vel = int(n_item.get("velocity", n_item.get("v", default_vel)))
                        n_dict = n_item
                    else:
                        continue

                    if s_num < 1 or s_num > len(strings) or s_num in seen_strings:
                        continue
                    seen_strings.add(s_num)

                    if str(fret_raw).lower() == "x":
                        fret_val = 0
                        n_type = gp.NoteType.dead
                    else:
                        fret_val = int(fret_raw) if is_perc else max(0, min(track.fretCount, int(fret_raw)))
                        n_type = gp.NoteType.normal

                    note = gp.Note(
                        beat=beat,
                        value=fret_val,
                        velocity=max(1, min(127, n_vel)),
                        string=s_num,
                        effect=gp.NoteEffect(),
                        type=n_type,
                    )
                    if beat_pm:
                        note.effect.palmMute = True
                    if beat_lr:
                        note.effect.letRing = True
                    apply_note_flags(note, flags)

                    # Apply explicit dict fields if provided
                    if n_dict.get("pm") or n_dict.get("palm_mute"):
                        note.effect.palmMute = True
                    if n_dict.get("lr") or n_dict.get("let_ring"):
                        note.effect.letRing = True
                    if n_dict.get("hammer") or n_dict.get("pull"):
                        note.effect.hammer = True
                    if n_dict.get("vibrato"):
                        note.effect.vibrato = True
                    if n_dict.get("tie"):
                        note.type = gp.NoteType.tie
                    if n_dict.get("dead"):
                        note.type = gp.NoteType.dead
                    if n_dict.get("bend"):
                        b_eff = make_bend_effect(n_dict["bend"])
                        if b_eff is not None:
                            note.effect.bend = b_eff
                    if n_dict.get("slide"):
                        st_obj = getattr(gp.SlideType, str(n_dict["slide"]), None)
                        if st_obj is not None:
                            note.effect.slides.append(st_obj)

                    # Tie must carry previous fret on same string
                    if note.type == gp.NoteType.tie and s_num in last_fret_on_string:
                        note.value = last_fret_on_string[s_num]
                    elif note.type == gp.NoteType.normal:
                        last_fret_on_string[s_num] = note.value

                    beat.notes.append(note)

                v0.beats.append(beat)
                used_ticks += b_ticks
                cur_beat_start += b_ticks

            # Pad remaining duration in measure with exact rests (or a full-bar rest if empty)
            rem_ticks = bar_len_ticks - used_ticks
            if rem_ticks >= 110:
                if used_ticks > 0:
                    warnings.append(
                        f"Track '{track.name}' Bar {m_idx+1}: short by {rem_ticks} ticks, auto-padded with rest(s)"
                    )
                for r_val, r_dot, r_ent, r_tim in decompose_ticks_to_durations(rem_ticks):
                    r_dur = gp.Duration(value=r_val, isDotted=r_dot, tuplet=gp.Tuplet(enters=r_ent, times=r_tim))
                    r_beat = gp.Beat(
                        voice=v0,
                        notes=[],
                        duration=r_dur,
                        start=cur_beat_start,
                        effect=gp.BeatEffect(),
                        status=gp.BeatStatus.rest,
                    )
                    v0.beats.append(r_beat)
                    cur_beat_start += duration_ticks(r_val, r_dot, r_ent, r_tim)

            # Empty voice 2 (standard GP5 requires 2 voices per measure)
            v1_beat = gp.Beat(
                voice=v1,
                notes=[],
                duration=gp.Duration(value=1),
                start=hdr.start,
                effect=gp.BeatEffect(),
                status=gp.BeatStatus.empty,
            )
            v1.beats.append(v1_beat)

            measure.voices = [v0, v1]
            track.measures.append(measure)

        song.tracks.append(track)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    gp.write(song, str(out_path))
    return song, warnings


def gp_song_to_tab_json(song: gp.Song) -> dict[str, Any]:
    """Convert any parsed PyGuitarPro Song into our editable tab.json format."""
    tracks_out: list[dict[str, Any]] = []
    for tr in song.tracks:
        strings = [s.value for s in tr.strings]
        measures_out: list[dict[str, Any]] = []
        for m in tr.measures:
            hdr = m.header
            m_dict: dict[str, Any] = {}
            if hdr.marker and hdr.marker.title:
                m_dict["section"] = hdr.marker.title
            if hdr.isRepeatOpen:
                m_dict["repeat_open"] = True
            if hdr.repeatClose and hdr.repeatClose > 0:
                m_dict["repeat_close"] = hdr.repeatClose
            ts_str = f"{hdr.timeSignature.numerator}/{hdr.timeSignature.denominator.value}"
            if m.number == 1 or ts_str != f"{song.measureHeaders[m.number - 2].timeSignature.numerator}/{song.measureHeaders[m.number - 2].timeSignature.denominator.value}":
                m_dict["time_signature"] = ts_str

            beats_out: list[dict[str, Any]] = []
            v0 = m.voices[0] if m.voices else None
            if v0:
                for b in v0.beats:
                    if b.status == gp.BeatStatus.empty:
                        continue
                    b_dict: dict[str, Any] = {"d": duration_to_str(b.duration)}
                    if b.effect and b.effect.chord and b.effect.chord.name:
                        b_dict["chord"] = b.effect.chord.name
                    if b.text:
                        b_dict["text"] = b.text
                    if b.effect and b.effect.stroke and b.effect.stroke.direction != gp.BeatStrokeDirection.none:
                        b_dict["strum"] = b.effect.stroke.direction.name
                    if b.effect and b.effect.mixTableChange and b.effect.mixTableChange.tempo:
                        m_dict["tempo"] = int(b.effect.mixTableChange.tempo.value)

                    n_list = []
                    for n in b.notes:
                        flags: list[str] = []
                        if n.type == gp.NoteType.tie:
                            flags.append("t")
                        elif n.type == gp.NoteType.dead:
                            flags.append("x")
                        eff = n.effect
                        if eff:
                            if eff.palmMute:
                                flags.append("pm")
                            if eff.letRing:
                                flags.append("lr")
                            if eff.hammer:
                                flags.append("hp")
                            if eff.vibrato:
                                flags.append("v")
                            if eff.ghostNote:
                                flags.append("g")
                            if eff.accentuatedNote:
                                flags.append("ac")
                            if eff.heavyAccentuatedNote:
                                flags.append("ha")
                            if eff.harmonic:
                                flags.append("nh" if isinstance(eff.harmonic, gp.NaturalHarmonic) else "ph")
                            for sl in eff.slides:
                                sl_map = {
                                    gp.SlideType.shiftSlideTo: "s",
                                    gp.SlideType.legatoSlideTo: "sl",
                                    gp.SlideType.intoFromBelow: "s/",
                                    gp.SlideType.intoFromAbove: "s\\",
                                    gp.SlideType.outUpwards: "/s",
                                    gp.SlideType.outDownwards: "\\s",
                                }
                                if sl in sl_map:
                                    flags.append(sl_map[sl])
                            if eff.bend and eff.bend.type != gp.BendType.none:
                                steps = round(eff.bend.value / 4.0, 2)
                                prefix = "br" if eff.bend.type == gp.BendType.bendRelease else ("pb" if eff.bend.type == gp.BendType.prebend else "b")
                                flags.append(f"{prefix}{steps:g}")
                        fret_tok: int | str = "x" if n.type == gp.NoteType.dead else int(n.value)
                        if flags:
                            n_list.append([int(n.string), fret_tok, ",".join(flags)])
                        else:
                            n_list.append([int(n.string), fret_tok])
                    if n_list:
                        b_dict["n"] = n_list
                    beats_out.append(b_dict)
            m_dict["beats"] = beats_out
            measures_out.append(m_dict)

        tracks_out.append({
            "name": tr.name,
            "instrument": tr.channel.instrument,
            "tuning": strings,
            "capo": tr.offset,
            "volume": tr.channel.volume,
            "pan": tr.channel.balance,
            "is_percussion": tr.isPercussionTrack,
            "measures": measures_out,
        })

    ts0 = song.measureHeaders[0].timeSignature if song.measureHeaders else gp.TimeSignature()
    return {
        "title": song.title,
        "subtitle": song.subtitle,
        "artist": song.artist,
        "album": song.album,
        "tempo": song.tempo,
        "time_signature": f"{ts0.numerator}/{ts0.denominator.value}",
        "key": song.key.name if song.key else "CMajor",
        "tracks": tracks_out,
    }


def load_song_any(path: Path) -> gp.Song:
    if path.suffix.lower() == ".json":
        spec = json.loads(path.read_text(encoding="utf-8"))
        import tempfile
        with tempfile.TemporaryDirectory(prefix="gtab_tmp_") as tmp:
            tmp_gp5 = Path(tmp) / "tmp.gp5"
            song, _ = compile_tab_json_to_gp5(spec, tmp_gp5)
            return song
    return gp.parse(str(path))


def parse_bar_range(rng: str | None, total_bars: int) -> tuple[int, int]:
    if not rng:
        return 1, total_bars
    if "-" in rng:
        a, b = rng.split("-", 1)
        s = max(1, int(a)) if a.strip() else 1
        e = min(total_bars, int(b)) if b.strip() else total_bars
        return s, max(s, e)
    k = max(1, min(total_bars, int(rng)))
    return k, k


def render_ascii_tab(song: gp.Song, track_idx: int = 0, bar_start: int = 1, bar_end: int | None = None, bars_per_line: int = 4, uncertain_bars: set[int] | None = None, bar_badges: dict[int, str] | None = None, vote_details: list[str] | None = None) -> str:
    track = song.tracks[track_idx]
    total = len(track.measures)
    b_end = min(total, bar_end or total)
    n_str = len(track.strings)
    # String labels (from MIDI pitch)
    note_lbls = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    str_names = []
    for idx, s in enumerate(track.strings):
        nm = note_lbls[s.value % 12]
        if idx == 0 and nm == "E":
            nm = "e"
        str_names.append(f"{nm:<2}")

    lines_out: list[str] = [
        f"Track [{track_idx}] {track.name} | Tempo: {song.tempo} BPM | Capo: {track.offset} | Bars {bar_start}-{b_end}/{total}"
    ]

    for row_start in range(bar_start - 1, b_end, bars_per_line):
        row_end = min(b_end, row_start + bars_per_line)
        hdr_line = "   "
        pm_line = "   "
        str_lines = [f"{str_names[i]}|" for i in range(n_str)]
        rhy_line = "   "

        for m_idx in range(row_start, row_end):
            m = track.measures[m_idx]
            hdr = m.header
            v0 = m.voices[0] if m.voices else None
            beats = [b for b in (v0.beats if v0 else []) if b.status != gp.BeatStatus.empty]

            bar_cols: list[tuple[list[str], str, str, str]] = []  # (str_tokens, chord_or_sec, pm_tok, rhy_tok)
            for b_i, b in enumerate(beats):
                col = ["-"] * n_str
                has_pm = False
                for n in b.notes:
                    si = n.string - 1
                    if 0 <= si < n_str:
                        if n.type == gp.NoteType.dead:
                            tok = "x"
                        elif n.type == gp.NoteType.tie:
                            tok = f"({n.value})"
                        else:
                            tok = str(n.value)
                        if n.effect:
                            if n.effect.palmMute:
                                has_pm = True
                            if eff_bend := n.effect.bend:
                                if eff_bend.type != gp.BendType.none:
                                    tok += "b"
                            if n.effect.slides:
                                tok += "/"
                            if n.effect.hammer:
                                tok += "h"
                            if n.effect.vibrato:
                                tok += "~"
                        col[si] = tok
                w = max(2, max(len(t) for t in col)) + 1
                col_padded = [t.ljust(w, "-") for t in col]
                top_lbl = ""
                if b_i == 0:
                    sec = f"[{hdr.marker.title}]" if (hdr.marker and hdr.marker.title) else ""
                    if bar_badges and m.number in bar_badges:
                        badge = bar_badges[m.number]
                    else:
                        badge = "?" if uncertain_bars and m.number in uncertain_bars else ""
                    top_lbl = f"M{m.number}{sec}{badge}"
                if b.effect and b.effect.chord and b.effect.chord.name:
                    top_lbl = (top_lbl + " " + b.effect.chord.name).strip()
                pm_tok = ("PM" if has_pm else "").ljust(w)
                rhy_tok = duration_to_str(b.duration).ljust(w)
                bar_cols.append((col_padded, top_lbl, pm_tok, rhy_tok))

            if not bar_cols:
                bar_cols.append((["----"] * n_str, f"M{m.number}", "    ", "1   "))

            bar_start_col = len(str_lines[0])
            for col_padded, top_lbl, pm_tok, rhy_tok in bar_cols:
                col_x = len(str_lines[0])
                for si in range(n_str):
                    str_lines[si] += col_padded[si]
                pm_line += pm_tok
                rhy_line += rhy_tok
                if top_lbl:
                    if len(hdr_line) < col_x:
                        hdr_line = hdr_line.ljust(col_x)
                    hdr_line += top_lbl + " "

            # Pad header to end of bar
            sep_r = ":|" if (hdr.repeatClose and hdr.repeatClose > 0) else "|"
            for si in range(n_str):
                str_lines[si] += sep_r
            pm_line += " " * len(sep_r)
            rhy_line += " " * len(sep_r)
            target_len = len(str_lines[0])
            if len(hdr_line) < target_len:
                hdr_line = hdr_line.ljust(target_len)

        lines_out.append("")
        lines_out.append(hdr_line.rstrip())
        if pm_line.strip():
            lines_out.append(pm_line.rstrip())
        lines_out.extend(str_lines)
        lines_out.append(rhy_line.rstrip())

    if vote_details:
        lines_out.append("")
        lines_out.append(f"--- Vote Disagreement Radar (Bars {bar_start}-{b_end}) ---")
        lines_out.extend(vote_details)
    return "\n".join(lines_out)


# ============================================================================
# FluidSynth 64-bit DLL Synthesizer (Direct TuxGuitar SoundFont Playback!)
# ============================================================================

def song_to_events(
    song: gp.Song,
    track_indices: list[int] | None = None,
    bar_start: int = 1,
    bar_end: int | None = None,
    tempo_override: float | None = None,
    expand_repeats: bool = False,
    tempo_scale: float | None = None,
) -> tuple[list[tuple[float, str, int, int, int]], float, list[tuple[int, float, float]]]:
    """
    Convert GP5 song into timed MIDI events: (time_sec, kind, channel, data1, data2).
    Also returns total_duration_sec and per-bar timing windows [(bar_num, start_sec, end_sec)].
    """
    n_bars = len(song.measureHeaders)
    b_end = min(n_bars, bar_end or n_bars)
    if track_indices is None:
        track_indices = list(range(len(song.tracks)))

    # Build measure execution order (optionally expanding repeat signs)
    order: list[int] = []
    if not expand_repeats:
        order = list(range(bar_start - 1, b_end))
    else:
        idx = bar_start - 1
        rep_start = bar_start - 1
        rep_counts: dict[int, int] = {}
        safety = 0
        while idx < b_end and safety < n_bars * 8:
            safety += 1
            hdr = song.measureHeaders[idx]
            if hdr.isRepeatOpen:
                rep_start = idx
            order.append(idx)
            if hdr.repeatClose and hdr.repeatClose > 1:
                done = rep_counts.get(idx, 0) + 1
                rep_counts[idx] = done
                if done < hdr.repeatClose:
                    idx = rep_start
                    continue
            idx += 1

    events: list[tuple[float, str, int, int, int]] = []
    # Program changes at t=0
    for ti in track_indices:
        tr = song.tracks[ti]
        ch = 9 if tr.isPercussionTrack else (tr.channel.channel % 16)
        if not tr.isPercussionTrack:
            events.append((0.0, "program", ch, tr.channel.instrument, 0))

    cur_tempo = float(tempo_override or song.tempo or 120.0) * float(tempo_scale or 1.0)
    cur_t = 0.0
    bar_windows: list[tuple[int, float, float]] = []

    # Track currently sounding notes per (track_idx, string) for proper ties
    active_notes: dict[tuple[int, int], tuple[int, int, float]] = {}  # -> (channel, pitch, end_time)

    for m_idx in order:
        hdr = song.measureHeaders[m_idx]
        # Check tempo change in track 0 measure if not overridden
        if tempo_override is None and song.tracks:
            m0 = song.tracks[0].measures[m_idx]
            if m0.voices and m0.voices[0].beats:
                b0 = m0.voices[0].beats[0]
                if b0.effect and b0.effect.mixTableChange and b0.effect.mixTableChange.tempo:
                    cur_tempo = float(b0.effect.mixTableChange.tempo.value) * float(tempo_scale or 1.0)

        sec_per_tick = (60.0 / cur_tempo) / QUARTER_TICKS
        bar_ticks = (QUARTER_TICKS * 4 * hdr.timeSignature.numerator) // hdr.timeSignature.denominator.value
        bar_start_t = cur_t
        bar_end_t = cur_t + bar_ticks * sec_per_tick
        bar_windows.append((m_idx + 1, bar_start_t, bar_end_t))

        for ti in track_indices:
            tr = song.tracks[ti]
            ch = 9 if tr.isPercussionTrack else (tr.channel.channel % 16)
            m = tr.measures[m_idx]
            v0 = m.voices[0] if m.voices else None
            if not v0:
                continue
            local_t = bar_start_t
            for b in v0.beats:
                if b.status == gp.BeatStatus.empty:
                    continue
                b_ticks = duration_ticks(
                    b.duration.value,
                    b.duration.isDotted,
                    b.duration.tuplet.enters if b.duration.tuplet else 1,
                    b.duration.tuplet.times if b.duration.tuplet else 1,
                )
                b_dur_sec = b_ticks * sec_per_tick
                if b.status == gp.BeatStatus.normal and b.notes:
                    for n in b.notes:
                        is_dead = n.type == gp.NoteType.dead
                        if tr.isPercussionTrack:
                            pitch = int(n.value)
                        else:
                            if not (1 <= n.string <= len(tr.strings)):
                                continue
                            pitch = tr.strings[n.string - 1].value + tr.offset + int(n.value)

                        key = (ti, n.string)
                        if n.type == gp.NoteType.tie and key in active_notes:
                            old_ch, old_p, _ = active_notes[key]
                            active_notes[key] = (old_ch, old_p, local_t + b_dur_sec * 0.96)
                            continue

                        # Close previous note on same string if still ringing
                        if key in active_notes:
                            old_ch, old_p, old_end = active_notes[key]
                            events.append((min(local_t, old_end), "note_off", old_ch, old_p, 0))
                            del active_notes[key]

                        vel = max(25, min(127, int(n.velocity)))
                        eff = n.effect
                        note_len = b_dur_sec * 0.94
                        if is_dead:
                            # Dead/muted note: short low-velocity thud so onset
                            # correlation sees the rhythmic hit.
                            note_len = min(note_len, 0.05)
                            vel = min(vel, 32)
                        if eff and eff.palmMute:
                            note_len = min(note_len, 0.14)
                            vel = int(vel * 0.8)
                        elif eff and eff.letRing:
                            note_len = max(note_len, b_dur_sec * 1.8)

                        events.append((local_t, "note_on", ch, pitch, vel))
                        active_notes[key] = (ch, pitch, local_t + note_len)
                local_t += b_dur_sec

        cur_t = bar_end_t

    # Flush remaining active notes
    for _, (ch, pitch, end_t) in active_notes.items():
        events.append((end_t, "note_off", ch, pitch, 0))

    events.sort(key=lambda e: (e[0], 0 if e[1] == "program" else (1 if e[1] == "note_off" else 2)))
    return events, cur_t + 0.5, bar_windows


def synthesize_events_builtin_pluck(
    events: list[tuple[float, str, int, int, int]],
    total_sec: float,
    sr: int = 22050,
) -> np.ndarray:
    """Zero-dependency harmonic plucked-string fallback synthesizer when FluidSynth / .sf2 is absent."""
    total_samples = max(1, int(math.ceil(total_sec * sr)))
    out = np.zeros(total_samples, dtype=np.float32)

    # Pair note_on -> note_off per (channel, pitch)
    open_notes: dict[tuple[int, int], tuple[float, int]] = {}
    spans: list[tuple[float, float, int, int]] = []
    for ev_t, kind, ch, d1, d2 in events:
        if kind == "note_on" and d2 > 0:
            if (ch, d1) in open_notes:
                st_t, vel = open_notes.pop((ch, d1))
                spans.append((st_t, max(st_t + 0.03, ev_t), d1, vel))
            open_notes[(ch, d1)] = (ev_t, d2)
        elif kind == "note_off" or (kind == "note_on" and d2 == 0):
            if (ch, d1) in open_notes:
                st_t, vel = open_notes.pop((ch, d1))
                spans.append((st_t, max(st_t + 0.03, ev_t), d1, vel))
    for (ch, pitch), (st_t, vel) in open_notes.items():
        spans.append((st_t, min(total_sec, st_t + 0.5), pitch, vel))

    for st_t, end_t, pitch, vel in spans:
        i0 = max(0, int(round(st_t * sr)))
        rel_end = min(total_sec, end_t + 0.04)
        i1 = min(total_samples, int(round(rel_end * sr)))
        n = i1 - i0
        if n <= 8:
            continue
        f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        t = np.arange(n, dtype=np.float32) / float(sr)
        amp = (vel / 127.0) * 0.25
        # Plucked guitar harmonic series with faster high-harmonic damping
        sig = np.zeros(n, dtype=np.float32)
        for h, w in [(1, 1.0), (2, 0.68), (3, 0.42), (4, 0.24), (5, 0.12)]:
            fh = f0 * h
            if fh < 0.45 * sr:
                decay = np.exp(-t * (1.8 + 0.75 * h))
                sig += (w * np.sin(2.0 * np.pi * fh * t) * decay).astype(np.float32)
        # Short pick attack transient + smooth release tail
        atk = min(n, max(1, int(0.004 * sr)))
        sig[:atk] *= np.linspace(0.0, 1.0, atk, dtype=np.float32)
        rel = min(n, max(1, int(0.03 * sr)))
        sig[-rel:] *= np.linspace(1.0, 0.0, rel, dtype=np.float32)
        out[i0:i1] += amp * sig

    peak = float(np.max(np.abs(out)) + 1e-9)
    if peak > 0.92:
        out = out * (0.92 / peak)
    return out


def synthesize_events_fluidsynth(
    events: list[tuple[float, str, int, int, int]],
    total_sec: float,
    sr: int = 22050,
    soundfont_override: str | None = None,
) -> np.ndarray:
    """Render MIDI events to mono float32 audio using FluidSynth + .sf2 (falls back to built-in pluck synth)."""
    lib_path = discover_fluidsynth_lib()
    sf2_path = discover_soundfont(soundfont_override)

    if not lib_path or not sf2_path:
        print(
            "[gp_tool] FluidSynth library or .sf2 SoundFont not found; using built-in plucked-string synthesizer. "
            "(Set AI_GUITAR_TAB_SF2 / install FluidSynth or TuxGuitar for full SoundFont realism.)",
            file=sys.stderr,
        )
        return synthesize_events_builtin_pluck(events, total_sec, sr=sr)

    try:
        fs = ctypes.CDLL(str(lib_path))
    except OSError as exc:
        print(f"[gp_tool] Could not load FluidSynth ({lib_path}: {exc}); falling back to built-in pluck synth.", file=sys.stderr)
        return synthesize_events_builtin_pluck(events, total_sec, sr=sr)

    fs.new_fluid_settings.restype = ctypes.c_void_p
    fs.fluid_settings_setnum.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double]
    fs.new_fluid_synth.argtypes = [ctypes.c_void_p]
    fs.new_fluid_synth.restype = ctypes.c_void_p
    fs.fluid_synth_sfload.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    fs.fluid_synth_sfload.restype = ctypes.c_int
    fs.fluid_synth_program_change.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    fs.fluid_synth_noteon.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    fs.fluid_synth_noteoff.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    fs.fluid_synth_write_float.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ]
    fs.delete_fluid_synth.argtypes = [ctypes.c_void_p]
    fs.delete_fluid_settings.argtypes = [ctypes.c_void_p]

    settings = fs.new_fluid_settings()
    fs.fluid_settings_setnum(settings, b"synth.sample-rate", float(sr))
    fs.fluid_settings_setnum(settings, b"synth.gain", 0.65)
    synth = fs.new_fluid_synth(settings)
    sf_id = fs.fluid_synth_sfload(synth, str(sf2_path).encode("utf-8"), 1)
    if sf_id < 0:
        fs.delete_fluid_synth(synth)
        fs.delete_fluid_settings(settings)
        raise RuntimeError(f"Failed to load SoundFont {sf2_path}")

    total_samples = max(1, int(math.ceil(total_sec * sr)))
    left = np.zeros(total_samples, dtype=np.float32)
    right = np.zeros(total_samples, dtype=np.float32)

    try:
        cur_sample = 0
        for ev_t, kind, ch, d1, d2 in events:
            target = min(total_samples, max(cur_sample, int(round(ev_t * sr))))
            if target > cur_sample:
                n_s = target - cur_sample
                l_ptr = left[cur_sample:].ctypes.data_as(ctypes.c_void_p)
                r_ptr = right[cur_sample:].ctypes.data_as(ctypes.c_void_p)
                fs.fluid_synth_write_float(synth, n_s, l_ptr, 0, 1, r_ptr, 0, 1)
                cur_sample = target
            if kind == "program":
                fs.fluid_synth_program_change(synth, ch, d1)
            elif kind == "note_on":
                fs.fluid_synth_noteon(synth, ch, d1, d2)
            elif kind == "note_off":
                fs.fluid_synth_noteoff(synth, ch, d1)

        if cur_sample < total_samples:
            n_s = total_samples - cur_sample
            l_ptr = left[cur_sample:].ctypes.data_as(ctypes.c_void_p)
            r_ptr = right[cur_sample:].ctypes.data_as(ctypes.c_void_p)
            fs.fluid_synth_write_float(synth, n_s, l_ptr, 0, 1, r_ptr, 0, 1)
    finally:
        fs.delete_fluid_synth(synth)
        fs.delete_fluid_settings(settings)

    mono = 0.5 * (left + right)
    peak = float(np.max(np.abs(mono)) + 1e-9)
    if peak > 0.92:
        mono = mono * (0.92 / peak)
    return mono.astype(np.float32)


# ============================================================================
# Export: MIDI (string-per-channel) / MusicXML / alphaTex -- zero new deps.
#
# All exporters consume the declarative tab.json spec (a .gp5 input is first
# converted via gp_song_to_tab_json, which drops per-measure confidence).
# String/fret survive in every format:
#   MIDI     one channel per (track, string); fret = pitch - open-string pitch
#   MusicXML <notations><technical><string>/<fret> on a TAB staff + <harmony>
#   alphaTex fret.string.duration tokens
# Known losses (documented, not silent): per-measure confidence has no home in
# any standard format (MusicXML can carry it as non-standard direction words
# with --include-confidence); alphaTex bend detail is dropped; MIDI chord
# labels/sections become marker meta events only.
# ============================================================================

def load_spec_any(path: Path) -> dict[str, Any]:
    """Load tab.json directly, or convert a .gp3/.gp4/.gp5 file to spec form."""
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return gp_song_to_tab_json(gp.parse(str(path)))


def beat_duration_beats(spec_d: str | int) -> float:
    """Duration spec ('8', '4.', '8t') -> length in quarter-note beats."""
    val, is_dotted, enters, times = parse_duration_spec(spec_d)
    beats = 4.0 / val
    if is_dotted:
        beats *= 1.5
    if enters != 1:
        beats *= times / enters
    return beats


def note_flag_list(note_entry: list[Any]) -> list[Any]:
    """Normalise the optional 3rd element of [string, fret, flags]."""
    if len(note_entry) < 3 or note_entry[2] is None:
        return []
    raw = note_entry[2]
    if isinstance(raw, str):
        return [t.strip() for t in raw.split(",") if t.strip()]
    if isinstance(raw, list):
        return list(raw)
    return [raw]


def bend_semitones(flags: list[Any]) -> tuple[str, float] | None:
    """Return (kind, semitones) for bend flags: b/br/pb + whole-steps, or dict."""
    for f in flags:
        if isinstance(f, dict) and f.get("type") in ("bend", "bendRelease", "prebend"):
            kind = {"bend": "b", "bendRelease": "br", "prebend": "pb"}[f["type"]]
            return kind, float(f.get("semitones", 2.0))
        if isinstance(f, str):
            m = re.match(r"^(br|pb|b)(\d*(?:\.\d+)?)$", f.strip().lower())
            if m:
                steps = float(m.group(2) or "1")
                return m.group(1), steps * 2.0  # flag unit is whole steps
    return None


def normalized_tracks(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand patterns/arrangement and resolve tuning/instrument per track."""
    out: list[dict[str, Any]] = []
    for tr in spec.get("tracks", []):
        tuning = resolve_tuning(tr.get("tuning", "standard"))
        out.append({
            "name": str(tr.get("name", "Track")),
            "instrument": resolve_instrument(tr.get("instrument", 27)),
            "tuning": tuning,  # open-string MIDI, string 1 (high) first
            "capo": int(tr.get("capo", 0) or 0),
            "volume": int(tr.get("volume", 104) or 104),
            "pan": int(tr.get("pan", 64) if tr.get("pan") is not None else 64),
            "is_percussion": bool(tr.get("is_percussion")),
            "measures": expand_track_measures(tr),
        })
    return out


def spec_bar_starts_beats(spec: dict[str, Any], tracks: list[dict[str, Any]]) -> list[float]:
    """Cumulative bar start positions in beats, honouring time-sig changes."""
    default_ts = spec.get("time_signature", "4/4")
    n_bars = max((len(t["measures"]) for t in tracks), default=0)
    starts: list[float] = []
    cur_ts = default_ts
    pos = 0.0
    ref = tracks[0]["measures"] if tracks else []
    for i in range(n_bars):
        if i < len(ref) and ref[i].get("time_signature"):
            cur_ts = ref[i]["time_signature"]
        starts.append(pos)
        num, den = parse_time_sig(cur_ts)
        pos += num * 4.0 / den
    return starts


def iter_spec_notes(spec: dict[str, Any], tracks: list[dict[str, Any]]):
    """Yield note dicts: track/bar indices, onset+duration in beats, string,
    fret (int or 'x'), pitch (None for dead notes), flags."""
    bar_starts = spec_bar_starts_beats(spec, tracks)
    for ti, tr in enumerate(tracks):
        for mi, meas in enumerate(tr["measures"]):
            t = bar_starts[mi] if mi < len(bar_starts) else mi * 4.0
            for beat in meas.get("beats", []):
                dur = beat_duration_beats(beat.get("d", "4"))
                for entry in beat.get("n", []) or []:
                    string = int(entry[0])
                    fret = entry[1]
                    flags = note_flag_list(entry)
                    if tr["is_percussion"]:
                        pitch = int(fret) if isinstance(fret, int) else None
                    elif fret == "x" or "x" in flags:
                        pitch = None
                    elif 1 <= string <= len(tr["tuning"]):
                        pitch = tr["tuning"][string - 1] + tr["capo"] + int(fret)
                    else:
                        continue
                    yield {
                        "track": ti, "bar": mi, "onset": t, "dur": dur,
                        "string": string, "fret": fret, "pitch": pitch,
                        "flags": flags,
                    }
                t += dur


def allocate_string_channels(tracks: list[dict[str, Any]]) -> tuple[dict[tuple[int, int], int], list[str]]:
    """One MIDI channel per (track, string) so string/fret round-trip.

    Channel 9 is GM drums: it is skipped while the total string count fits
    in the remaining 15 channels. A full 2-guitar + bass score needs all 16,
    in which case channel 9 is used for one string (correct pitch/string on
    re-import, drum timbre in naive GM players -- use --track-channels for
    playback files). Beyond 16 strings channels wrap and string recovery
    becomes ambiguous; that is reported as a warning, never silent.
    """
    warnings: list[str] = []
    total_strings = sum(1 if t["is_percussion"] else len(t["tuning"]) for t in tracks)
    pool = [c for c in range(16) if c != 9] if total_strings <= 15 else list(range(16))
    if total_strings > 16:
        warnings.append(
            f"{total_strings} strings exceed 16 MIDI channels; channels wrap and "
            "string recovery on re-import will be ambiguous for wrapped tracks")
    elif total_strings == 16:
        warnings.append(
            "16 strings use every MIDI channel including ch10 (GM drums); "
            "one string will sound as drums in naive players (use --track-channels for playback)")
    mapping: dict[tuple[int, int], int] = {}
    idx = 0
    for ti, tr in enumerate(tracks):
        if tr["is_percussion"]:
            mapping[(ti, 0)] = 9
            continue
        for string in range(1, len(tr["tuning"]) + 1):
            mapping[(ti, string)] = pool[idx % len(pool)]
            idx += 1
    return mapping, warnings


def _vlq(value: int) -> bytes:
    value = max(0, int(value))
    chunks = [value & 0x7F]
    value >>= 7
    while value:
        chunks.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(chunks))


def _midi_track_bytes(events: list[tuple[int, int, bytes]]) -> bytes:
    """events: (tick, order, payload-without-delta) -> MTrk chunk."""
    events = sorted(events, key=lambda e: (e[0], e[1]))
    body = bytearray()
    last = 0
    for tick, _order, payload in events:
        body += _vlq(tick - last)
        body += payload
        last = tick
    body += _vlq(0) + b"\xff\x2f\x00"  # end of track
    return b"MTrk" + len(body).to_bytes(4, "big") + bytes(body)


def _meta(kind: int, data: bytes) -> bytes:
    return b"\xff" + bytes([kind]) + _vlq(len(data)) + data


def export_midi(spec: dict[str, Any], string_channels: bool = True) -> tuple[bytes, dict[str, Any]]:
    """Hand-written Standard MIDI File (format 1, 960 PPQ), zero dependencies."""
    tracks = normalized_tracks(spec)
    tempo = float(spec.get("tempo", 120) or 120)
    bar_starts = spec_bar_starts_beats(spec, tracks)
    chan_map, warnings = allocate_string_channels(tracks)
    if not string_channels:
        chan_map = {(ti, s): (9 if tr["is_percussion"] else [c for c in range(16) if c != 9][ti % 15])
                    for ti, tr in enumerate(tracks)
                    for s in range(0, len(tr["tuning"]) + 1)}

    # Conductor track: title, tempo map, time signatures, section markers.
    conductor: list[tuple[int, int, bytes]] = []
    title = f"{spec.get('title', 'Untitled')} - {spec.get('artist', '')}".strip(" -")
    conductor.append((0, 0, _meta(0x03, title.encode("utf-8", "replace"))))
    cur_tempo = tempo
    conductor.append((0, 1, _meta(0x51, int(round(60_000_000 / cur_tempo)).to_bytes(3, "big"))))
    cur_ts = spec.get("time_signature", "4/4")
    ref_measures = tracks[0]["measures"] if tracks else []
    seen_sections: set[tuple[int, str]] = set()
    for mi, meas in enumerate(ref_measures):
        tick = int(round(bar_starts[mi] * QUARTER_TICKS))
        if meas.get("time_signature") and meas["time_signature"] != cur_ts:
            cur_ts = meas["time_signature"]
            num, den = parse_time_sig(cur_ts)
            conductor.append((tick, 1, _meta(0x58, bytes([num, int(math.log2(den)), 24, 8]))))
        if meas.get("tempo") and float(meas["tempo"]) != cur_tempo:
            cur_tempo = float(meas["tempo"])
            conductor.append((tick, 1, _meta(0x51, int(round(60_000_000 / cur_tempo)).to_bytes(3, "big"))))
        section = meas.get("section") or meas.get("marker")
        if section and (mi, str(section)) not in seen_sections:
            seen_sections.add((mi, str(section)))
            conductor.append((tick, 2, _meta(0x06, str(section).encode("utf-8", "replace"))))
    num, den = parse_time_sig(spec.get("time_signature", "4/4"))
    conductor.append((0, 1, _meta(0x58, bytes([num, int(math.log2(den)), 24, 8]))))

    notes = list(iter_spec_notes(spec, tracks))
    # Next onset per (track, string) caps let-ring extension.
    by_string: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for n in notes:
        by_string.setdefault((n["track"], n["string"]), []).append(n)
    for lst in by_string.values():
        lst.sort(key=lambda n: n["onset"])
        for cur, nxt in zip(lst, lst[1:]):
            cur["next_onset"] = nxt["onset"]

    track_chunks = [_midi_track_bytes(conductor)]
    exported = 0
    for ti, tr in enumerate(tracks):
        events: list[tuple[int, int, bytes]] = []
        events.append((0, 0, _meta(0x03, tr["name"].encode("utf-8", "replace"))))
        channels_used = sorted({chan_map[(ti, s)] for s in range(1, len(tr["tuning"]) + 1)}
                               if not tr["is_percussion"] else {9})
        for ch in channels_used:
            if not tr["is_percussion"]:
                events.append((0, 0, bytes([0xC0 | ch, tr["instrument"] & 0x7F])))
            events.append((0, 0, bytes([0xB0 | ch, 7, max(0, min(127, tr["volume"]))])))
            events.append((0, 0, bytes([0xB0 | ch, 10, max(0, min(127, tr["pan"]))])))
        open_tie: dict[int, dict[str, Any]] = {}  # string -> sounding note record
        pending_offs: list[tuple[int, int, int]] = []  # (tick, channel, pitch)

        def flush_off(rec: dict[str, Any], end_tick: int) -> None:
            pending_offs.append((max(end_tick, rec["on_tick"] + 30), rec["channel"], rec["pitch"]))

        for n in [x for x in notes if x["track"] == ti]:
            on_tick = int(round(n["onset"] * QUARTER_TICKS))
            dur_ticks = max(30, int(round(n["dur"] * QUARTER_TICKS)))
            flags = [f for f in n["flags"] if isinstance(f, str)]
            if "t" in flags and n["string"] in open_tie:
                rec = open_tie[n["string"]]
                rec["end_tick"] = on_tick + int(dur_ticks * 0.94)
                continue
            if n["string"] in open_tie:
                rec = open_tie.pop(n["string"])
                flush_off(rec, min(on_tick, rec["end_tick"]))
            ch = chan_map[(ti, 0 if tr["is_percussion"] else n["string"])]
            pitch = n["pitch"]
            if pitch is None:  # dead/muted: open-string pitch, thud velocity
                pitch = tr["tuning"][n["string"] - 1] + tr["capo"] if 1 <= n["string"] <= len(tr["tuning"]) else 40
                vel = 30
                dur_ticks = min(dur_ticks, QUARTER_TICKS // 8)
            else:
                vel = 96
                if "g" in flags:
                    vel = 45
                if "ac" in flags:
                    vel = 112
                if "ha" in flags:
                    vel = 124
            pitch = max(0, min(127, int(pitch)))
            end_tick = on_tick + int(dur_ticks * 0.94)
            if "pm" in flags:
                end_tick = min(end_tick, on_tick + int(round(0.14 * tempo / 60.0 * QUARTER_TICKS)))
            if "lr" in flags:
                ring_end = on_tick + int(dur_ticks * 1.8)
                if n.get("next_onset") is not None:
                    ring_end = min(ring_end, int(round(n["next_onset"] * QUARTER_TICKS)) - 10)
                end_tick = max(end_tick, ring_end)
            bend = bend_semitones(n["flags"])
            if bend:
                kind, semis = bend
                span = max(60, int(dur_ticks * 0.5))
                steps = 8
                for i in range(steps + 1):
                    frac = i / steps
                    if kind == "pb":
                        cur = semis
                    elif kind == "br":
                        cur = semis * (frac * 2 if frac < 0.5 else 2 - frac * 2)
                    else:
                        cur = semis * frac
                    val = int(max(0, min(16383, 8192 + cur / 2.0 * 8192)))  # default +-2 st range
                    tick = on_tick + int(span * frac) if kind != "pb" else on_tick
                    events.append((tick, 1 if i == 0 else 4,
                                   bytes([0xE0 | ch, val & 0x7F, (val >> 7) & 0x7F])))
                events.append((end_tick, 1, bytes([0xE0 | ch, 0x00, 0x40])))  # reset
            events.append((on_tick, 3, bytes([0x90 | ch, pitch, vel])))
            open_tie[n["string"]] = {"on_tick": on_tick, "end_tick": end_tick,
                                     "channel": ch, "pitch": pitch}
            exported += 1
        for rec in open_tie.values():
            flush_off(rec, rec["end_tick"])
        for tick, ch, pitch in pending_offs:
            events.append((tick, 2, bytes([0x80 | ch, pitch, 0])))
        track_chunks.append(_midi_track_bytes(events))

    header = b"MThd" + (6).to_bytes(4, "big") + (1).to_bytes(2, "big") \
        + len(track_chunks).to_bytes(2, "big") + QUARTER_TICKS.to_bytes(2, "big")
    stats = {"format": "midi", "notes": exported, "tracks": len(tracks),
             "string_channels": string_channels, "warnings": warnings}
    return header + b"".join(track_chunks), stats


_PITCH_STEP = [(0, "C", 0), (1, "C", 1), (2, "D", 0), (3, "D", 1), (4, "E", 0),
               (5, "F", 0), (6, "F", 1), (7, "G", 0), (8, "G", 1), (9, "A", 0),
               (10, "A", 1), (11, "B", 0)]
_NOTE_TYPE = {1: "whole", 2: "half", 4: "quarter", 8: "eighth", 16: "16th", 32: "32nd"}
_KEY_FIFTHS = {
    "C": (0, "major"), "G": (1, "major"), "D": (2, "major"), "A": (3, "major"),
    "E": (4, "major"), "B": (5, "major"), "F#": (6, "major"), "F": (-1, "major"),
    "Bb": (-2, "major"), "Eb": (-3, "major"), "Ab": (-4, "major"), "Db": (-5, "major"),
    "Am": (0, "minor"), "Em": (1, "minor"), "Bm": (2, "minor"), "F#m": (3, "minor"),
    "C#m": (4, "minor"), "G#m": (5, "minor"), "Dm": (-1, "minor"), "Gm": (-2, "minor"),
    "Cm": (-3, "minor"), "Fm": (-4, "minor"), "Bbm": (-5, "minor"),
}
_CHORD_KIND = [
    (r"^maj7", "major-seventh"), (r"^M7", "major-seventh"), (r"^m7b5", "half-diminished"),
    (r"^ø", "half-diminished"), (r"^dim7", "diminished-seventh"), (r"^dim", "diminished"),
    (r"^aug", "augmented"), (r"^mMaj7", "major-minor"), (r"^m7", "minor-seventh"),
    (r"^m6", "minor-sixth"), (r"^m9", "minor-ninth"), (r"^m11", "minor-11th"),
    (r"^m", "minor"), (r"^7sus4", "suspended-fourth"), (r"^sus4", "suspended-fourth"),
    (r"^sus2", "suspended-second"), (r"^sus", "suspended-fourth"),
    (r"^add9", "major"), (r"^6/9", "major-sixth"), (r"^6", "major-sixth"),
    (r"^9", "dominant-ninth"), (r"^11", "dominant-11th"), (r"^13", "dominant-13th"),
    (r"^7", "dominant"), (r"^5", "power"), (r"^$", "major"),
]


def parse_chord_label(label: str) -> dict[str, Any] | None:
    """'F#m7/G#' -> root/alter/kind/bass for MusicXML <harmony>."""
    m = re.match(r"^([A-G])([#b]?)([^/]*)(?:/([A-G])([#b]?))?$", str(label).strip())
    if not m:
        return None
    root, alter_s, suffix, bass, bass_alter_s = m.groups()
    alter = {"#": 1, "b": -1, "": 0}[alter_s]
    kind = "other"
    for pat, name in _CHORD_KIND:
        if re.match(pat, suffix):
            kind = name
            break
    out: dict[str, Any] = {"root": root, "alter": alter, "kind": kind, "text": str(label)}
    if bass:
        out["bass"] = bass
        out["bass_alter"] = {"#": 1, "b": -1, "": 0}[bass_alter_s]
    return out


def export_musicxml(spec: dict[str, Any], include_confidence: bool = False) -> tuple[str, dict[str, Any]]:
    """Hand-written MusicXML 4.0 partwise score, TAB staff, zero dependencies."""
    import xml.etree.ElementTree as ET

    tracks = normalized_tracks(spec)
    tempo = float(spec.get("tempo", 120) or 120)
    div = 24  # divisions per quarter: dotted + triplet durations stay integral
    chan_map, warnings = allocate_string_channels(tracks)

    score = ET.Element("score-partwise", {"version": "4.0"})
    work = ET.SubElement(score, "work")
    ET.SubElement(work, "work-title").text = str(spec.get("title", "Untitled"))
    ident = ET.SubElement(score, "identification")
    if spec.get("artist"):
        ET.SubElement(ident, "creator", {"type": "composer"}).text = str(spec["artist"])
    encoding = ET.SubElement(ident, "encoding")
    ET.SubElement(encoding, "software").text = "ai-guitar-tab gp_tool export"
    part_list = ET.SubElement(score, "part-list")
    for ti, tr in enumerate(tracks):
        sp = ET.SubElement(part_list, "score-part", {"id": f"P{ti + 1}"})
        ET.SubElement(sp, "part-name").text = tr["name"]
        midi_inst = ET.SubElement(sp, "midi-instrument", {"id": f"P{ti + 1}-I1"})
        first_ch = chan_map.get((ti, 1), 0)
        ET.SubElement(midi_inst, "midi-channel").text = str(first_ch + 1)
        ET.SubElement(midi_inst, "midi-program").text = str(tr["instrument"] + 1)

    exported = 0
    harmony_count = 0
    for ti, tr in enumerate(tracks):
        nstr = len(tr["tuning"])
        part = ET.SubElement(score, "part", {"id": f"P{ti + 1}"})
        cur_ts = spec.get("time_signature", "4/4")
        for mi, meas in enumerate(tr["measures"]):
            measure = ET.SubElement(part, "measure", {"number": str(mi + 1)})
            ts_changed = bool(meas.get("time_signature")) and meas["time_signature"] != cur_ts
            if meas.get("time_signature"):
                cur_ts = meas["time_signature"]
            if mi == 0 or ts_changed:
                attr = ET.SubElement(measure, "attributes")
                if mi == 0:
                    ET.SubElement(attr, "divisions").text = str(div)
                    fifths, mode = _KEY_FIFTHS.get(str(spec.get("key", "C")).strip(), (0, "major"))
                    key_el = ET.SubElement(attr, "key")
                    ET.SubElement(key_el, "fifths").text = str(fifths)
                    ET.SubElement(key_el, "mode").text = mode
                num, den = parse_time_sig(cur_ts)
                time_el = ET.SubElement(attr, "time")
                ET.SubElement(time_el, "beats").text = str(num)
                ET.SubElement(time_el, "beat-type").text = str(den)
                if mi == 0:
                    clef = ET.SubElement(attr, "clef")
                    ET.SubElement(clef, "sign").text = "TAB"
                    ET.SubElement(clef, "line").text = str(max(1, nstr - 1))
                    sd = ET.SubElement(attr, "staff-details")
                    ET.SubElement(sd, "staff-lines").text = str(nstr)
                    if tr["capo"]:
                        ET.SubElement(sd, "capo").text = str(tr["capo"])
                    for line in range(1, nstr + 1):  # line 1 = bottom = lowest string
                        open_pitch = tr["tuning"][nstr - line]
                        st = ET.SubElement(sd, "staff-tuning", {"line": str(line)})
                        _, step, alter = _PITCH_STEP[open_pitch % 12]
                        ET.SubElement(st, "tuning-step").text = step
                        if alter:
                            ET.SubElement(st, "tuning-alter").text = str(alter)
                        ET.SubElement(st, "tuning-octave").text = str(open_pitch // 12 - 1)
            if mi == 0 and ti == 0 or meas.get("tempo"):
                m_tempo = float(meas.get("tempo", tempo))
                direction = ET.SubElement(measure, "direction", {"placement": "above"})
                dt = ET.SubElement(direction, "direction-type")
                metro = ET.SubElement(dt, "metronome")
                ET.SubElement(metro, "beat-unit").text = "quarter"
                ET.SubElement(metro, "per-minute").text = f"{m_tempo:g}"
                ET.SubElement(direction, "sound", {"tempo": f"{m_tempo:g}"})
            section = meas.get("section") or meas.get("marker")
            if section:
                direction = ET.SubElement(measure, "direction", {"placement": "above"})
                dt = ET.SubElement(direction, "direction-type")
                ET.SubElement(dt, "rehearsal").text = str(section)
            if include_confidence and meas.get("confidence") is not None:
                direction = ET.SubElement(measure, "direction", {"placement": "below"})
                dt = ET.SubElement(direction, "direction-type")
                ET.SubElement(dt, "words").text = f"confidence: {float(meas['confidence']):.2f}"
            for beat in meas.get("beats", []):
                val, is_dotted, enters, times = parse_duration_spec(beat.get("d", "4"))
                dur_div = int(round(beat_duration_beats(beat.get("d", "4")) * div))
                if beat.get("chord"):
                    parsed = parse_chord_label(str(beat["chord"]))
                    if parsed:
                        harmony_count += 1
                        harm = ET.SubElement(measure, "harmony")
                        root_el = ET.SubElement(harm, "root")
                        ET.SubElement(root_el, "root-step").text = parsed["root"]
                        if parsed["alter"]:
                            ET.SubElement(root_el, "root-alter").text = str(parsed["alter"])
                        ET.SubElement(harm, "kind", {"text": parsed["text"]}).text = parsed["kind"]
                        if parsed.get("bass"):
                            bass_el = ET.SubElement(harm, "bass")
                            ET.SubElement(bass_el, "bass-step").text = parsed["bass"]
                            if parsed["bass_alter"]:
                                ET.SubElement(bass_el, "bass-alter").text = str(parsed["bass_alter"])
                entries = beat.get("n", []) or []
                if not entries:
                    note = ET.SubElement(measure, "note")
                    ET.SubElement(note, "rest")
                    ET.SubElement(note, "duration").text = str(dur_div)
                    ET.SubElement(note, "voice").text = "1"
                    ET.SubElement(note, "type").text = _NOTE_TYPE[val]
                    if is_dotted:
                        ET.SubElement(note, "dot")
                    if enters != 1:
                        tm = ET.SubElement(note, "time-modification")
                        ET.SubElement(tm, "actual-notes").text = str(enters)
                        ET.SubElement(tm, "normal-notes").text = str(times)
                    continue
                for ni, entry in enumerate(entries):
                    string, fret = int(entry[0]), entry[1]
                    flags = note_flag_list(entry)
                    flag_strs = [f for f in flags if isinstance(f, str)]
                    dead = fret == "x" or "x" in flag_strs
                    if tr["is_percussion"]:
                        pitch = int(fret) if isinstance(fret, int) else 40
                    elif dead:
                        pitch = tr["tuning"][string - 1] + tr["capo"]
                    else:
                        pitch = tr["tuning"][string - 1] + tr["capo"] + int(fret)
                    note = ET.SubElement(measure, "note")
                    if ni > 0:
                        ET.SubElement(note, "chord")
                    pitch_el = ET.SubElement(note, "pitch")
                    _, step, alter = _PITCH_STEP[pitch % 12]
                    ET.SubElement(pitch_el, "step").text = step
                    if alter:
                        ET.SubElement(pitch_el, "alter").text = str(alter)
                    ET.SubElement(pitch_el, "octave").text = str(pitch // 12 - 1)
                    ET.SubElement(note, "duration").text = str(dur_div)
                    if "t" in flag_strs:
                        ET.SubElement(note, "tie", {"type": "stop"})
                    ET.SubElement(note, "voice").text = "1"
                    ET.SubElement(note, "type").text = _NOTE_TYPE[val]
                    if is_dotted:
                        ET.SubElement(note, "dot")
                    if enters != 1:
                        tm = ET.SubElement(note, "time-modification")
                        ET.SubElement(tm, "actual-notes").text = str(enters)
                        ET.SubElement(tm, "normal-notes").text = str(times)
                    if dead:
                        ET.SubElement(note, "notehead").text = "x"
                    notations = ET.SubElement(note, "notations")
                    if "t" in flag_strs:
                        ET.SubElement(notations, "tied", {"type": "stop"})
                    tech = ET.SubElement(notations, "technical")
                    ET.SubElement(tech, "string").text = str(string)
                    ET.SubElement(tech, "fret").text = str(0 if dead else fret)
                    bend = bend_semitones(flags)
                    if bend:
                        bend_el = ET.SubElement(tech, "bend")
                        ET.SubElement(bend_el, "bend-alter").text = f"{bend[1]:g}"
                        if bend[0] == "br":
                            ET.SubElement(bend_el, "release")
                        if bend[0] == "pb":
                            ET.SubElement(bend_el, "pre-bend")
                    if "st" in flag_strs or "ac" in flag_strs or "ha" in flag_strs:
                        artic = ET.SubElement(notations, "articulations")
                        if "st" in flag_strs:
                            ET.SubElement(artic, "staccato")
                        if "ac" in flag_strs or "ha" in flag_strs:
                            ET.SubElement(artic, "accent")
                    exported += 1
    ET.indent(score, space=" ")
    body = ET.tostring(score, encoding="unicode")
    text = ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
            '"http://www.musicxml.org/dtds/partwise.dtd">\n' + body + "\n")
    stats = {"format": "musicxml", "notes": exported, "tracks": len(tracks),
             "harmony_labels": harmony_count, "warnings": warnings}
    return text, stats


def _midi_pitch_name(pitch: int) -> str:
    _, step, alter = _PITCH_STEP[pitch % 12]
    return f"{step}{'#' if alter else ''}{pitch // 12 - 1}"


def export_alphatex(spec: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """alphaTex text for alphaTab players. Chord labels and bend detail have
    no verified alphaTex encoding here, so they are emitted as comments."""
    tracks = normalized_tracks(spec)
    tempo = float(spec.get("tempo", 120) or 120)
    num, den = parse_time_sig(spec.get("time_signature", "4/4"))
    lines = [
        f'\\title "{spec.get("title", "Untitled")}"',
        f'\\artist "{spec.get("artist", "")}"',
        f"\\tempo {tempo:g}",
        f"\\ts ({num} {den})",
        "// exported by ai-guitar-tab gp_tool; chord labels/bends in comments",
    ]
    exported = 0
    bend_dropped = 0
    for tr in tracks:
        lines.append(f'\\track "{tr["name"]}"')
        tuning_names = " ".join(_midi_pitch_name(p) for p in tr["tuning"])
        lines.append(f"\\tuning ({tuning_names})")
        lines.append(f"\\instrument {tr['instrument']}")
        if tr["capo"]:
            lines.append(f"// capo: {tr['capo']} (fret numbers are relative to capo)")
        for mi, meas in enumerate(tr["measures"]):
            beat_toks: list[str] = []
            chord_comments: list[str] = []
            beat_pos = 0.0
            for beat in meas.get("beats", []):
                val, is_dotted, enters, _times = parse_duration_spec(beat.get("d", "4"))
                effects = []
                if is_dotted:
                    effects.append("d")
                if enters == 3:
                    effects.append("tu 3")
                eff = "{" + " ".join(effects) + "}" if effects else ""
                if beat.get("chord"):
                    chord_comments.append(f"// bar {mi + 1} beat {beat_pos + 1:g} chord: {beat['chord']}")
                entries = beat.get("n", []) or []
                if not entries:
                    beat_toks.append(f"r.{val}{eff}")
                else:
                    toks = []
                    for entry in entries:
                        string, fret = int(entry[0]), entry[1]
                        flags = note_flag_list(entry)
                        if bend_semitones(flags):
                            bend_dropped += 1
                        toks.append(f"{fret}.{string}")
                        exported += 1
                    if len(toks) == 1:
                        beat_toks.append(f"{toks[0]}.{val}{eff}")
                    else:
                        beat_toks.append("(" + " ".join(toks) + f").{val}{eff}")
                beat_pos += beat_duration_beats(beat.get("d", "4"))
            lines.extend(chord_comments)
            section = meas.get("section") or meas.get("marker")
            prefix = f'\\section "{section}" ' if section else ""
            lines.append(prefix + " ".join(beat_toks) + " |")
    warnings = []
    if bend_dropped:
        warnings.append(f"{bend_dropped} bend(s) not representable in exported alphaTex subset")
    stats = {"format": "alphatex", "notes": exported, "tracks": len(tracks), "warnings": warnings}
    return "\n".join(lines) + "\n", stats



# ============================================================================
# HTML preview: single self-contained file, embedded tab data, no external
# references. Confidence colour bars + low-confidence filter, section/chord
# labels, click-a-bar audition and full-track playback via WebAudio
# Karplus-Strong plucks, tempo slider. Works offline in any browser.
# ============================================================================

_PREVIEW_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ — tab preview</title>
<style>
body{font-family:ui-monospace,Menlo,Consolas,monospace;background:#14161a;color:#e8e8e8;margin:16px}
h1{font-size:18px} .sub{color:#9aa;font-size:13px}
.controls{position:sticky;top:0;background:#14161ae8;padding:8px 0;z-index:5;display:flex;flex-wrap:wrap;gap:10px;align-items:center}
button,select,input{background:#23262d;color:#eee;border:1px solid #444;border-radius:6px;padding:5px 10px}
button{cursor:pointer} button:hover{border-color:#7ab}
.bar{display:inline-block;vertical-align:top;margin:4px;padding:6px 8px;border:1px solid #333;border-radius:8px;cursor:pointer;min-width:150px}
.bar:hover{border-color:#7ab}.bar.playing{outline:2px solid #fc5}
.bar.low{border-color:#a44}
.bar.conflict{border-color:#e55;background:#261618}
.bar.check{border-color:#d93;background:#231f14}
.badge{font-size:10px;padding:1px 5px;border-radius:4px;margin-left:4px;font-weight:700}
.badge.conflict{background:#a22;color:#fff}
.badge.check{background:#862;color:#fff}
.badge.trust{background:#263;color:#cfc}
.bh{font-size:11px;color:#9cf;display:flex;justify-content:space-between;gap:8px}
.conf{height:5px;border-radius:3px;background:#333;margin:3px 0}.conf i{display:block;height:100%;border-radius:3px}
pre{margin:2px 0;font-size:12px;line-height:1.35;white-space:pre}
.chord{color:#fc5;font-size:11px;min-height:13px}
#detail{background:#1c1f26;border:1px solid #444;border-radius:8px;padding:10px;margin:10px 0;white-space:pre-wrap}
.legend{font-size:12px;color:#9aa}
</style></head><body>
<h1>__TITLE__ <span class="sub">__ARTIST__ · __TEMPO__ BPM · __KEY__</span></h1>
<div class="controls">
 <select id="track"></select>
 <button id="playTrack">▶ 当前轨</button>
 <button id="playAll">▶ 全部轨</button>
 <button id="stop">■ 停止</button>
 <label>速度 <input id="tempo" type="range" min="40" max="160" value="100"> <span id="tempoV">100%</span></label>
 <label><input id="lowonly" type="checkbox"> 只看低置信 ≤
   <input id="lowth" type="range" min="30" max="90" value="60"> <span id="lowthV">0.60</span></label>
 <label><input id="voteonly" type="checkbox"> 只看分歧 (CONFLICT/CHECK)</label>
 <label><input id="clickAll" type="checkbox" checked> 点击试听含全部轨</label>
 <span class="legend">色条 = confidence（绿高→红低）；点击小节试听+详情</span>
</div>
<div id="detail">点击任意小节查看详情并试听（WebAudio Karplus-Strong 拨弦合成，离线可用）。</div>
<div id="grid"></div>
<script>
const SPEC = __DATA__;
let actx = null, master = null, timers = [], sources = [];
const ksCache = {};
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
function ensureCtx(){
  if(!actx){ actx = new (window.AudioContext || window.webkitAudioContext)();
    master = actx.createGain(); master.gain.value = 0.9; master.connect(actx.destination); }
  if(actx.state === "suspended") actx.resume();
}
function ksBuffer(pitch){
  if(ksCache[pitch]) return ksCache[pitch];
  const freq = 440 * Math.pow(2, (pitch - 69) / 12);
  const sr = actx.sampleRate, n = Math.floor(sr * 2.5);
  const buf = actx.createBuffer(1, n, sr), y = buf.getChannelData(0);
  const p = Math.max(2, Math.round(sr / freq));
  let seed = 12345 + pitch * 7919;
  const rnd = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x40000000 - 1;
  for(let i = 0; i < p; i++) y[i] = rnd();
  const g = Math.pow(10, -3 / (freq * 1.8));
  for(let i = p; i < n; i++) y[i] = g * 0.5 * (y[i - p] + (y[i - p + 1] || y[i - p]));
  ksCache[pitch] = buf;
  return buf;
}
function pluck(pitch, t, vel){
  const src = actx.createBufferSource(); src.buffer = ksBuffer(pitch);
  const gn = actx.createGain(); gn.gain.value = vel;
  const lp = actx.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 4200;
  src.connect(lp); lp.connect(gn); gn.connect(master);
  src.start(t); sources.push(src);
}
function scheduleMeasure(tr, mi, t0, spb){
  let t = t0;
  const meas = tr.measures[mi];
  if(!meas) return t;
  for(const b of meas.beats){
    for(const n of b.n){
      if(n[1] === "x") continue;
      pluck(tr.tuning[n[0] - 1] + tr.capo + n[1], t, 0.42);
    }
    t += b.d * spb;
  }
  return t;
}
function barBeats(tr, mi){
  const meas = tr.measures[mi];
  return meas ? meas.beats.reduce((a, b) => a + b.d, 0) : 4;
}
function confColor(c){ return c == null ? "#555" : "hsl(" + Math.round(c * 120) + ",70%,45%)"; }
function currentTrack(){ return SPEC.tracks[+document.getElementById("track").value]; }
function spbNow(){ return 60 / SPEC.tempo / (+document.getElementById("tempo").value / 100); }
function render(){
  const tr = currentTrack();
  const lowOnly = document.getElementById("lowonly").checked;
  const voteOnly = document.getElementById("voteonly").checked;
  const lowTh = +document.getElementById("lowth").value / 100;
  const grid = document.getElementById("grid"); grid.innerHTML = "";
  tr.measures.forEach((m, mi) => {
    const vt = m.vote ? m.vote.tier : null;
    if(lowOnly && !(m.confidence != null && m.confidence <= lowTh)) return;
    if(voteOnly && !(vt === "CONFLICT" || vt === "CHECK")) return;
    const div = document.createElement("div");
    let cls = "bar";
    if(vt === "CONFLICT") cls += " conflict";
    else if(vt === "CHECK") cls += " check";
    else if(m.confidence != null && m.confidence <= lowTh) cls += " low";
    div.className = cls;
    div.id = "bar-" + mi;
    const chords = m.chords.map(c => c[1]).join(" ");
    const staff = tr.labels.map(s => s + "|");
    for(const b of m.beats){
      const col = Array(tr.tuning.length).fill("-");
      for(const n of b.n) col[n[0] - 1] = String(n[1]) + (n[2] ? "b" : "");
      const w = Math.max(3, ...col.map(c => c.length + 1));
      col.forEach((c, i) => staff[i] += c.padEnd(w, "-"));
    }
    const vBadge = vt === "CONFLICT" ? '<span class="badge conflict">[!] CONFLICT</span>'
      : vt === "CHECK" ? '<span class="badge check">[?] CHECK</span>'
      : vt === "TRUST" ? '<span class="badge trust">[✓] TRUST</span>' : "";
    div.innerHTML =
      '<div class="bh"><span>' + (m.section ? "[" + esc(m.section) + "] " : "") + "M" + (mi + 1) + vBadge + "</span><span>"
      + (m.confidence != null ? m.confidence.toFixed(2) : "") + "</span></div>"
      + '<div class="conf"><i style="width:' + (m.confidence != null ? m.confidence * 100 : 0)
      + "%;background:" + confColor(m.confidence) + '"></i></div>'
      + '<div class="chord">' + esc(chords) + "</div><pre>" + esc(staff.map(s => s + "|").join("\n")) + "</pre>";
    div.onclick = () => {
      ensureCtx(); stopAll();
      const t0 = actx.currentTime + 0.05, spb = spbNow();
      if(document.getElementById("clickAll").checked)
        SPEC.tracks.forEach(t2 => scheduleMeasure(t2, mi, t0, spb));
      else scheduleMeasure(tr, mi, t0, spb);
      let voteTxt = "";
      if(m.vote){
        const tv = m.vote.total_voters || 3, mv = m.vote.min_votes || 2;
        voteTxt = "\nVote Radar: " + m.vote.tier
          + " (" + tv + "/" + tv + ":" + m.vote.unanimous
          + ", " + mv + "/" + tv + ":" + m.vote.majority
          + ", 1/" + tv + ":" + m.vote.disputed
          + ", agree=" + Math.round((m.vote.agreement_ratio || 0) * 100) + "%)";
        if(m.vote.disputed_notes && m.vote.disputed_notes.length){
          voteTxt += "\nDisputed (1/" + tv + "): " + m.vote.disputed_notes.map(
            d => "beat " + d.beat + " " + d.note + " [" + (d.sources || []).join("+") + "]"
          ).join(" | ");
        }
      }
      document.getElementById("detail").textContent =
        "Track " + tr.name + " · Bar " + (mi + 1) + (m.section ? " [" + m.section + "]" : "")
        + " · confidence=" + (m.confidence != null ? m.confidence.toFixed(2) : "n/a")
        + " · chords=" + (m.chords.map(c => c[1] + "@" + (c[0] + 1)).join(" ") || "-") + "\n"
        + m.beats.map(b => b.d + ":" + (b.n.map(n => n[0] + "弦" + n[1] + "品").join(",") || "rest")).join("  ")
        + voteTxt;
    };
    grid.appendChild(div);
  });
}
function stopAll(){
  timers.forEach(clearTimeout); timers = [];
  sources.forEach(s => { try { s.stop(); } catch(e) {} });
  sources = [];
  document.querySelectorAll(".playing").forEach(e => e.classList.remove("playing"));
}
function play(tracksToPlay){
  ensureCtx(); stopAll();
  const spb = spbNow(), ref = currentTrack();
  let t = actx.currentTime + 0.1;
  ref.measures.forEach((m, mi) => {
    const start = t;
    tracksToPlay.forEach(tr => scheduleMeasure(tr, mi, start, spb));
    t = start + barBeats(ref, mi) * spb;
    timers.push(setTimeout(() => {
      document.querySelectorAll(".playing").forEach(e => e.classList.remove("playing"));
      const el = document.getElementById("bar-" + mi);
      if(el){ el.classList.add("playing"); el.scrollIntoView({block: "nearest"}); }
    }, Math.max(0, (start - actx.currentTime) * 1000)));
  });
}
document.getElementById("stop").onclick = stopAll;
document.getElementById("playTrack").onclick = () => play([currentTrack()]);
document.getElementById("playAll").onclick = () => play(SPEC.tracks);
const sel = document.getElementById("track");
SPEC.tracks.forEach((t, i) => { const o = document.createElement("option"); o.value = i; o.textContent = t.name; sel.appendChild(o); });
sel.onchange = render;
document.getElementById("lowonly").onchange = render;
document.getElementById("voteonly").onchange = render;
document.getElementById("lowth").oninput = e => {
  document.getElementById("lowthV").textContent = (+e.target.value / 100).toFixed(2);
  if(document.getElementById("lowonly").checked) render();
};
document.getElementById("tempo").oninput = e => document.getElementById("tempoV").textContent = e.target.value + "%";
render();
</script></body></html>
"""


def build_preview_html(spec: dict[str, Any]) -> str:
    """Render the single-file HTML preview for a tab.json/.gp5 spec."""
    import html as _html

    tracks = normalized_tracks(spec)
    data_tracks = []
    for tr in tracks:
        labels = [_midi_pitch_name(p)[:-1] for p in tr["tuning"]]
        measures = []
        for meas in tr["measures"]:
            beats = []
            chords = []
            pos = 0.0
            for beat in meas.get("beats", []):
                dur = beat_duration_beats(beat.get("d", "4"))
                if beat.get("chord"):
                    chords.append([round(pos, 3), str(beat["chord"])])
                notes = []
                for entry in beat.get("n", []) or []:
                    bend = 1 if bend_semitones(note_flag_list(entry)) else 0
                    notes.append([int(entry[0]), entry[1], bend])
                beats.append({"d": round(dur, 6), "n": notes})
                pos += dur
            measures.append({
                "section": meas.get("section") or meas.get("marker"),
                "confidence": meas.get("confidence"),
                "vote": meas.get("vote"),
                "chords": chords,
                "beats": beats,
            })
        data_tracks.append({
            "name": tr["name"], "tuning": tr["tuning"], "capo": tr["capo"],
            "labels": labels, "measures": measures,
        })
    data = {
        "title": spec.get("title", "Untitled"),
        "artist": spec.get("artist", ""),
        "tempo": float(spec.get("tempo", 120) or 120),
        "key": spec.get("key", ""),
        "tracks": data_tracks,
    }
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/") \
        .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return (_PREVIEW_TEMPLATE
            .replace("__TITLE__", _html.escape(str(data["title"])))
            .replace("__ARTIST__", _html.escape(str(data["artist"])))
            .replace("__TEMPO__", f"{data['tempo']:g}")
            .replace("__KEY__", _html.escape(str(data["key"])))
            .replace("__DATA__", payload))



# ============================================================================
# Practice renders: re-render a bar range from the score at slow tempos
# (pitch is exact by construction) with metronome click + count-in, as a
# single speed-ramp loop file or one file per tempo.
# ============================================================================

def parse_tempo_list(spec_str: str, base_bpm: float) -> list[float]:
    """'0.5,0.7,1.0' / '50%,70%' / '69,97,138' (BPM) -> tempo factors."""
    factors: list[float] = []
    for tok in str(spec_str).split(","):
        tok = tok.strip().lower().removeprefix("x")
        if not tok:
            continue
        if tok.endswith("%"):
            factors.append(float(tok[:-1]) / 100.0)
        else:
            val = float(tok)
            factors.append(val if val <= 3.0 else val / float(base_bpm))
    if not factors or any(f <= 0 for f in factors):
        raise ValueError(f"Invalid --tempo list '{spec_str}' (use factors, percents or BPM)")
    return factors


def _click_burst(sr: int, freq: float, amp: float, dur: float = 0.045):
    t = np.arange(int(dur * sr), dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq * t) * np.exp(-t * 90.0)).astype(np.float32)


def render_practice(
    song: gp.Song,
    bar_start: int,
    bar_end: int,
    factors: list[float],
    repeat: int = 1,
    click: bool = True,
    count_in_bars: int = 1,
    track_indices: list[int] | None = None,
    sr: int = 44100,
    soundfont: str | None = None,
    gap_sec: float = 0.4,
    click_gain: float = 1.0,
):
    """Render passes = factors x repeat back-to-back. Returns (audio, info).

    Count-in (click only, accented) precedes the first pass; later passes
    start after gap_sec so a ramp loop can be played along continuously.
    Click positions derive from the same bar windows as the notes, so the
    metronome cannot drift from the score.
    """
    _require_dsp()
    passes: list[dict[str, Any]] = []
    segments: list[tuple[float, Any]] = []  # (start_sec, audio)
    click_positions: list[tuple[float, bool, float]] = []  # (t, accent, gain)
    cursor = 0.0
    base_bpm = float(song.tempo or 120.0)
    for pi, factor in enumerate([f for f in factors for _ in range(max(1, repeat))]):
        events, total_sec, windows = song_to_events(
            song, track_indices=track_indices, bar_start=bar_start,
            bar_end=bar_end, tempo_scale=factor)
        audio = synthesize_events_fluidsynth(events, total_sec, sr=sr,
                                             soundfont_override=soundfont)
        bar_span = windows[-1][2] if windows else total_sec
        if pi == 0 and count_in_bars > 0 and windows:
            first_bar_dur = windows[0][2] - windows[0][1]
            beats = song.measureHeaders[bar_start - 1].timeSignature.numerator
            count_dur = first_bar_dur * count_in_bars
            if click:
                for b in range(beats * count_in_bars):
                    click_positions.append(
                        (cursor + b * first_bar_dur / beats, b % beats == 0, 0.42))
            cursor += count_dur
        start = cursor
        segments.append((start, audio))
        if click:
            for bar_num, w_start, w_end in windows:
                beats = song.measureHeaders[bar_num - 1].timeSignature.numerator
                for b in range(beats):
                    click_positions.append(
                        (start + w_start + b * (w_end - w_start) / beats, b == 0, 0.20))
        passes.append({
            "factor": factor, "bpm": round(base_bpm * factor, 2),
            "start_sec": round(start, 3), "bar_span_sec": round(bar_span, 3),
        })
        cursor = start + bar_span + gap_sec
    total_dur = cursor - gap_sec + 0.5
    out = np.zeros(max(1, int(math.ceil(total_dur * sr))), dtype=np.float32)
    for start, audio in segments:
        i0 = int(round(start * sr))
        i1 = min(len(out), i0 + len(audio))
        if i1 > i0:
            out[i0:i1] += audio[:i1 - i0] * 0.9
    for t, accent, gain in click_positions:
        burst = _click_burst(sr, 1568.0 if accent else 1046.0, gain * click_gain)
        i0 = int(round(t * sr))
        i1 = min(len(out), i0 + len(burst))
        if i1 > i0:
            out[i0:i1] += burst[:i1 - i0]
    peak = float(np.max(np.abs(out)) + 1e-9)
    if peak > 0.92:
        out = out * (0.92 / peak)
    info = {"passes": passes, "duration_sec": round(len(out) / sr, 2),
            "clicks": len(click_positions), "count_in_bars": count_in_bars}
    return out.astype(np.float32), info


# ============================================================================
# CLI Subcommands
# ============================================================================

def cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.file)
    song = gp.parse(str(path))
    ts0 = song.measureHeaders[0].timeSignature if song.measureHeaders else gp.TimeSignature()
    print(f"=== GP File Inspect: {path.name} ===")
    print(f"Title  : {song.title} | Artist: {song.artist} | Album: {song.album}")
    print(f"Tempo  : {song.tempo} BPM | TimeSig: {ts0.numerator}/{ts0.denominator.value} | Measures: {len(song.measureHeaders)}")
    markers = [(h.number, h.marker.title) for h in song.measureHeaders if h.marker and h.marker.title]
    if markers:
        print(f"Markers: {', '.join(f'M{m}:{t}' for m, t in markers)}")
    print("\nTracks:")
    for i, tr in enumerate(song.tracks):
        tun = [s.value for s in tr.strings]
        non_empty_bars = sum(
            1 for m in tr.measures if m.voices and any(b.notes for b in m.voices[0].beats)
        )
        print(
            f"  [{i}] {tr.name:<24} | GM={tr.channel.instrument:<3} | Capo={tr.offset} | "
            f"Tuning={tun} | ActiveBars={non_empty_bars}/{len(tr.measures)}"
        )

    if args.export_json:
        tab_json = gp_song_to_tab_json(song)
        out_p = Path(args.export_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(tab_json, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nExported tab.json -> {out_p}")
    return 0


def cmd_ascii(args: argparse.Namespace) -> int:
    path = Path(args.file)
    song = load_song_any(path)
    b_start, b_end = parse_bar_range(args.bars, len(song.measureHeaders))
    uncertain: set[int] = set()
    bar_badges: dict[int, str] = {}
    vote_details: list[str] = []
    if path.suffix.lower() == ".json":
        # tab.json measures may carry per-bar confidence (0..1), uncertain flags,
        # or --vote disagreement radar metadata (CONFLICT -> [!], CHECK -> [?]).
        try:
            spec = json.loads(path.read_text(encoding="utf-8"))
            track_spec = spec["tracks"][args.track]
            for i, bar in enumerate(expand_track_measures(track_spec), start=1):
                conf = bar.get("confidence")
                if bar.get("uncertain") or (isinstance(conf, (int, float)) and conf < 0.55):
                    uncertain.add(i)
                v = bar.get("vote")
                if isinstance(v, dict):
                    tier = v.get("tier")
                    if tier == "CONFLICT":
                        bar_badges[i] = "[!]"
                    elif tier == "CHECK":
                        bar_badges[i] = "[?]"
                    if b_start <= i <= b_end and tier in ("CONFLICT", "CHECK"):
                        tv = int(v.get("total_voters", 3))
                        mv = int(v.get("min_votes", 2))
                        agree_pct = int(round(float(v.get("agreement_ratio", 0.0)) * 100))
                        tag = "[!]" if tier == "CONFLICT" else "[?]"
                        dis_list = v.get("disputed_notes") or []
                        dis_str = ""
                        if dis_list:
                            parts = [
                                f"b{d.get('beat')} {d.get('note')}({','.join(d.get('sources') or [])})"
                                for d in dis_list[:6]
                            ]
                            if len(dis_list) > 6:
                                parts.append(f"+{len(dis_list) - 6} more")
                            dis_str = " | disputed: " + ", ".join(parts)
                        vote_details.append(
                            f"  M{i:<3d} {tag} {tier:<8s} "
                            f"({tv}/{tv}:{v.get('unanimous', 0)} {mv}/{tv}:{v.get('majority', 0)} "
                            f"1/{tv}:{v.get('disputed', 0)}, agree={agree_pct}%){dis_str}"
                        )
        except Exception:
            uncertain = set()
            bar_badges = {}
            vote_details = []
    print(render_ascii_tab(
        song, track_idx=args.track, bar_start=b_start, bar_end=b_end,
        bars_per_line=args.bars_per_line, uncertain_bars=uncertain,
        bar_badges=bar_badges or None, vote_details=vote_details or None,
    ))
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    in_path = Path(args.input_json)
    out_path = Path(args.out)
    spec = json.loads(in_path.read_text(encoding="utf-8"))
    song, warnings = compile_tab_json_to_gp5(spec, out_path)

    # Round-trip validation
    reloaded = gp.parse(str(out_path))
    print(f"Built & verified GP5: {out_path} ({out_path.stat().st_size} bytes)")
    print(f"  Title: {reloaded.title} | Tempo: {reloaded.tempo} BPM | Tracks: {len(reloaded.tracks)} | Bars: {len(reloaded.measureHeaders)}")
    if warnings:
        print(f"  Warnings ({len(warnings)}):")
        for w in warnings[:15]:
            print(f"    - {w}")
        if len(warnings) > 15:
            print(f"    ... and {len(warnings) - 15} more")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    path = Path(args.file)
    issues: list[str] = []
    try:
        song = gp.parse(str(path))
    except Exception as e:
        print(f"FAIL: Could not parse {path}: {e}", file=sys.stderr)
        return 1

    for ti, tr in enumerate(song.tracks):
        n_str = len(tr.strings)
        for m in tr.measures:
            hdr = m.header
            expected = (QUARTER_TICKS * 4 * hdr.timeSignature.numerator) // hdr.timeSignature.denominator.value
            v0 = m.voices[0] if m.voices else None
            if not v0:
                issues.append(f"Track {ti} Bar {m.number}: missing voice 0")
                continue
            tot = 0
            for b in v0.beats:
                if b.status == gp.BeatStatus.empty:
                    continue
                tot += duration_ticks(
                    b.duration.value,
                    b.duration.isDotted,
                    b.duration.tuplet.enters if b.duration.tuplet else 1,
                    b.duration.tuplet.times if b.duration.tuplet else 1,
                )
                for n in b.notes:
                    if not tr.isPercussionTrack:
                        if n.string < 1 or n.string > n_str:
                            issues.append(f"Track {ti} Bar {m.number}: invalid string {n.string}")
                        if n.value < 0 or n.value > tr.fretCount:
                            issues.append(f"Track {ti} Bar {m.number}: fret {n.value} out of 0..{tr.fretCount}")
            if abs(tot - expected) > 30:
                issues.append(f"Track {ti} ({tr.name}) Bar {m.number}: duration mismatch ({tot} vs {expected} ticks)")

    if issues:
        print(f"VALIDATION WARNINGS ({len(issues)}) for {path.name}:")
        for it in issues[:25]:
            print(f"  - {it}")
        return 1
    print(f"PASS: {path.name} ({len(song.tracks)} tracks, {len(song.measureHeaders)} bars, Tempo {song.tempo} BPM)")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    _require_dsp()
    song = load_song_any(Path(args.file))
    b_start, b_end = parse_bar_range(args.bars, len(song.measureHeaders))
    if args.track == "all":
        t_idxs = list(range(len(song.tracks)))
    else:
        t_idxs = [int(x.strip()) for x in args.track.split(",")]
    events, total_sec, _ = song_to_events(
        song,
        track_indices=t_idxs,
        bar_start=b_start,
        bar_end=b_end,
        tempo_override=args.bpm,
        expand_repeats=args.expand_repeats,
    )
    sr = args.sr
    audio = synthesize_events_fluidsynth(events, total_sec, sr=sr, soundfont_override=args.soundfont)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_p), audio, sr, subtype="PCM_16")
    print(json.dumps({
        "rendered_wav": str(out_p),
        "bars": f"{b_start}-{b_end}",
        "tracks": t_idxs,
        "duration_sec": round(len(audio) / sr, 2),
        "size_mb": round(out_p.stat().st_size / (1024 * 1024), 2),
    }, ensure_ascii=False))
    return 0



def _load_beat_times(spec: str | None) -> list[float] | None:
    """Load per-beat timestamps (seconds) from a JSON list file or a prep.json
    (beat_grid.beat_times). Beat 0 is Bar 1 beat 1 in the reference audio."""
    if not spec:
        return None
    data = json.loads(Path(spec).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("beat_grid", {}).get("beat_times") or data.get("beat_times")
    if not data or len(data) < 4:
        raise ValueError("--beat-times file must contain >=4 beat timestamps (JSON list or prep.json)")
    return [float(x) for x in data]


def _warp_ref_to_score(ref_full, sr: int, beat_times: list[float], elapsed_before_sec: float,
                       beat_dur_sec: float, out_len: int):
    """Piecewise-linear time warp: score time -> reference time via tracked beats.
    Removes cumulative drift from human tempo variation before scoring."""
    bt = np.asarray(beat_times, dtype=np.float64)
    beat_idx = np.arange(len(bt), dtype=np.float64)
    t_score = elapsed_before_sec + np.arange(out_len, dtype=np.float64) / sr
    beat_float = t_score / beat_dur_sec
    ref_t = np.interp(beat_float, beat_idx, bt)
    # extrapolate beyond last tracked beat at local tempo
    beyond = beat_float > beat_idx[-1]
    if np.any(beyond):
        local_dur = float(np.median(np.diff(bt[-8:]))) if len(bt) > 8 else beat_dur_sec
        ref_t[beyond] = bt[-1] + (beat_float[beyond] - beat_idx[-1]) * local_dur
    pos = ref_t * sr
    return np.interp(pos, np.arange(len(ref_full), dtype=np.float64), ref_full).astype(np.float32)


def _add_simple_reverb(y, sr: int, mix: float = 0.18, decay_sec: float = 0.28):
    """Cheap exponential-noise reverb so dry synth vs reverberant reference
    chroma comparison is less biased (verify false-positive mitigation)."""
    if mix <= 0:
        return y
    rng = np.random.default_rng(1234)
    ir_len = int(decay_sec * sr)
    ir = rng.standard_normal(ir_len).astype(np.float32) * np.exp(-np.arange(ir_len) / (0.09 * sr)).astype(np.float32)
    ir /= (np.sqrt(np.sum(ir ** 2)) + 1e-9)
    wet = np.convolve(y, ir)[: len(y)].astype(np.float32)
    return ((1.0 - mix) * y + mix * wet).astype(np.float32)



def onset_peak_f1(env_ref, env_syn, tol_frames: int = 3) -> dict[str, Any]:
    """Onset-envelope peak F1 (precision/recall) between ref and synth.

    Complements onset correlation: dropping 30% of strums barely moves
    chroma (-1.2) but onset recall collapses; extra fake strums show up
    in precision. Tolerance +-3 frames (~70ms at hop 512/22050).
    """
    from scipy.signal import find_peaks

    def peaks(env):
        env = np.asarray(env, dtype=np.float64)
        if len(env) < 5 or np.std(env) < 1e-9:
            return np.array([], dtype=int)
        pk, _ = find_peaks(env, distance=4,
                           prominence=max(0.15 * float(np.std(env)), 1e-6))
        return pk[env[pk] > np.mean(env) + 0.3 * np.std(env)]

    pr, ps = peaks(env_ref), peaks(env_syn)
    used: set[int] = set()
    tp = 0
    for q in ps:
        cand = [int(r) for r in pr
                if abs(int(r) - int(q)) <= tol_frames and int(r) not in used]
        if cand:
            used.add(min(cand, key=lambda r: abs(r - int(q))))
            tp += 1
    prec = tp / max(1, len(ps))
    rec = tp / max(1, len(pr))
    return {"f1": round(2 * prec * rec / max(1e-9, prec + rec), 3),
            "precision": round(prec, 3), "recall": round(rec, 3),
            "ref_peaks": int(len(pr)), "syn_peaks": int(len(ps))}


def roll_f1(cqt_ref, cqt_syn, loud_mask=None) -> dict[str, Any]:
    """CQT piano-roll frame F1: bins above 0.30x frame max count active.

    More pitch-sensitive than chroma (20% wrong pitches: rollF1 -11%
    relative vs chroma -6.5%); use as a relative/auxiliary metric, its
    absolute value is timbre-dependent (~0.61 on a good tab).
    """
    qr = np.asarray(cqt_ref, dtype=np.float64)
    qs = np.asarray(cqt_syn, dtype=np.float64)
    nf = min(qr.shape[1], qs.shape[1])
    qr, qs = qr[:, :nf], qs[:, :nf]
    if loud_mask is None:
        loud = np.ones(nf, dtype=bool)
    else:
        loud = np.asarray(loud_mask, dtype=bool)[:nf]
    if not loud.any():
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0}
    ar = (qr > 0.30 * (np.max(qr, axis=0, keepdims=True) + 1e-9)) & loud[None, :]
    as_ = (qs > 0.30 * (np.max(qs, axis=0, keepdims=True) + 1e-9)) & loud[None, :]
    tp = int(np.sum(ar & as_)); fp = int(np.sum(as_ & ~ar)); fn = int(np.sum(ar & ~as_))
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    return {"f1": round(2 * prec * rec / max(1e-9, prec + rec), 3),
            "precision": round(prec, 3), "recall": round(rec, 3)}


def lag_warning(lag_ms: float, warped: bool = False) -> str | None:
    """Auto-align absorbs a global rhythm shift (a half-beat error scored
    *higher*); the fitted lag is the only tell. Normal tabs fit within
    ~50ms; |lag|>100ms suggests a global offset / pickup-anchor error.
    Beat-times warp mode has different lag semantics: no warning there."""
    if warped or abs(lag_ms) <= 100.0:
        return None
    return (f"Auto-align lag {lag_ms:+.0f}ms exceeds 100ms: possible global "
            "rhythm shift or wrong downbeat/pickup anchor (scores above "
            "are lag-compensated; check onset_corr_zerolag).")


def shift_assessment(avg_chroma: float, avg_oct_cqt: float,
                     bar_shifts) -> dict[str, Any]:
    """Octave/tuning warnings from the per-bar best-lag pitch shifts.

    Per-bar shifts are integers and typically BIMODAL (corn wave, 101
    bars: 62x 0, 25x -12, rest scattered): bars whose mean CQT profile
    matches at the written register alternate with bars matching one
    octave down on harmonics. Any mean of that distribution (-1..-6 st)
    is an arithmetic artefact -- the old mean-based gates fired TUNING
    on 5 of 7 segments (a -5 st "tuning" error is not a tuning error)
    and OCTAVE on the 7x0 + 7x-12 segment (mean -6.1). A real tuning
    or octave error is CONSISTENT, so gate on the mode instead:

    - TUNING: mode is exactly +-1 st in >= 60% of scored bars.
    - OCTAVE: mode is exactly +-12 st in >= 60% of scored bars (plus
      the historical evidence gate: chroma/OctCQT gap >= 14pt or
      chroma >= 80, so a tab that is simply wrong everywhere does not
      get an octave diagnosis).
    - A chroma/OctCQT gap without a gated mode is a timbre note.

    Returns mode/median/share/distribution alongside the warnings so
    the report shows the distribution, not just a mean."""
    shifts = [int(round(float(s))) for s in bar_shifts]
    gap = avg_chroma - avg_oct_cqt
    if not shifts:
        return {"mode_st": None, "median_st": None, "mode_share": 0.0,
                "distribution": {}, "distribution_str": "",
                "octave_warning": None, "octave_timbre_note": None,
                "tuning_shift_warning": None}
    counts: dict[int, int] = {}
    for s in shifts:
        counts[s] = counts.get(s, 0) + 1
    # Mode; ties break toward 0 (the no-error reading) so a 50/50
    # 0/-12 split reports mode 0 -- the >=60% gate blocks warnings
    # either way, this only keeps the reported mode honest.
    mode_st, mode_count = max(counts.items(),
                              key=lambda kv: (kv[1], -abs(kv[0]), kv[0]))
    mode_share = mode_count / len(shifts)
    ordered = sorted(shifts)
    mid = len(ordered) // 2
    median_st = (float(ordered[mid]) if len(ordered) % 2
                 else (ordered[mid - 1] + ordered[mid]) / 2.0)
    distribution = {str(s): counts[s] for s in sorted(counts)}
    distribution_str = ", ".join(
        f"{s:+d}x{c}" if s else f"0x{c}"
        for s, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    consistent = mode_share >= 0.60

    octave_warning = None
    if consistent and abs(mode_st) == 12 and (gap >= 14.0 or avg_chroma >= 80.0):
        direction = ("TOO HIGH (likely +1 octave)" if mode_st > 0
                     else "TOO LOW (likely -1 octave)")
        octave_warning = (
            f"Pitch classes match ({avg_chroma}% Chroma) but 48-bin "
            f"Octave-CQT is only {avg_oct_cqt}% and the per-bar pitch "
            f"shift mode is {mode_st:+d} st in {mode_count}/{len(shifts)} "
            f"bars ({distribution_str}) -> tab sounds {direction}!")
    tuning_warning = None
    if consistent and abs(mode_st) == 1 and not octave_warning:
        tuning_warning = (
            f"Per-bar pitch shift mode {mode_st:+d} st in "
            f"{mode_count}/{len(shifts)} bars ({distribution_str}; "
            "reported, NOT compensated): check tab tuning / capo / "
            "reference tuning.")
    timbre_note = None
    if not octave_warning and avg_chroma >= 80.0 and gap >= 14.0:
        timbre_note = (
            f"Chroma/OctCQT gap {gap:.1f}pt but per-bar pitch shift mode "
            f"is {mode_st:+d} st ({mode_count}/{len(shifts)} bars; "
            f"distribution {distribution_str}), not a consistent +-12: "
            "likely bright-timbre / harmonic-content difference vs "
            "synth, NOT an octave error. Confirm with a +12/-12 variant "
            "verify before shifting register.")
    return {"mode_st": mode_st, "median_st": median_st,
            "mode_share": round(mode_share, 3),
            "distribution": distribution,
            "distribution_str": distribution_str,
            "octave_warning": octave_warning,
            "octave_timbre_note": timbre_note,
            "tuning_shift_warning": tuning_warning}


def octave_assessment(avg_chroma: float, avg_oct_cqt: float,
                      bar_shifts) -> tuple[str | None, str | None]:
    """(octave_warning, timbre_note); see shift_assessment for the
    mode/consistency gating (bar_shifts is the per-bar shift list)."""
    result = shift_assessment(avg_chroma, avg_oct_cqt, bar_shifts)
    return result["octave_warning"], result["octave_timbre_note"]


def cmd_verify(args: argparse.Namespace) -> int:
    """Compare synthesized GP5 track against reference guitar.wav (Chroma + 48-bin Octave-CQT + Onset + Stereo A/B WAV)."""
    _require_dsp()
    song = load_song_any(Path(args.file))
    b_start, b_end = parse_bar_range(args.bars, len(song.measureHeaders))
    t_idxs = [int(x.strip()) for x in args.track.split(",")] if args.track != "all" else [0]
    sr = 22050

    events, total_sec, bar_windows = song_to_events(
        song,
        track_indices=t_idxs,
        bar_start=b_start,
        bar_end=b_end,
        tempo_override=args.bpm,
        expand_repeats=args.expand_repeats,
    )
    syn = synthesize_events_fluidsynth(events, total_sec, sr=sr, soundfont_override=args.soundfont)

    # Compute exact reference offset (supports --bar1-offset auto-calculation for any mid-song bar range)
    ref_path = Path(args.ref)
    if args.bar1_offset is not None:
        elapsed_before = 0.0
        if b_start > 1:
            _, _, pre_windows = song_to_events(
                song,
                track_indices=[],
                bar_start=1,
                bar_end=b_start - 1,
                tempo_override=args.bpm,
                expand_repeats=args.expand_repeats,
            )
            if pre_windows:
                elapsed_before = float(pre_windows[-1][2])
        offset_sec = float(args.bar1_offset) + elapsed_before
    else:
        offset_sec = float(args.offset)
    # Load reference audio using audio_prep's robust loader
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from audio_prep import estimate_detune, load_mono

    ref_full, _ = load_mono(ref_path, sr=sr)
    beat_times = _load_beat_times(getattr(args, "beat_times", None))
    if beat_times:
        # Dynamic beat map: warp reference onto the score grid (piecewise linear),
        # so human tempo drift does not accumulate into bar misalignment.
        elapsed_before = 0.0
        if b_start > 1:
            _, _, pre_w = song_to_events(song, track_indices=[], bar_start=1, bar_end=b_start - 1,
                                         tempo_override=args.bpm, expand_repeats=args.expand_repeats)
            elapsed_before = float(pre_w[-1][2]) if pre_w else 0.0
        bpm_eff = float(args.bpm or song.tempo or 120.0)
        ref = _warp_ref_to_score(ref_full, sr, beat_times, elapsed_before, 60.0 / bpm_eff, len(syn))
        offset_sec = float(np.interp(elapsed_before / (60.0 / bpm_eff),
                                     np.arange(len(beat_times), dtype=float), np.asarray(beat_times)))
    else:
        start_samp = max(0, int(round(offset_sec * sr)))
        end_samp = min(len(ref_full), start_samp + len(syn))
        ref = ref_full[start_samp:end_samp]
    syn_score = _add_simple_reverb(syn, sr, mix=float(getattr(args, "reverb_mix", 0.18)))
    m_len = min(len(ref), len(syn))
    if m_len < sr:
        raise ValueError("Overlap between synthesized GP5 and reference audio is < 1 second; check --offset / --bar1-offset!")
    ref = ref[:m_len]
    syn = syn[:m_len]
    syn_score = syn_score[:m_len]

    # Auto fine-lag alignment within +-0.35s using mildly smoothed onset envelope cross-correlation
    from scipy.ndimage import gaussian_filter1d

    hop = 512
    fps = sr / hop
    env_ref = gaussian_filter1d(librosa.onset.onset_strength(y=ref, sr=sr, hop_length=hop), sigma=1.6)
    env_syn = gaussian_filter1d(librosa.onset.onset_strength(y=syn_score, sr=sr, hop_length=hop), sigma=1.6)
    min_f = min(len(env_ref), len(env_syn))
    env_ref = env_ref[:min_f]
    env_syn = env_syn[:min_f]

    env_ref0, env_syn0 = env_ref.copy(), env_syn.copy()
    best_lag_frames = 0
    if args.auto_align:
        max_lag = int(0.35 * fps)
        best_corr = -1.0
        for lag in range(-max_lag, max_lag + 1):
            if lag >= 0:
                a, b = env_ref[lag:], env_syn[: min_f - lag]
            else:
                a, b = env_ref[: min_f + lag], env_syn[-lag:]
            if len(a) > 10 and np.std(a) > 1e-6 and np.std(b) > 1e-6:
                c = float(np.corrcoef(a, b)[0, 1])
                if c > best_corr:
                    best_corr = c
                    best_lag_frames = lag
        if best_lag_frames != 0:
            lag_samp = best_lag_frames * hop
            if lag_samp > 0:
                ref = ref[lag_samp:]
                syn = syn[: len(ref)]
                syn_score = syn_score[: len(ref)]
            else:
                syn = syn[-lag_samp:]
                syn_score = syn_score[-lag_samp:]
                ref = ref[: len(syn)]
            env_ref = gaussian_filter1d(librosa.onset.onset_strength(y=ref, sr=sr, hop_length=hop), sigma=1.6)
            env_syn = gaussian_filter1d(librosa.onset.onset_strength(y=syn_score, sr=sr, hop_length=hop), sigma=1.6)

    # Dual pitch representation:
    # 1) 12-bin Pitch-Class Chroma (octave-invariant harmony check)
    # 2) 48-bin Octave-Aware CQT from E2..D#6 (catches octave-too-high / octave-too-low errors!)
    chroma_ref = librosa.feature.chroma_cqt(y=ref, sr=sr, hop_length=hop)
    chroma_syn = librosa.feature.chroma_cqt(y=syn_score, sr=sr, hop_length=hop)
    cqt_ref = np.abs(librosa.cqt(y=ref, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("E2"), n_bins=48, bins_per_octave=12))
    cqt_syn = np.abs(librosa.cqt(y=syn_score, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("E2"), n_bins=48, bins_per_octave=12))
    nf = min(chroma_ref.shape[1], chroma_syn.shape[1], cqt_ref.shape[1], cqt_syn.shape[1], len(env_ref), len(env_syn))
    chroma_ref = chroma_ref[:, :nf]
    chroma_syn = chroma_syn[:, :nf]
    cqt_ref = cqt_ref[:, :nf]
    cqt_syn = cqt_syn[:, :nf]
    env_ref = env_ref[:nf]
    env_syn = env_syn[:nf]
    bin_idx_48 = np.arange(48, dtype=np.float64)[:, None]

    # Per-bar metrics with RMS activity classification (Issue #1):
    # silent bars (both sides quiet) are EXCLUDED from scoring instead of
    # being counted as 0%; missing/extra-note bars score 0 and are labelled.
    # Thresholds are relative to each side's loud bars, not absolute.
    def _bar_rms(arr, t0, t1):
        seg = arr[int(t0 * sr): min(len(arr), int(t1 * sr))]
        return float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0

    ref_rms_all = [_bar_rms(ref, t0, t1) for _, t0, t1 in bar_windows]
    syn_rms_all = [_bar_rms(syn, t0, t1) for _, t0, t1 in bar_windows]
    def _rel_thresh(vals):
        loud = float(np.percentile(vals, 90)) if vals else 0.0
        return max(1e-4, loud * 10 ** (-35.0 / 20.0))  # -35 dB below loud bars
    ref_thresh, syn_thresh = _rel_thresh(ref_rms_all), _rel_thresh(syn_rms_all)

    bar_scores: list[dict[str, Any]] = []
    for (bar_num, t0, t1), bar_ref_energy, bar_syn_energy in zip(bar_windows, ref_rms_all, syn_rms_all):
        f0 = int(t0 * fps)
        f1 = min(nf, int(t1 * fps))
        if f1 - f0 < 4:
            continue
        ref_active = bar_ref_energy >= ref_thresh
        syn_active = bar_syn_energy >= syn_thresh
        if not ref_active and not syn_active:
            category = "silent_excluded"
        elif ref_active and not syn_active:
            category = "missing_notes"
        elif syn_active and not ref_active:
            category = "extra_notes"
        else:
            category = "active"

        if category == "silent_excluded":
            chroma_sim = oct_sim = onset_corr = None
            shift_st = 0.0
        elif category in ("missing_notes", "extra_notes"):
            chroma_sim = oct_sim = onset_corr = 0.0
            shift_st = 0.0
        else:
            cr, cs = chroma_ref[:, f0:f1], chroma_syn[:, f0:f1]
            qr, qs = cqt_ref[:, f0:f1], cqt_syn[:, f0:f1]
            # Frame weighting by min-side activity: reverb tails / bleed frames
            # where one side is quiet contribute less (false-positive mitigation).
            hop_samp = hop
            fr_rms_r = np.array([_bar_rms(ref, (f0 + i) * hop_samp / sr, (f0 + i + 1) * hop_samp / sr) for i in range(f1 - f0)])
            fr_rms_s = np.array([_bar_rms(syn, (f0 + i) * hop_samp / sr, (f0 + i + 1) * hop_samp / sr) for i in range(f1 - f0)])
            w = np.minimum(fr_rms_r / (ref_thresh + 1e-9), fr_rms_s / (syn_thresh + 1e-9))
            w = np.clip(w, 0.05, 1.0)
            dots = np.sum(cr * cs, axis=0) / (np.linalg.norm(cr, axis=0) * np.linalg.norm(cs, axis=0) + 1e-9)
            chroma_sim = float(np.average(dots, weights=w))
            q_dots = np.sum(qr * qs, axis=0) / (np.linalg.norm(qr, axis=0) * np.linalg.norm(qs, axis=0) + 1e-9)
            oct_sim = float(np.average(q_dots, weights=w))
            # Pitch shift via best-lag cross-correlation of mean CQT profiles
            # (centroid difference is biased by harmonic content). REPORTED
            # only, never compensated: compensating would mask wrong tuning.
            prof_r = np.average(qr, axis=1, weights=w); prof_r = prof_r / (np.linalg.norm(prof_r) + 1e-9)
            prof_s = np.average(qs, axis=1, weights=w); prof_s = prof_s / (np.linalg.norm(prof_s) + 1e-9)
            best_lag, best_sim = 0, -1.0
            for lag in range(-12, 13):
                if lag >= 0:
                    sim = float(np.dot(prof_r[:48 - lag], prof_s[lag:])) if lag else float(np.dot(prof_r, prof_s))
                else:
                    sim = float(np.dot(prof_r[-lag:], prof_s[:48 + lag]))
                if sim > best_sim:
                    best_sim, best_lag = sim, lag
            shift_st = float(best_lag)
            er, es = env_ref[f0:f1], env_syn[f0:f1]
            onset_corr = float(np.corrcoef(er, es)[0, 1]) if (np.std(er) > 1e-6 and np.std(es) > 1e-6) else 0.0

        bar_scores.append({
            "bar": bar_num,
            "time_in_clip": f"{t0:.1f}-{t1:.1f}s",
            "category": category,
            "chroma_pct": None if chroma_sim is None else round(max(0.0, chroma_sim) * 100.0, 1),
            "octave_cqt_pct": None if oct_sim is None else round(max(0.0, oct_sim) * 100.0, 1),
            "pitch_shift_st": round(shift_st, 1),
            "onset_corr": None if onset_corr is None else round(onset_corr, 3),
            "ref_rms": round(bar_ref_energy, 5),
            "syn_rms": round(bar_syn_energy, 5),
            "active": category != "silent_excluded",
        })

    scored_bars = [b for b in bar_scores if b["category"] != "silent_excluded"]
    silent_bars = [b["bar"] for b in bar_scores if b["category"] == "silent_excluded"]
    # Energy-weighted totals: loud chorus bars count more than fade-out bars.
    weights = np.array([max(b["ref_rms"], b["syn_rms"]) for b in scored_bars], dtype=float) if scored_bars else np.array([])
    def _wavg(key):
        if not scored_bars:
            return 0.0
        vals = np.array([b[key] for b in scored_bars], dtype=float)
        return round(float(np.average(vals, weights=weights)), 1)
    avg_chroma = _wavg("chroma_pct")
    avg_oct_cqt = _wavg("octave_cqt_pct")
    avg_shift_st = _wavg("pitch_shift_st")
    avg_onset = round(float(np.average([b["onset_corr"] for b in scored_bars], weights=weights)), 3) if scored_bars else 0.0
    # Active-only scores reported alongside the all-scored mean: missing/
    # extra bars score 0 and otherwise hide inside the energy-weighted
    # average, mixing "how much is missing" with "how good is the rest".
    active_bars = [b for b in bar_scores if b["category"] == "active"]
    missing_bars = [b["bar"] for b in bar_scores if b["category"] == "missing_notes"]
    extra_bars = [b["bar"] for b in bar_scores if b["category"] == "extra_notes"]

    def _wavg_active(key):
        if not active_bars:
            return None
        w = np.array([max(b["ref_rms"], b["syn_rms"]) for b in active_bars], dtype=float)
        return round(float(np.average([b[key] for b in active_bars], weights=w)), 1)

    # Auxiliary metrics over the whole clip (post-alignment envs/CQT).
    frame_rms_ref = np.array([_bar_rms(ref, i * hop / sr, (i + 1) * hop / sr)
                              for i in range(nf)])
    onset_f1 = onset_peak_f1(env_ref, env_syn)
    roll = roll_f1(cqt_ref, cqt_syn, loud_mask=frame_rms_ref > ref_thresh)
    m0 = min(len(env_ref0), len(env_syn0))
    onset_corr_zerolag = (round(float(np.corrcoef(env_ref0[:m0], env_syn0[:m0])[0, 1]), 3)
                          if m0 > 10 and np.std(env_ref0[:m0]) > 1e-6
                          and np.std(env_syn0[:m0]) > 1e-6 else 0.0)
    auto_lag_ms = round(best_lag_frames * hop * 1000.0 / sr, 1)
    lag_warn = lag_warning(auto_lag_ms, warped=bool(beat_times))
    worst = sorted(scored_bars, key=lambda x: (x["octave_cqt_pct"] * 0.6 + x["chroma_pct"] * 0.4))[:5]

    # Shift warnings gate on the per-bar mode + >=60% consistency, not
    # the mean (bimodal 0/-12 distributions make the mean meaningless;
    # see shift_assessment). Active bars only: missing/extra bars carry
    # a placeholder shift of 0 and would pollute the distribution.
    shift_info = shift_assessment(
        avg_chroma, avg_oct_cqt,
        [b["pitch_shift_st"] for b in active_bars])
    octave_warning = shift_info["octave_warning"]
    octave_timbre_note = shift_info["octave_timbre_note"]
    tuning_shift_warning = shift_info["tuning_shift_warning"]

    # Front-end detune of the reference itself (cents): a >=25c detuned
    # ref depresses chroma/OctCQT against the ET synth even with every
    # note right, and TUNING above only fires on a consistent +-1 st
    # mode (e.g. a midpoint detune correction that chose the wrong
    # semitone). Report both; never compensate either. Best-effort:
    # verify must not fail because the detune estimate did.
    try:
        ref_detune = estimate_detune(ref, sr=sr)
    except Exception:
        ref_detune = {"cents": None, "level": "unreliable",
                      "warning": None, "note": None}

    ab_info = None
    if args.ab_out:
        # RMS normalize both channels and pan: Left = Original Guitar, Right = Rendered GP5
        ab_len = min(len(ref), int(34.0 * sr))
        r_clip = ref[:ab_len]
        s_clip = syn[:ab_len]
        r_rms = float(np.sqrt(np.mean(r_clip**2)) + 1e-9)
        s_rms = float(np.sqrt(np.mean(s_clip**2)) + 1e-9)
        r_norm = np.clip(r_clip * (0.14 / r_rms), -0.95, 0.95)
        s_norm = np.clip(s_clip * (0.14 / s_rms), -0.95, 0.95)
        stereo = np.stack([r_norm, s_norm], axis=1).astype(np.float32)
        ab_p = Path(args.ab_out)
        ab_p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(ab_p), stereo, sr, subtype="PCM_16")
        ab_info = {
            "ab_wav": str(ab_p),
            "channels": "Left=Original Reference, Right=Rendered GP5 Tab",
            "duration_sec": round(ab_len / sr, 2),
            "size_mb": round(ab_p.stat().st_size / (1024 * 1024), 2),
        }

    report = {
        "tab_file": str(args.file),
        "ref_audio": str(ref_path),
        "bars": f"{b_start}-{b_end}",
        "offset_sec": round(offset_sec + (best_lag_frames * hop / sr), 3),
        "auto_lag_ms": round(best_lag_frames * hop * 1000.0 / sr, 1),
        "overall_chroma_match_pct": avg_chroma,
        "overall_octave_cqt_pct": avg_oct_cqt,
        "mean_pitch_shift_st": avg_shift_st,
        "pitch_shift_mode_st": shift_info["mode_st"],
        "pitch_shift_median_st": shift_info["median_st"],
        "pitch_shift_mode_share": shift_info["mode_share"],
        "pitch_shift_distribution": shift_info["distribution"],
        "octave_warning": octave_warning,
        "octave_timbre_note": octave_timbre_note,
        "tuning_shift_warning": tuning_shift_warning,
        "ref_detune": ref_detune,
        "silent_excluded_bars": silent_bars,
        "scored_bar_count": len(scored_bars),
        "overall_onset_corr": avg_onset,
        "onset_corr_zerolag": onset_corr_zerolag,
        "onset_f1": onset_f1,
        "roll_f1": roll,
        "lag_warning": lag_warn,
        "active_only_chroma_pct": _wavg_active("chroma_pct"),
        "active_only_octave_cqt_pct": _wavg_active("octave_cqt_pct"),
        "missing_bars": missing_bars,
        "extra_bars": extra_bars,
        "worst_bars": worst,
        "per_bar": bar_scores,
        "ab_preview": ab_info,
    }
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"=== Tab Verification Report: {Path(args.file).name} vs {ref_path.name} (Bars {b_start}-{b_end}) ===")
        print(f"  Aligned Offset : {report['offset_sec']}s (auto-lag: {report['auto_lag_ms']} ms)")
        print(
            f"  Pitch/Chroma   : {avg_chroma}%  |  Octave-CQT (48-bin): {avg_oct_cqt}% "
            f"(shift mode {shift_info['mode_st']} st, mean {avg_shift_st:+.1f} st; "
            f"per-bar {shift_info['distribution_str'] or 'n/a'})  |  Onset Corr: {avg_onset}"
        )
        print(f"  Onset F1       : {onset_f1['f1']} (P {onset_f1['precision']} / R {onset_f1['recall']}, "
              f"peaks ref {onset_f1['ref_peaks']} syn {onset_f1['syn_peaks']}) | "
              f"Roll F1: {roll['f1']} (P {roll['precision']} / R {roll['recall']}) | "
              f"OnsetCorr zero-lag: {onset_corr_zerolag}")
        print(f"  Active-only    : Chroma={report['active_only_chroma_pct']}% OctCQT={report['active_only_octave_cqt_pct']}% "
              f"({len(active_bars)} active bars; missing {missing_bars}, extra {extra_bars})")
        if lag_warn:
            print(f"  [!] LAG WARNING: {lag_warn}")
        if octave_warning:
            print(f"  [!] OCTAVE WARNING: {octave_warning}")
        if octave_timbre_note:
            print(f"  [i] Octave-CQT gap note: {octave_timbre_note}")
        if tuning_shift_warning:
            print(f"  [!] TUNING SHIFT WARNING: {tuning_shift_warning}")
        if ref_detune.get("warning"):
            print(f"  [!] DETUNE WARNING (reference audio): {ref_detune['warning']}")
        elif ref_detune.get("note"):
            print(f"  [i] Reference detune: {ref_detune['note']}")
        if silent_bars:
            print(f"  Silent bars excluded from scoring: {silent_bars}")
        print(f"  Lowest-Scoring Bars (inspect first!):")
        for w in worst:
            print(
                f"    Bar {w['bar']:<3} ({w['time_in_clip']:<11}): "
                f"Chroma={w['chroma_pct']:>5.1f}%  OctCQT={w['octave_cqt_pct']:>5.1f}%  Onset={w['onset_corr']:>6.3f}"
                + (f"  [{w['category']}]" if w["category"] != "active" else "")
            )
        if ab_info:
            print(f"  Stereo A/B WAV : {ab_info['ab_wav']} ({ab_info['duration_sec']}s, {ab_info['size_mb']} MB | {ab_info['channels']})")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    spec = load_spec_any(Path(args.file))
    formats = ["midi", "musicxml", "alphatex"] if args.format == "all" else [args.format]
    suffixes = {"midi": ".mid", "musicxml": ".musicxml", "alphatex": ".atex"}
    results = []
    for fmt in formats:
        if fmt == "midi":
            payload, stats = export_midi(spec, string_channels=not args.track_channels)
        elif fmt == "musicxml":
            payload, stats = export_musicxml(spec, include_confidence=args.include_confidence)
        else:
            payload, stats = export_alphatex(spec)
        out_p = Path(args.out)
        if len(formats) > 1:
            stem = out_p.with_suffix("") if out_p.suffix.lower() in suffixes.values() else out_p
            out_p = stem.with_suffix(suffixes[fmt])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(payload, bytes):
            out_p.write_bytes(payload)
        else:
            out_p.write_text(payload, encoding="utf-8")
        stats["path"] = str(out_p)
        stats["bytes"] = out_p.stat().st_size
        results.append(stats)
    print(json.dumps({"exports": results}, ensure_ascii=False))
    return 0


def cmd_preview(args: argparse.Namespace) -> int:
    spec = load_spec_any(Path(args.file))
    html_doc = build_preview_html(spec)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html_doc, encoding="utf-8")
    tracks = normalized_tracks(spec)
    print(json.dumps({
        "preview_html": str(out_p),
        "bytes": out_p.stat().st_size,
        "tracks": [t["name"] for t in tracks],
        "bars": max((len(t["measures"]) for t in tracks), default=0),
        "confidence_bars": sum(1 for t in tracks for m in t["measures"]
                               if m.get("confidence") is not None),
        "external_refs": html_doc.count("http://") + html_doc.count("https://"),
    }, ensure_ascii=False))
    return 0


def cmd_practice(args: argparse.Namespace) -> int:
    _require_dsp()
    song = load_song_any(Path(args.file))
    b_start, b_end = parse_bar_range(args.bars, len(song.measureHeaders))
    if args.track == "all":
        t_idxs = list(range(len(song.tracks)))
    else:
        t_idxs = [int(x.strip()) for x in args.track.split(",")]
    factors = parse_tempo_list(args.tempo, float(song.tempo or 120.0))
    split = args.split or "{tempo}" in args.out
    outputs = []
    if split:
        for factor in factors:
            audio, info = render_practice(
                song, b_start, b_end, [factor], repeat=args.repeat,
                click=not args.no_click, count_in_bars=args.count_in,
                track_indices=t_idxs, sr=args.sr, soundfont=args.soundfont,
                gap_sec=args.gap)
            label = f"{int(round(factor * 100))}pct"
            if "{tempo}" in args.out:
                out_p = Path(args.out.replace("{tempo}", label))
            else:
                p = Path(args.out)
                out_p = p.with_name(f"{p.stem}_{label}{p.suffix or '.wav'}")
            out_p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_p), audio, args.sr, subtype="PCM_16")
            outputs.append({"path": str(out_p), **info})
    else:
        audio, info = render_practice(
            song, b_start, b_end, factors, repeat=args.repeat,
            click=not args.no_click, count_in_bars=args.count_in,
            track_indices=t_idxs, sr=args.sr, soundfont=args.soundfont,
            gap_sec=args.gap)
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_p), audio, args.sr, subtype="PCM_16")
        outputs.append({"path": str(out_p), **info})
    print(json.dumps({
        "practice": outputs, "bars": f"{b_start}-{b_end}",
        "base_bpm": float(song.tempo or 120.0), "tracks": t_idxs,
    }, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Guitar Pro 5 (.gp5) inspect/ascii/build/validate/render/verify/export/preview/practice toolkit")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect a .gp3/.gp4/.gp5 file and optionally export tab.json")
    p_ins.add_argument("file")
    p_ins.add_argument("--export-json", help="Export full editable tab.json to path")
    p_ins.set_defaults(func=cmd_inspect)

    p_asc = sub.add_parser("ascii", help="Render crisp ASCII guitar tab from .gp5 or tab.json")
    p_asc.add_argument("file")
    p_asc.add_argument("--track", type=int, default=0)
    p_asc.add_argument("--bars", help="Bar range e.g. '1-8' or '17-24'")
    p_asc.add_argument("--bars-per-line", type=int, default=4)
    p_asc.set_defaults(func=cmd_ascii)

    p_bld = sub.add_parser("build", help="Compile declarative tab.json to validated .gp5")
    p_bld.add_argument("input_json")
    p_bld.add_argument("-o", "--out", required=True)
    p_bld.set_defaults(func=cmd_build)

    p_val = sub.add_parser("validate", help="Strictly validate .gp5 structure and measure durations")
    p_val.add_argument("file")
    p_val.set_defaults(func=cmd_validate)

    p_ren = sub.add_parser("render", help="Render .gp5 or tab.json to WAV via FluidSynth + .sf2 (or built-in fallback)")
    p_ren.add_argument("file")
    p_ren.add_argument("-o", "--out", required=True)
    p_ren.add_argument("--track", default="all", help="'all' or comma-separated track indices e.g. '0' or '0,1'")
    p_ren.add_argument("--bars", help="Bar range e.g. '1-16'")
    p_ren.add_argument("--bpm", type=float, help="Optional exact float BPM override")
    p_ren.add_argument("--expand-repeats", action="store_true")
    p_ren.add_argument("--sr", type=int, default=22050)
    p_ren.add_argument("--soundfont", help="Optional path to custom .sf2 SoundFont file")
    p_ren.set_defaults(func=cmd_render)

    p_ver = sub.add_parser("verify", help="Compare rendered .gp5 against original guitar.wav (Chroma + 48-bin Octave-CQT + A/B preview)")
    p_ver.add_argument("file", help=".gp5 or tab.json")
    p_ver.add_argument("--ref", required=True, help="Reference isolated guitar.wav (or song audio)")
    p_ver.add_argument("--offset", type=float, default=0.0, help="Timestamp in ref audio corresponding to verified Bar start")
    p_ver.add_argument("--bar1-offset", type=float, help="Timestamp of song Bar 1 downbeat (auto-computes exact offset for any --bars range!)")
    p_ver.add_argument("--bars", help="Bar range to verify (e.g. '1-16' or '81-88')")
    p_ver.add_argument("--track", "--tracks", dest="track", default="0", help="Track index or comma-separated indices (default: 0)")
    p_ver.add_argument("--bpm", type=float, help="Exact float BPM override for tight alignment")
    p_ver.add_argument("--auto-align", action="store_true", help="Auto fine-align offset within +/-350ms")
    p_ver.add_argument("--expand-repeats", action="store_true")
    p_ver.add_argument("--ab-out", help="Optional path to save <=34s Stereo L/R A/B WAV preview")
    p_ver.add_argument("--soundfont", help="Optional path to custom .sf2 SoundFont file")
    p_ver.add_argument("--beat-times", help="JSON list file or prep.json with tracked beat_times for dynamic (piecewise-linear) alignment")
    p_ver.add_argument("--reverb-mix", type=float, default=0.18, help="Simple reverb mix applied to synth before scoring (0=off, default 0.18)")
    p_ver.add_argument("--json", action="store_true")
    p_ver.set_defaults(func=cmd_verify)

    p_exp = sub.add_parser("export", help="Export MIDI (string-per-channel) / MusicXML / alphaTex from .gp5 or tab.json")
    p_exp.add_argument("file", help=".gp5 or tab.json")
    p_exp.add_argument("--format", choices=["midi", "musicxml", "alphatex", "all"], default="all")
    p_exp.add_argument("-o", "--out", required=True,
                       help="Output path (single format) or filename stem (format=all)")
    p_exp.add_argument("--track-channels", action="store_true",
                       help="MIDI: one channel per track for playback (string/fret no longer recoverable)")
    p_exp.add_argument("--include-confidence", action="store_true",
                       help="MusicXML: emit per-measure confidence as direction words (non-standard)")
    p_exp.set_defaults(func=cmd_export)

    p_pre = sub.add_parser("preview", help="Single-file HTML preview: confidence bars, low-confidence filter, click-to-play")
    p_pre.add_argument("file", help=".gp5 or tab.json (tab.json keeps per-measure confidence)")
    p_pre.add_argument("-o", "--out", required=True, help="Output .html path")
    p_pre.set_defaults(func=cmd_preview)

    p_pra = sub.add_parser("practice", help="Slow-practice WAV: bar range x tempo list/ramp + click + count-in")
    p_pra.add_argument("file", help=".gp5 or tab.json")
    p_pra.add_argument("--bars", required=True, help="Bar range e.g. '81-88'")
    p_pra.add_argument("--tempo", default="0.5,0.7,1.0",
                       help="Comma list of factors (0.5), percents (50%%) or BPM (69); "
                            "multiple tempos render as one ramp-loop file unless --split")
    p_pra.add_argument("--repeat", type=int, default=1, help="Passes per tempo (ramp loop)")
    p_pra.add_argument("--no-click", action="store_true", help="Disable metronome click")
    p_pra.add_argument("--count-in", type=int, default=1, help="Count-in bars before first pass")
    p_pra.add_argument("--split", action="store_true",
                       help="One file per tempo (or put {tempo} in -o path)")
    p_pra.add_argument("--track", default="all", help="'all' or comma-separated track indices")
    p_pra.add_argument("--gap", type=float, default=0.4, help="Gap seconds between passes")
    p_pra.add_argument("--sr", type=int, default=44100)
    p_pra.add_argument("--soundfont", help="Optional path to custom .sf2 SoundFont file")
    p_pra.add_argument("-o", "--out", required=True)
    p_pra.set_defaults(func=cmd_practice)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
