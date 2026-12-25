#!/usr/bin/env python3
"""
AI Guitar & Bass Transcription Engine (Basic Pitch ONNX + Optional CUDA TorchCREPE Refinement).

Takes an isolated guitar.wav (or bass.wav / blended guitar+other) and a beat grid (BPM + first downbeat),
extracts polyphonic note events via Spotify Basic Pitch (ONNX Runtime, Python 3.12 native),
suppresses distorted/chorus harmonic overtone ghosts, detects pitch bends, quantizes to exact GP5
durations, solves ergonomic string/fret fingerings via Viterbi DP (fretboard_solver), and outputs:
  - Editable draft.tab.json
  - Raw + quantized MIDI (optional)
  - Optional CUDA TorchCREPE monophonic lead pitch-contour / bend report
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

# Silence noisy optional-backend warnings from basic_pitch (we deliberately use ONNX!)
logging.getLogger().setLevel(logging.ERROR)
warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import librosa
import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from audio_prep import (apply_detune_correction, auto_channel_from_stereo,
                        load_mono, load_stereo, parse_timestamp,
                        stereo_pan_report, stereo_strong,
                        stereo_window_report)
import external_backend as eb
from fretboard_solver import resolve_tuning, solve_fingering
from gp_tool import QUARTER_TICKS, decompose_ticks_to_durations, duration_ticks

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def midi_to_name(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{(m // 12) - 1}"


def _basic_pitch_model(model_path, intra_op_threads: int = 2):
    """Build a basic_pitch Model with an ONNX session pinned to
    ``intra_op_threads``.

    basic_pitch does not expose SessionOptions; its default ORT
    threading measured ~2x slower than intra_op=2 on a 4-core CPU
    (30s clip: 2.31s default vs 1.17s intra=2, 1.98s intra=4).
    We construct the Model object manually for the ONNX backend and
    fall back to the stock constructor on any mismatch (other
    backends / future basic_pitch versions). Set
    AI_GUITAR_TAB_ORT_THREADS=0 to disable pinning."""
    from basic_pitch.inference import Model

    env = os.environ.get("AI_GUITAR_TAB_ORT_THREADS")
    if env is not None:
        try:
            intra_op_threads = int(env)
        except ValueError:
            pass
    if intra_op_threads and str(model_path).endswith(".onnx"):
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(intra_op_threads)
            model = Model.__new__(Model)
            model.model_type = Model.MODEL_TYPES.ONNX
            model.model = ort.InferenceSession(
                str(model_path), sess_options=opts,
                providers=["CPUExecutionProvider"])
            return model
        except Exception:
            pass  # fall through to stock construction
    return Model(model_path)


def run_basic_pitch_onnx(
    wav_path: Path,
    onset_threshold: float = 0.50,
    frame_threshold: float = 0.35,
    min_note_len_ms: float = 75.0,
    min_freq: float = 75.0,
    max_freq: float = 1400.0,
    ort_intra_op_threads: int = 2,
) -> list[dict[str, Any]]:
    """Run Spotify Basic Pitch ONNX model and return clean note event dicts."""
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    model = _basic_pitch_model(ICASSP_2022_MODEL_PATH,
                               intra_op_threads=ort_intra_op_threads)
    _, _, note_events = predict(
        str(wav_path),
        model_or_model_path=model,
        onset_threshold=onset_threshold,
        frame_threshold=frame_threshold,
        minimum_note_length=min_note_len_ms,
        minimum_frequency=min_freq,
        maximum_frequency=max_freq,
        melodia_trick=True,
    )
    events: list[dict[str, Any]] = []
    for ev in note_events:
        # tuple: (start_time_s, end_time_s, pitch_midi, amplitude, pitch_bends)
        s_t, e_t, pitch, amp = float(ev[0]), float(ev[1]), int(ev[2]), float(ev[3])
        bends = list(ev[4]) if len(ev) > 4 and ev[4] is not None else []
        # Estimate max upward bend in semitones (Basic Pitch pitch_bends are in 1/3 semitone bins!)
        max_bend_semis = 0.0
        if bends:
            # Filter out tiny jitter; bends are integers in third-semitone units relative to pitch
            b_arr = np.array(bends, dtype=np.float32)
            # Peak deviation from initial bend
            if len(b_arr) >= 3:
                delta = float(np.max(b_arr) - b_arr[0]) / 3.0
                if delta >= 0.75:
                    max_bend_semis = round(delta, 2)
        events.append({
            "start": s_t,
            "end": e_t,
            "dur": max(0.02, e_t - s_t),
            "pitch": pitch,
            "amp": amp,
            "bend_semis": max_bend_semis,
        })
    events.sort(key=lambda x: (x["start"], x["pitch"]))
    return events


def suppress_overtone_ghosts(
    events: list[dict[str, Any]],
    min_amp: float = 0.22,
    window_sec: float = 0.06,
) -> list[dict[str, Any]]:
    """Remove weak guitar harmonic ghost detections (+12, +19, +24 semitones) and low-amplitude bleed."""
    kept: list[dict[str, Any]] = []
    filtered = [e for e in events if e["amp"] >= min_amp]
    for idx, ev in enumerate(filtered):
        is_ghost = False
        for j, other in enumerate(filtered):
            if idx == j:
                continue
            if abs(other["start"] - ev["start"]) <= window_sec or (
                other["start"] <= ev["start"] <= other["end"] - 0.02
            ):
                interval = ev["pitch"] - other["pitch"]
                # Classic overtone intervals: octave (12), 12th (19), 2-octave (24)
                if interval in (12, 19, 24):
                    # Power/barre-chord top-note protection: a real chord tone
                    # attacks together with the root, sustains comparably and
                    # is not drastically weaker. Ghosts usually decay faster.
                    aligned = abs(other["start"] - ev["start"]) <= 0.02
                    sustained = ev["dur"] >= other["dur"] * 0.8
                    if aligned and sustained and ev["amp"] >= other["amp"] * 0.45:
                        continue
                    if ev["amp"] < other["amp"] * 0.72:
                        is_ghost = True
                        break
                # Adjacent-semitone smudge from vibrato/chorus
                if abs(interval) == 1 and abs(other["start"] - ev["start"]) <= 0.04:
                    if ev["amp"] < other["amp"] * 0.60 and ev["dur"] < other["dur"] * 0.65:
                        is_ghost = True
                        break
        if not is_ghost:
            kept.append(ev)
    return kept



def fold_bass_octaves(events: list[dict[str, Any]],
                      lo: int = 28, hi: int = 55) -> list[dict[str, Any]]:
    """Fold bass-draft octave outliers toward the median register.

    Basic Pitch on bass stems throws notes an octave up (corn wave
    draft mixed D4/G3 into the bass track): pitch class is right,
    register is not, and the fretboard solver happily voices them at
    the top of the neck. A note is folded by +-12 only when it is
    BOTH outside the plausible bass band [lo, hi] (E1..G3) AND more
    than an octave from the (amp-weighted) median pitch — genuine
    high bass lines inside the band, or a genuinely high-centred
    part, are left alone. Returns new dicts; count in
    ``folded_from`` on changed events."""
    if not events:
        return events
    pitches = np.array([e["pitch"] for e in events], dtype=float)
    amps = np.array([max(0.01, float(e.get("amp", 0.5))) for e in events])
    order = np.argsort(pitches)
    cum = np.cumsum(amps[order])
    median = float(pitches[order[np.searchsorted(cum, cum[-1] / 2.0)]])
    out = []
    for e in events:
        p_ = int(e["pitch"])
        orig = p_
        while p_ > hi and p_ > median + 12:
            p_ -= 12
        while p_ < lo and p_ < median - 12:
            p_ += 12
        if p_ != orig:
            e = dict(e, pitch=p_, folded_from=orig)
        out.append(e)
    return out


def bass_draft_guardrail(events: list[dict[str, Any]], n_bars: int,
                         density_max: float = 6.0,
                         pitch_max: int = 60) -> dict[str, Any]:
    """Sanity warnings for a bass draft. WARNINGS ONLY -- never edits
    notes (fold_bass_octaves is the separate, pre-existing correction).

    Motivation: no licence-clean bass transcription model exists and
    the current Basic Pitch bass draft has never been independently
    verified (the one finished bass track adopted its draft almost
    verbatim, so draft-vs-final F1 is circular). Cheap tripwires beat
    silent trust: corn wave's bass draft ran 6.75 notes/bar with top
    pitch 62 (vs ruchang 3.31/bar, top 57) -- either a genuinely busy
    line or guitar bleed transcribed as bass. >6 notes/bar or any
    pitch >60 (above middle C, well into guitar register)
    asks a human/agent to check before adopting the draft."""
    n_bars = max(1, int(n_bars))
    pitches = [int(e["pitch"]) for e in events]
    density = len(events) / n_bars
    warnings: list[str] = []
    if not events:
        warnings.append("bass draft is empty: check stem/engine before "
                        "adopting")
    if density > density_max:
        warnings.append(
            f"bass draft density {density:.2f} notes/bar > {density_max:g}: "
            "unusually busy for bass -- check for guitar bleed / ghost "
            "notes before adopting")
    if pitches and max(pitches) > pitch_max:
        n_high = sum(1 for p_ in pitches if p_ > pitch_max)
        warnings.append(
            f"bass draft top pitch {max(pitches)} > {pitch_max} "
            f"({n_high} note(s) above): suspect guitar bleed or octave-up "
            "errors -- verify register by ear/probe")
    return {
        "notes": len(events),
        "bars": n_bars,
        "notes_per_bar": round(density, 2),
        "pitch_min": min(pitches) if pitches else None,
        "pitch_max": max(pitches) if pitches else None,
        "pitch_median": (int(np.median(pitches)) if pitches else None),
        "warnings": warnings,
    }

def segment_f0_notes(f0: np.ndarray, conf: np.ndarray,
                     times: np.ndarray) -> list[dict[str, Any]]:
    """Segment a monophonic F0 track into notes (conf>0.45 voiced,
    >0.65 st jump closes a segment, >=60ms minimum). Shared by the
    SwiftF0 and TorchCREPE engines so both fuse identically."""
    midi_cont = np.where(conf > 0.45,
                         69.0 + 12.0 * np.log2(np.maximum(f0, 1.0) / 440.0),
                         np.nan)
    notes: list[dict[str, Any]] = []

    def close(seg_start: int, i: int) -> None:
        if times[i] - times[seg_start] < 0.06:
            return
        seg_vals = midi_cont[seg_start:i]
        base_m = int(round(float(np.nanmedian(
            seg_vals[: max(2, len(seg_vals) // 3)]))))
        peak_dev = float(np.nanmax(seg_vals) - base_m)
        notes.append({
            "start": round(float(times[seg_start]), 3),
            "end": round(float(times[i]), 3),
            "pitch": base_m,
            "note": midi_to_name(base_m),
            "bend_semis": round(peak_dev, 2) if peak_dev >= 0.65 else 0.0,
            "conf": round(float(np.mean(conf[seg_start:i])), 2),
        })

    in_seg = False
    seg_start = 0
    for i in range(len(midi_cont)):
        val = midi_cont[i]
        if not np.isnan(val):
            if not in_seg:
                in_seg, seg_start = True, i
            elif abs(val - float(np.nanmedian(midi_cont[seg_start:i]))) > 0.65:
                close(seg_start, i)
                seg_start = i
        elif in_seg:
            close(seg_start, i)
            in_seg = False
    if in_seg and len(midi_cont):
        close(seg_start, len(midi_cont) - 1)
    return notes


def analyze_lead_with_swiftf0(
    audio_mono: np.ndarray,
    sr: int,
    fmin: float = 80.0,
    fmax: float = 1200.0,
) -> dict[str, Any]:
    """SwiftF0 monophonic pitch tracker (MIT, 132KB ONNX, RTF ~0.1 on CPU).

    Optional dependency, lazily imported: ``pip install swift-f0``
    (needs onnxruntime; non-16k input is resampled here with librosa so
    the soxr extra is not required). Raises ImportError when absent so
    the caller can fall back to TorchCREPE.
    """
    from swift_f0 import SwiftF0  # lazy optional dependency

    target_sr = 16000
    y = (librosa.resample(audio_mono, orig_sr=sr, target_sr=target_sr)
         if sr != target_sr else audio_mono)
    result = SwiftF0().detect(np.asarray(y, dtype=np.float32), target_sr,
                              fmin=fmin, fmax=fmax)
    f0 = np.asarray(result.pitch_hz, dtype=np.float64)
    conf = np.asarray(result.confidence, dtype=np.float64)
    times = np.asarray(result.timestamps, dtype=np.float64)
    notes = segment_f0_notes(f0, conf, times)
    return {"device": "cpu", "model": "swiftf0", "engine": "swiftf0",
            "note_count": len(notes), "notes": notes}


def analyze_lead_f0(audio_mono: np.ndarray, sr: int, fmin: float = 80.0,
                    fmax: float = 1200.0, engine: str = "auto",
                    crepe_model: str = "full") -> dict[str, Any]:
    """Run the monophonic F0 engine. ``auto`` (default) prefers SwiftF0
    (tiny/fast/calibrated confidence) and falls back to TorchCREPE when
    swift-f0 is not installed; the report records which engine ran."""
    if engine in ("auto", "swiftf0"):
        try:
            return analyze_lead_with_swiftf0(audio_mono, sr, fmin=fmin, fmax=fmax)
        except ImportError:
            if engine == "swiftf0":
                raise RuntimeError(
                    "swift-f0 not installed: `pip install swift-f0` "
                    "(MIT, 132KB model), or use --f0-engine crepe/auto.")
    rep = analyze_lead_with_torchcrepe(audio_mono, sr, fmin=fmin, fmax=fmax,
                                       model=crepe_model)
    rep["engine"] = "crepe"
    if engine == "auto":
        rep["fallback_from"] = "swiftf0 (not installed)"
    return rep



def analyze_lead_with_torchcrepe(
    audio_mono: np.ndarray,
    sr: int,
    fmin: float = 80.0,
    fmax: float = 1200.0,
    hop_ms: float = 20.0,
    model: str = "full",
) -> dict[str, Any]:
    """Run CUDA TorchCREPE monophonic pitch tracker for high-precision solo / melody / bend inspection."""
    if model not in ("tiny", "full"):
        raise ValueError(f"TorchCREPE model must be 'tiny' or 'full', got {model!r} "
                         "(torchcrepe ships no small/medium/large)")
    import torch
    import torchcrepe

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # batch_size=1024 OOM-killed a 28s clip on CPU (6GB); scale by device.
    batch_size = 1024 if device == "cuda" else 32
    target_sr = 16000
    y = librosa.resample(audio_mono, orig_sr=sr, target_sr=target_sr) if sr != target_sr else audio_mono
    hop_length = int(round(target_sr * hop_ms / 1000.0))
    tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(0)

    pitch, periodicity = torchcrepe.predict(
        tensor,
        target_sr,
        hop_length=hop_length,
        fmin=fmin,
        fmax=fmax,
        model=model,
        batch_size=batch_size,
        device=device,
        return_periodicity=True,
    )
    f0 = pitch.squeeze(0).cpu().numpy()
    conf = periodicity.squeeze(0).cpu().numpy()
    times = np.arange(len(f0)) * (hop_length / target_sr)

    notes = segment_f0_notes(f0, conf, times)
    return {"device": device, "model": model, "note_count": len(notes), "notes": notes}



def fuse_engine_events(
    sources: dict[str, list[dict[str, Any]]],
    weights: dict[str, float] | None = None,
    single_source_min_conf: float = 0.35,
) -> list[dict[str, Any]]:
    """Confidence fusion across transcription engines.

    Events from different engines with the same pitch and onset within 60ms
    are clustered. Multi-engine agreement is adopted with boosted confidence;
    single-engine events survive only above a confidence threshold (they are
    the usual ghost/bleed suspects). Each output event carries `confidence`
    and `sources`. Configurable via weights/threshold.
    """
    weights = weights or {}
    tagged: list[dict[str, Any]] = []
    for src_name, evs in sources.items():
        w = float(weights.get(src_name, 1.0))
        for e in evs:
            conf = float(e.get("confidence", e.get("amp", e.get("conf", 0.5))))
            tagged.append({**e, "_src": src_name, "_w": w, "_conf": conf})
    tagged.sort(key=lambda x: (x["start"], x["pitch"]))

    clusters: list[list[dict[str, Any]]] = []
    for ev in tagged:
        placed = False
        for cl in clusters[-24:]:
            head = cl[0]
            if head["pitch"] == ev["pitch"] and abs(head["start"] - ev["start"]) <= 0.06:
                if all(c["_src"] != ev["_src"] for c in cl):
                    cl.append(ev)
                    placed = True
                    break
        if not placed:
            clusters.append([ev])

    out: list[dict[str, Any]] = []
    for cl in clusters:
        srcs = sorted({c["_src"] for c in cl})
        wsum = sum(c["_w"] for c in cl)
        if wsum > 0:
            conf = sum(c["_conf"] * c["_w"] for c in cl) / wsum
            start = float(np.average([c["start"] for c in cl],
                                     weights=[c["_w"] for c in cl]))
        else:
            # All-zero weights used to crash (ZeroDivisionError in
            # np.average); fall back to unweighted means.
            conf = float(np.mean([c["_conf"] for c in cl]))
            start = float(np.mean([c["start"] for c in cl]))
        if len(srcs) >= 2:
            conf = min(1.0, conf + 0.18 * (len(srcs) - 1))
        elif conf < single_source_min_conf:
            continue
        base = max(cl, key=lambda c: c["_w"] * c["_conf"])
        merged = {k: v for k, v in base.items() if not k.startswith("_")}
        merged["start"] = start
        merged["end"] = float(max(c["end"] for c in cl))
        merged["dur"] = max(0.02, merged["end"] - merged["start"])
        merged["amp"] = float(max(c.get("amp", c["_conf"]) for c in cl))
        merged["confidence"] = round(float(conf), 3)
        merged["sources"] = srcs
        out.append(merged)
    out.sort(key=lambda x: (x["start"], x["pitch"]))
    return out



def merge_channel_events(left: list[dict[str, Any]],
                         right: list[dict[str, Any]],
                         tol_sec: float = 0.06) -> list[dict[str, Any]]:
    """Union of per-channel (L/R) transcriptions with dedupe.

    Hard-panned dual guitars collapse in a mono mix (Chorus2 of ruchang:
    mono F1 0.571 vs L-union-R 0.850). Same-pitch onsets within ``tol_sec``
    across channels are the same note: keep the stronger detection, widen
    the span, and tag sources. Channel-exclusive notes all survive.
    """
    tagged = ([{**e, "_chan": "left"} for e in left]
              + [{**e, "_chan": "right"} for e in right])
    tagged.sort(key=lambda x: (x["start"], x["pitch"]))
    merged: list[dict[str, Any]] = []
    for ev in tagged:
        dup = None
        for cand in reversed(merged[-32:]):
            if (cand["pitch"] == ev["pitch"]
                    and abs(cand["start"] - ev["start"]) <= tol_sec
                    and ev["_chan"] not in cand.get("channels", [])):
                dup = cand
                break
        if dup is None:
            out = {k: v for k, v in ev.items() if not k.startswith("_")}
            out["channels"] = [ev["_chan"]]
            merged.append(out)
        else:
            dup["channels"] = sorted(set(dup["channels"]) | {ev["_chan"]})
            dup["end"] = max(dup["end"], ev["end"])
            dup["dur"] = max(0.02, dup["end"] - dup["start"])
            if ev.get("amp", 0) > dup.get("amp", 0):
                dup["amp"] = ev["amp"]
                dup["confidence"] = max(float(dup.get("confidence", 0)),
                                        float(ev.get("confidence", ev["amp"])))
                dup["bend_semis"] = max(float(dup.get("bend_semis", 0)),
                                        float(ev.get("bend_semis", 0)))
    merged.sort(key=lambda x: (x["start"], x["pitch"]))
    return merged


# Dual-guitar gate thresholds. Feature definition matters more than the
# numbers: raw +-60ms onset matching put positive/negative windows only
# 0.008 apart in exclusive_frac on the two calibration songs (a coin
# flip on the next song); rounding onsets to 0.5-beat (slot8) slots and
# comparing (slot, pitch) sets widened the gap to 0.144 with the SAME
# 0.45 / 12 thresholds. 0.25-beat slots and quantized-draft sets both
# false-fire (onset jitter crosses slot boundaries).
# SAMPLE-SIZE WARNING: positives are 4 windows from ONE dual-guitar
# chorus; negatives ~1.5 songs. This is a max-margin rule on n=2 songs,
# not a statistical calibration -- hence the two-level output: strong
# (exclusive + stereo-confirmed, safe to auto-split/union) vs weak
# (exclusive only, hint for a human/agent, never auto-split). A centred
# dual-guitar mix lands in weak by design: L/R cannot separate its
# parts anyway. A hard-panned double-track of the SAME part has low
# correlation but low exclusivity, so the exclusive gate blocks it.
DUAL_EXCL_MIN = 0.45
DUAL_DENSITY_MIN = 12.0


def classify_dual_window(exclusive_frac: float, notes_per_bar: float,
                         lr_correlation: float | None = None,
                         side_to_mid_db: float | None = None) -> str:
    """'strong' | 'weak' | 'none' for one 4-bar window (see warning)."""
    if exclusive_frac < DUAL_EXCL_MIN or notes_per_bar < DUAL_DENSITY_MIN:
        return "none"
    return ("strong" if stereo_strong(lr_correlation, side_to_mid_db)
            else "weak")


def dual_guitar_gate(left: list[dict[str, Any]], right: list[dict[str, Any]],
                     bpm: float, offset_sec: float,
                     beats_per_bar: int = 4,
                     stereo_windows: list[dict[str, Any]] | None = None,
                     ) -> dict[str, Any]:
    """Suggest (not force) a two-guitar split from per-channel note maps.

    Per 4-bar window, onsets are rounded to 0.5-beat slots and the
    (slot, pitch) sets compared: exclusive_frac = 1 - shared/union,
    density = union notes/bar. exclusive>=0.45 and density>=12 plus
    per-window stereo confirmation (corr<0.6 or side/mid>-6dB) is a
    STRONG window (auto-split/union justified); exclusive/density
    passing without strong stereo is a WEAK hint only. Without stereo
    data every passing window is weak. See sample-size warning above.
    """
    beat_dur = 60.0 / bpm
    stereo_by_bars = {w.get("bars"): w for w in (stereo_windows or [])}

    def window_of(e: dict[str, Any]) -> int | None:
        rel_beats = (e["start"] - offset_sec) / beat_dur
        if rel_beats < -0.5:
            return None
        return int(rel_beats // beats_per_bar) // 4

    def slot_set(evs: list[dict[str, Any]], w: int) -> set[tuple[int, int]]:
        # 0.5-beat slot index (slot8); window assigned by raw onset, as
        # in the calibration experiment.
        return {(int(round(((e["start"] - offset_sec) / beat_dur) / 0.5)),
                 int(e["pitch"]))
                for e in evs if window_of(e) == w}

    windows = []
    all_windows = sorted({w for e in left + right
                          if (w := window_of(e)) is not None})
    for w in all_windows:
        lset, rset = slot_set(left, w), slot_set(right, w)
        union = len(lset | rset)
        shared = len(lset & rset)
        excl = 1.0 - shared / max(1, union)
        dens = union / 4.0
        bars = f"{w * 4 + 1}-{w * 4 + 4}"
        st = stereo_by_bars.get(bars, {})
        corr = st.get("lr_correlation")
        side_db = st.get("side_to_mid_db")
        level = classify_dual_window(excl, dens, corr, side_db)
        windows.append({
            "bars": bars,
            "exclusive_frac": round(excl, 3),
            "notes_per_bar": round(dens, 1),
            "lr_correlation": corr,
            "side_to_mid_db": side_db,
            "stereo_strong": bool(stereo_strong(corr, side_db)),
            "level": level,
            "split_suggested": level == "strong",
            "weak_hint": level == "weak",
        })
    strong_bars = [w["bars"] for w in windows if w["level"] == "strong"]
    weak_bars = [w["bars"] for w in windows if w["level"] == "weak"]
    parts = []
    if strong_bars:
        parts.append("dual-guitar split suggested (strong: exclusive + "
                     "stereo-confirmed) for bars " + ", ".join(strong_bars))
    if weak_bars:
        parts.append("weak dual-guitar hint (exclusive but stereo not "
                     "strong; review, do not auto-split) for bars "
                     + ", ".join(weak_bars))
    return {
        "feature": "slot8_0.5beat_set",
        "thresholds": {"exclusive_frac_min": DUAL_EXCL_MIN,
                       "notes_per_bar_min": DUAL_DENSITY_MIN,
                       "stereo_corr_max": 0.6, "stereo_side_db_min": -6.0},
        "windows": windows,
        "split_suggested_bars": strong_bars,
        "weak_hint_bars": weak_bars,
        "hint": "; ".join(parts) if parts else "no dual-guitar split suggested",
    }

def run_external_transcriber(wav_path: Path, engine: str,
                             weights_path: str | None = None,
                             instrument_filter: str | None = None,
                             timeout_sec: float = 1800.0) -> list[dict[str, Any]]:
    """Optional external transcription backend (protocol v1).

    engine='external'|'guitab'|'muscriptor'|'harmonica' all run a
    user-configured wrapper template ({input} {output}, no shell;
    AI_GUITAR_TAB_<ENGINE>_CMD, generic AI_GUITAR_TAB_TRANSCRIBER_CMD
    as fallback)
    and validate/normalise its notes JSON via external_backend. This
    project never imports external backend code and never bundles or
    downloads weights: MuScriptor (CC BY-NC, gated) and guitab
    (CC BY-NC-SA) stay user-installed wrappers — MuScriptor in
    particular is a stub here, its API is not called directly; without
    a configured wrapper the error carries the gated-licence steps.
    string/fret/instrument/technique fields are preserved (see
    quantize_events_to_tab_json for how string/fret constrains fingering).
    """
    if engine not in eb.TRANSCRIBE_BACKENDS:
        raise eb.BackendError(f"unknown external engine {engine!r}")
    pf = eb.preflight(engine, weights_path=weights_path)
    if not pf.ok:
        raise eb.BackendError("; ".join(pf.problems) + "\n" + pf.guidance)
    return eb.run_transcriber_cmd(
        wav_path, backend=engine, timeout_sec=timeout_sec,
        instrument_filter=instrument_filter)


# Per-bar quantization grids: name -> (tick offsets within a beat, penalty).
# Penalty (x6 ms-equivalent) keeps straight bars on straight grids despite
# onset jitter; per-beat choice overfits, per-bar choice does not.
BAR_GRIDS: dict[str, tuple[list[int], float]] = {
    "8th": ([0, 480], 0.0),
    "16th": ([0, 240, 480, 720], 2.0),
    "triplet8": ([0, 320, 640], 8.0),
    "swing8": ([0, 640], 10.0),
    "triplet16": ([0, 160, 320, 480, 640, 800], 14.0),
}


def _dur_str(spec: tuple[int, bool, int, int]) -> str:
    d_val, d_dot, d_ent, _ = spec
    return f"{d_val}{'t' if d_ent == 3 else ''}{'.' if d_dot else ''}"


def _bar_positions(grid_name: str, beats_per_bar: int) -> list[int]:
    offsets, _ = BAR_GRIDS[grid_name]
    return sorted(b * QUARTER_TICKS + o
                  for b in range(beats_per_bar) for o in offsets)


def choose_bar_grid(rel_onsets_sec: list[float], pitches: list[int],
                    beat_dur: float, beats_per_bar: int = 4) -> str:
    """Pick the quantization grid for one bar by onset fit + complexity
    penalty + same-pitch collision penalty (merged notes)."""
    if not rel_onsets_sec:
        return "16th"
    bar_ticks = beats_per_bar * QUARTER_TICKS
    best_name, best_cost = "16th", float("inf")
    for name, (_, penalty) in BAR_GRIDS.items():
        positions = _bar_positions(name, beats_per_bar) + [bar_ticks]
        pos_sec = [t / QUARTER_TICKS * beat_dur for t in positions]
        cost = penalty * 6.0
        seen: set[tuple[int, int]] = set()
        for onset, pitch in zip(rel_onsets_sec, pitches):
            j = min(range(len(pos_sec)), key=lambda i: abs(pos_sec[i] - onset))
            cost += abs(pos_sec[j] - onset) * 1000.0
            key = (positions[j], pitch)
            if key in seen:
                cost += 200.0  # same pitch merged into one slot = lost note
            seen.add(key)
        if cost < best_cost:
            best_name, best_cost = name, cost
    return best_name


def quantize_events_to_tab_json(
    events: list[dict[str, Any]],
    bpm: float,
    offset_sec: float,
    total_duration_sec: float,
    beats_per_bar: int = 4,
    grid_subdiv: int = 4,  # 4 = 16th notes per quarter beat, 2 = 8th notes
    tuning: str = "standard",
    capo: int = 0,
    instrument: str = "electric_clean",
    track_name: str = "Guitar (Auto Draft)",
    title: str = "Untitled",
    artist: str = "",
    key_str: str = "CMajor",
    max_polyphony: int = 4,
    prefer_pos: float | None = None,
    prefer_open: bool = True,
    multi_grid: bool = False,
) -> dict[str, Any]:
    """Quantize continuous-time note events to exact bar/beat grid and solve
    fretboard fingerings. With ``multi_grid=True`` each bar independently
    chooses among 8th/16th/triplet8/swing8/triplet16 grids (triplet and
    swing bars otherwise quantize with ~24ms error and merged notes);
    default behaviour is the fixed straight grid, unchanged."""
    beat_dur = 60.0 / bpm
    bar_dur = beat_dur * beats_per_bar
    bar_ticks = beats_per_bar * QUARTER_TICKS
    default_grid = "16th" if grid_subdiv >= 4 else "8th"
    n_bars = max(1, int(np.ceil((total_duration_sec - offset_sec) / bar_dur)))

    # Choose a grid per bar (multi_grid) or use the fixed grid everywhere.
    bar_grids: list[str] = []
    for bar_idx in range(n_bars):
        if not multi_grid:
            bar_grids.append(default_grid)
            continue
        lo = offset_sec + bar_idx * bar_dur - 0.06
        hi = offset_sec + (bar_idx + 1) * bar_dur - 0.06
        here = [e for e in events if lo <= e["start"] < hi]
        bar_grids.append(choose_bar_grid(
            [e["start"] - (offset_sec + bar_idx * bar_dur) for e in here],
            [e["pitch"] for e in here], beat_dur, beats_per_bar))

    # Bucket notes into (bar, tick-in-bar) onset positions.
    buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for ev in events:
        rel_t = ev["start"] - offset_sec
        if rel_t < -0.5 * (beat_dur / grid_subdiv):
            continue
        bar_idx = int(rel_t // bar_dur)
        if bar_idx < 0:
            bar_idx = 0
        if bar_idx >= n_bars:
            continue
        positions = _bar_positions(bar_grids[bar_idx], beats_per_bar) + [bar_ticks]
        rel_in_bar = rel_t - bar_idx * bar_dur
        tick = min(positions,
                   key=lambda t: abs(t / QUARTER_TICKS * beat_dur - rel_in_bar))
        if tick >= bar_ticks:  # snapped across the barline
            bar_idx, tick = bar_idx + 1, 0
            if bar_idx >= n_bars:
                continue
        buckets.setdefault((bar_idx, tick), []).append(ev)

    # Deduplicate same pitch inside same position, cap polyphony by amp.
    ordered = sorted(buckets.keys())
    clean_buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
    slot_events: list[dict[str, Any]] = []
    for pos in ordered:
        by_pitch: dict[int, dict[str, Any]] = {}
        for ev in buckets[pos]:
            if ev["pitch"] not in by_pitch or ev["amp"] > by_pitch[ev["pitch"]]["amp"]:
                by_pitch[ev["pitch"]] = ev
        chosen = sorted(by_pitch.values(), key=lambda x: x["amp"],
                        reverse=True)[:max_polyphony]
        chosen.sort(key=lambda x: x["pitch"])
        clean_buckets[pos] = chosen
        slot_events.append({
            "pitches": [c["pitch"] for c in chosen],
            "beat_pos": pos[0] * beats_per_bar + pos[1] / QUARTER_TICKS,
        })

    solved_sf = solve_fingering(
        slot_events, tuning=tuning, capo=capo,
        prefer_pos=prefer_pos, prefer_open=prefer_open)
    open_pitches = resolve_tuning(tuning, capo=capo)
    pos_to_sf = dict(zip(ordered, solved_sf))
    # External backends (e.g. guitab) may supply string/fret per note:
    # when every note in a slot carries a consistent assignment (unique
    # strings, open_pitch+fret == pitch in this tuning) it is a hard
    # constraint and overrides the solver — that fingering is the whole
    # point of such backends. Partial/inconsistent data falls back to
    # the solver untouched.
    for pos in ordered:
        evs = clean_buckets[pos]
        if evs and all("string" in e and "fret" in e for e in evs):
            sf = [(int(e["string"]), int(e["fret"])) for e in evs]
            if (len({st for st, _ in sf}) == len(sf)
                    and all(1 <= st <= len(open_pitches)
                            and open_pitches[st - 1] + fr == e["pitch"]
                            for (st, fr), e in zip(sf, evs))):
                pos_to_sf[pos] = sorted(sf, key=lambda x: -x[0])

    measures: list[dict[str, Any]] = []
    for bar_idx in range(n_bars):
        active = [tick for (b, tick) in ordered if b == bar_idx]
        offsets, _ = BAR_GRIDS[bar_grids[bar_idx]]
        step_ticks = min([o2 - o1 for o1, o2 in zip(offsets, offsets[1:])]
                         + [QUARTER_TICKS - offsets[-1]])
        beats: list[dict[str, Any]] = []
        cursor = 0
        for idx_in_bar, tick in enumerate(active):
            if tick > cursor:
                for spec in decompose_ticks_to_durations(tick - cursor):
                    beats.append({"d": _dur_str(spec)})
                cursor = tick
            next_bound = (active[idx_in_bar + 1]
                          if idx_in_bar + 1 < len(active) else bar_ticks)
            evs_here = clean_buckets[(bar_idx, tick)]
            dur_ticks_est = int(round(
                max(e["dur"] for e in evs_here) / beat_dur * QUARTER_TICKS
                / step_ticks)) * step_ticks
            span_ticks = min(next_bound - tick, max(step_ticks, dur_ticks_est))
            dur_parts = decompose_ticks_to_durations(span_ticks)
            if not dur_parts:
                continue
            sf_list = pos_to_sf.get((bar_idx, tick), [])
            pitch_meta = {e["pitch"]: e for e in evs_here}
            notes_payload = []
            avg_amp = float(np.mean([e["amp"] for e in evs_here])) if evs_here else 0.7
            vel = int(np.clip(round(65 + avg_amp * 55), 55, 118))
            for st_num, fret in sf_list:
                meta = pitch_meta.get(open_pitches[st_num - 1] + fret, {})
                bend_s = float(meta.get("bend_semis", 0.0))
                flags = ["b1"] if bend_s >= 1.6 else ["b0.5"] if bend_s >= 0.75 else []
                tech = str(meta.get("technique", "")).strip().lower()
                tech_flag = {"hammer": "hp", "hammer-on": "hp", "pull": "hp",
                             "pull-off": "hp", "slide": "s", "mute": "pm",
                             "palm-mute": "pm", "palm_mute": "pm",
                             "harmonic": "nh", "vibrato": "v"}.get(tech)
                if tech_flag and tech_flag not in flags:
                    flags.append(tech_flag)
                elif tech == "bend" and not flags:
                    flags.append("b0.5")
                notes_payload.append([st_num, fret, ",".join(flags)] if flags
                                     else [st_num, fret])
            for p_i, spec in enumerate(dur_parts):
                if p_i == 0:
                    beats.append({"d": _dur_str(spec), "n": notes_payload, "v": vel})
                else:
                    beats.append({"d": _dur_str(spec),
                                  "n": [[n[0], n[1], "t"] for n in notes_payload],
                                  "v": vel})
            cursor = tick + span_ticks
        if cursor < bar_ticks:
            for spec in decompose_ticks_to_durations(bar_ticks - cursor):
                beats.append({"d": _dur_str(spec)})
        bar_confs = [float(e.get("confidence", e.get("amp", 0.7)))
                     for tick in active for e in clean_buckets[(bar_idx, tick)]]
        measure_obj: dict[str, Any] = {"beats": beats}
        if multi_grid:
            measure_obj["grid"] = bar_grids[bar_idx]
        if bar_confs:
            measure_obj["confidence"] = round(float(np.mean(bar_confs)), 3)
            if measure_obj["confidence"] < 0.55:
                measure_obj["uncertain"] = True
        measures.append(measure_obj)

    grid_note = ("multi-grid per bar" if multi_grid
                 else f"grid=1/{grid_subdiv * 4}")
    return {
        "title": title,
        "artist": artist,
        "tempo": int(round(bpm)),
        "time_signature": f"{beats_per_bar}/4",
        "key": key_str,
        "notes": f"Auto-transcribed draft (BPM={bpm:.2f}, offset={offset_sec:.3f}s, {grid_note}). Review & refine before final export.",
        "tracks": [
            {
                "name": track_name,
                "instrument": instrument,
                "tuning": tuning,
                "capo": capo,
                "volume": 104,
                "pan": 64,
                "measures": measures,
            }
        ],
    }


def _merge_bar_windows(bars: list[int], max_span: int = 8, max_gap: int = 2) -> list[tuple[int, int]]:
    """Group nearby conflict bars into contiguous review windows <= max_span bars."""
    if not bars:
        return []
    ordered = sorted(set(bars))
    windows: list[tuple[int, int]] = []
    s = e = ordered[0]
    for b in ordered[1:]:
        if b - e <= max_gap + 1 and (b - s + 1) <= max_span:
            e = b
        else:
            windows.append((s, e))
            s = e = b
    windows.append((s, e))
    return windows


def build_vote_radar(
    accepted: list[dict[str, Any]],
    disputed: list[dict[str, Any]],
    *,
    bpm: float,
    offset_sec: float,
    n_bars: int,
    beats_per_bar: int = 4,
    total_voters: int = 3,
    min_votes: int = 2,
    voters: list[str] | None = None,
    audio_path: str | None = None,
    bar1_offset_global: float | None = None,
    clip_start_sec: float = 0.0,
) -> dict[str, Any]:
    """Build per-bar disagreement radar from multi-engine voting results.

    Classifies each bar into:
      - TRUST    (green): zero disputed notes and agreement_ratio >= 0.80
      - CONFLICT (red)  : heavy disagreement (disputed >= 2 and agree < 0.55,
                          or disputed > accepted, or 0 unanimous with disputed >= 1)
      - CHECK    (amber): moderate disagreement / majority-only bars
      - EMPTY           : no voted or disputed events in this bar

    Also produces ready-to-run audio_prep.py ``listen`` and ``chord-probe``
    triage commands for top CONFLICT bar windows so multimodal LLMs focus
    ear-checking effort where engines actually disagree.
    """
    beat_dur = 60.0 / float(bpm)
    bar_dur = beat_dur * beats_per_bar
    n_bars = max(1, int(n_bars))
    per_bar_acc: dict[int, list[dict[str, Any]]] = {b: [] for b in range(1, n_bars + 1)}
    per_bar_dis: dict[int, list[dict[str, Any]]] = {b: [] for b in range(1, n_bars + 1)}

    def _bar_and_beat(t_sec: float) -> tuple[int, float] | None:
        rel = float(t_sec) - float(offset_sec)
        if rel < -0.25 * beat_dur:
            return None
        b_idx = max(0, int(rel // bar_dur))
        bar_num = b_idx + 1
        if bar_num > n_bars:
            return None
        beat_in_bar = max(0.0, (rel - b_idx * bar_dur) / beat_dur) + 1.0
        return bar_num, round(beat_in_bar, 2)

    for ev in accepted:
        loc = _bar_and_beat(ev["start"])
        if loc is not None:
            bar_num, beat_pos = loc
            per_bar_acc[bar_num].append({**ev, "_beat": beat_pos})

    for ev in disputed:
        loc = _bar_and_beat(ev["start"])
        if loc is not None:
            bar_num, beat_pos = loc
            per_bar_dis[bar_num].append({**ev, "_beat": beat_pos})

    bars_report: list[dict[str, Any]] = []
    tier_counts = {"TRUST": 0, "CHECK": 0, "CONFLICT": 0, "EMPTY": 0}
    conflict_bars: list[int] = []
    check_bars: list[int] = []
    trust_bars: list[int] = []

    for b in range(1, n_bars + 1):
        acc = per_bar_acc[b]
        dis = per_bar_dis[b]
        unanimous = sum(1 for e in acc if int(e.get("votes", min_votes)) >= total_voters)
        majority = len(acc) - unanimous
        disputed_n = len(dis)
        total_n = unanimous + majority + disputed_n
        if total_n == 0:
            tier = "EMPTY"
            agree = 1.0
        else:
            agree = round((unanimous + 0.6 * majority) / total_n, 3)
            if (disputed_n > len(acc)
                    or (unanimous == 0 and disputed_n >= 1)
                    or (disputed_n >= 2 and agree < 0.55)):
                tier = "CONFLICT"
            elif disputed_n == 0 and agree >= 0.80:
                tier = "TRUST"
            else:
                tier = "CHECK"

        tier_counts[tier] += 1
        if tier == "CONFLICT":
            conflict_bars.append(b)
        elif tier == "CHECK":
            check_bars.append(b)
        elif tier == "TRUST":
            trust_bars.append(b)

        disputed_notes = [
            {
                "beat": e["_beat"],
                "pitch": int(e["pitch"]),
                "note": midi_to_name(int(e["pitch"])),
                "sources": list(e.get("sources", [])),
                "votes": int(e.get("votes", 1)),
                "amp": round(float(e.get("amp", e.get("confidence", 0.5))), 2),
            }
            for e in sorted(dis, key=lambda x: (x["_beat"], x["pitch"]))
        ]
        bars_report.append({
            "bar": b,
            "tier": tier,
            "unanimous": unanimous,
            "majority": majority,
            "disputed": disputed_n,
            "accepted": len(acc),
            "agreement_ratio": agree,
            "summary": f"{total_voters}/{total_voters}:{unanimous} {min_votes}/{total_voters}:{majority} 1/{total_voters}:{disputed_n}",
            "disputed_notes": disputed_notes,
        })

    # Rank conflict bars by severity (more disputed notes, lower agreement ratio)
    bar_by_num = {r["bar"]: r for r in bars_report}
    top_conflict_bars = sorted(
        conflict_bars,
        key=lambda b: (-bar_by_num[b]["disputed"], bar_by_num[b]["agreement_ratio"], b),
    )

    # Build ready-to-run listen / chord-probe triage commands for conflict windows
    audio_ref = audio_path or "<guitar.wav>"
    global_t0 = float(bar1_offset_global if bar1_offset_global is not None else (clip_start_sec + offset_sec))
    triage_commands: list[dict[str, Any]] = []
    for w_start, w_end in _merge_bar_windows(conflict_bars, max_span=8, max_gap=2)[:6]:
        win_start_sec = max(0.0, clip_start_sec + offset_sec + (w_start - 1) * bar_dur - 0.5)
        win_dur_sec = min(28.0, round((w_end - w_start + 1) * bar_dur + 1.0, 1))
        bar_spec = f"{w_start}" if w_start == w_end else f"{w_start}-{w_end}"
        win_disputed = sum(bar_by_num[b]["disputed"] for b in range(w_start, w_end + 1))
        triage_commands.append({
            "bars": bar_spec,
            "bar_start": w_start,
            "bar_end": w_end,
            "disputed_notes": win_disputed,
            "start_sec": round(win_start_sec, 2),
            "duration_sec": win_dur_sec,
            "listen_cmd": (
                f'python scripts/audio_prep.py listen "{audio_ref}" '
                f'--start {win_start_sec:.2f} --duration {win_dur_sec:.1f} '
                f'--speed 0.70 --click-bpm {bpm:.2f} --click-offset {global_t0:.4f}'
            ),
            "chord_probe_cmd": (
                f'python scripts/audio_prep.py chord-probe "{audio_ref}" '
                f'--bpm {bpm:.2f} --bar1-offset {global_t0:.4f} --bars {bar_spec}'
            ),
        })

    return {
        "voters": list(voters) if voters is not None else [],
        "total_voters": total_voters,
        "min_votes": min_votes,
        "bpm": round(float(bpm), 2),
        "bar1_offset_sec": round(global_t0, 4),
        "n_bars": n_bars,
        "tier_counts": tier_counts,
        "conflict_bars": conflict_bars,
        "top_conflict_bars": top_conflict_bars[:12],
        "check_bars": check_bars,
        "trust_bars": trust_bars,
        "triage_commands": triage_commands,
        "bars": bars_report,
    }


def attach_vote_radar_to_tab_json(tab_json: dict[str, Any], vote_radar: dict[str, Any]) -> None:
    """Attach compact per-bar vote metadata onto tab_json measures and top-level summary."""
    tracks = tab_json.get("tracks") or []
    if tracks:
        measures = tracks[0].get("measures") or []
        by_bar = {r["bar"]: r for r in vote_radar.get("bars", [])}
        for idx, meas in enumerate(measures, start=1):
            info = by_bar.get(idx)
            if not info:
                continue
            meas["vote"] = {
                "tier": info["tier"],
                "unanimous": info["unanimous"],
                "majority": info["majority"],
                "disputed": info["disputed"],
                "agreement_ratio": info["agreement_ratio"],
                "total_voters": vote_radar.get("total_voters", 3),
                "min_votes": vote_radar.get("min_votes", 2),
                "disputed_notes": info["disputed_notes"],
            }
            if info["tier"] == "CONFLICT":
                meas["uncertain"] = True
    tab_json["vote_radar"] = {
        "voters": vote_radar.get("voters", []),
        "total_voters": vote_radar.get("total_voters", 3),
        "min_votes": vote_radar.get("min_votes", 2),
        "tier_counts": vote_radar.get("tier_counts", {}),
        "conflict_bars": vote_radar.get("conflict_bars", []),
        "top_conflict_bars": vote_radar.get("top_conflict_bars", []),
        "check_bars": vote_radar.get("check_bars", []),
        "trust_bars": vote_radar.get("trust_bars", []),
        "triage_commands": vote_radar.get("triage_commands", []),
    }

def main() -> int:
    parser = argparse.ArgumentParser(description="Basic Pitch ONNX + TorchCREPE guitar/bass transcriber -> draft.tab.json")
    parser.add_argument("audio", help="Path to isolated guitar.wav (or bass.wav / song audio)")
    parser.add_argument("-o", "--out", required=True, help="Output draft.tab.json path")
    parser.add_argument("--prep-json", help="Optional prep.json from audio_prep.py (auto-fills BPM, offset, key)")
    parser.add_argument("--bpm", type=float, help="Tempo in BPM (overrides prep-json)")
    parser.add_argument("--offset", type=float, help="First downbeat timestamp in seconds (overrides prep-json)")
    parser.add_argument("--beats-per-bar", type=int, default=4)
    parser.add_argument("--grid", type=int, default=16, choices=[8, 16], help="Quantization grid: 8 (8th) or 16 (16th, default)")
    parser.add_argument("--multi-grid", action="store_true",
                        help="Per-bar grid choice among 8th/16th/triplet/swing (default off: fixed straight grid)")
    parser.add_argument("--start", help="Optional slice start (sec or mm:ss)")
    parser.add_argument("--end", help="Optional slice end (sec or mm:ss)")
    parser.add_argument("--mix-other", help="Optional secondary stem (e.g. other.wav) to blend in")
    parser.add_argument("--mix-gain", type=float, default=0.45)
    parser.add_argument("--tuning", default="standard", help="Tuning name (standard, drop_d, eb_standard, bass_standard, etc.)")
    parser.add_argument("--detune-cents", type=float, default=None,
                        help="Source detune vs A440 in cents (e.g. 32 = 32c sharp, as reported by "
                             "audio_prep analyze [Detune]); resample-corrects the audio before "
                             "transcription and maps event times back to the original timeline. "
                             "Never auto-applied from prep.json; 0 suppresses the prep detune warning")
    parser.add_argument("--capo", type=int, default=0)
    parser.add_argument("--instrument", default="electric_clean")
    parser.add_argument("--track-name", default="Guitar (Auto Draft)")
    parser.add_argument("--title", default="")
    parser.add_argument("--artist", default="")
    parser.add_argument("--onset-th", type=float, default=0.50, help="Basic Pitch onset threshold (default: 0.50)")
    parser.add_argument("--frame-th", type=float, default=0.35, help="Basic Pitch frame threshold (default: 0.35)")
    parser.add_argument("--min-amp", type=float, default=0.22, help="Min note amplitude after Basic Pitch (default: 0.22)")
    parser.add_argument("--min-len-ms", type=float, default=75.0, help="Min note length in ms (default: 75)")
    parser.add_argument("--max-poly", type=int, default=4, help="Max simultaneous notes per beat slot (default: 4)")
    parser.add_argument("--prefer-pos", type=float, help="Target fret position bias for fretboard solver")
    parser.add_argument("--no-open", action="store_true", help="Disable open-string preference")
    parser.add_argument("--f0", action="store_true",
                        help="Run monophonic F0 tracker (SwiftF0 default) and fuse its notes into the draft")
    parser.add_argument("--f0-engine", default="auto", choices=["auto", "swiftf0", "crepe"],
                        help="F0 engine: auto = SwiftF0 if installed else TorchCREPE (default auto)")
    parser.add_argument("--crepe", action="store_true",
                        help="Legacy alias for --f0 (engine still chosen by --f0-engine)")
    parser.add_argument("--crepe-model", default="full", choices=["tiny", "full"],
                        help="TorchCREPE model size: tiny|full only (torchcrepe has no small/medium/large; "
                             "full is ~20x tiny on CPU, ~6x realtime — prefer tiny/swift-f0, full for solo segments)")
    parser.add_argument("--engine", default="basic-pitch",
                        choices=["basic-pitch", "harmonica", "muscriptor", "guitab", "external"],
                        help="Transcription backend, default basic-pitch. harmonica "
                             "(opt-in, strongest on the 2026-12-25 true-GT benchmark "
                             "with --channel both; --model-size medium|large) and "
                             "muscriptor/guitab/external are user-installed wrappers "
                             "via AI_GUITAR_TAB_<ENGINE>_CMD protocol v1; no bundled "
                             "weights/code, nothing is downloaded")
    parser.add_argument("--weights", help="External backend weights path (existence-checked at "
                                           "preflight and recorded in summary; never downloaded)")
    parser.add_argument("--model-size", help="External backend model size (harmonica: medium "
                                              "default | large, validated at preflight; other "
                                              "backends: recorded in summary only)")
    parser.add_argument("--vote", action="store_true",
                        help="2-of-3 vote fusion across basic-pitch + harmonica + external "
                             "wrappers (AI_GUITAR_TAB_HARMONICA_CMD and "
                             "AI_GUITAR_TAB_EXTERNAL_CMD must both be set; default off). "
                             "Only fusion with cross-song stable gain on the 2026-12-25 "
                             "benchmark; --engine is ignored for the vote sources")
    parser.add_argument("--backend-instrument",
                        help="Keep only this instrument from multi-instrument backend output "
                             "(default: guitar for muscriptor, no filter otherwise)")
    parser.add_argument("--external-timeout", type=float, default=1800.0,
                        help="External backend subprocess timeout seconds (default 1800)")
    parser.add_argument("--channel", default="mono",
                        choices=["mono", "left", "right", "mid", "side", "both", "auto"],
                        help="Stereo channel: both = transcribe L and R separately and merge/dedupe "
                             "(hard-panned dual guitars); auto = both when stereo separation is strong, else mono")
    parser.add_argument("--fusion-single-min-conf", type=float, default=0.35,
                        help="Min confidence for single-engine events to survive fusion (default 0.35; "
                             "0.55 deleted whole passages since Basic Pitch amp median is ~0.5)")
    parser.add_argument("--crepe-out", help="Optional JSON path for F0 lead contour report")
    parser.add_argument("--raw-events-out", help="Optional JSON path for raw cleaned note events")
    parser.add_argument("--vote-radar-out", help="Optional JSON path for per-bar vote disagreement radar (when --vote is enabled)")
    args = parser.parse_args()

    # Preflight external backends BEFORE loading audio / any separation
    # upstream: missing wrapper/weights must fail in seconds with licence
    # guidance, not after minutes of Demucs in the pipeline.
    backend_instrument = args.backend_instrument or (
        "guitar" if args.engine == "muscriptor" else None)
    model_size = args.model_size or (
        "medium" if args.engine == "harmonica" or args.vote else None)
    preflight_engines = (["harmonica", "external"] if args.vote
                         else [args.engine] if args.engine != "basic-pitch"
                         else [])
    for eng in preflight_engines:
        pf = eb.preflight(eng, weights_path=args.weights,
                          model_size=model_size if eng == "harmonica" else None)
        if not pf.ok:
            print(f"[transcribe] backend preflight failed ({eng}): "
                  f"{'; '.join(pf.problems)}\n{pf.guidance}", file=sys.stderr)
            return 2

    src = Path(args.audio)
    prep: dict[str, Any] = {}
    if args.prep_json and Path(args.prep_json).exists():
        prep = json.loads(Path(args.prep_json).read_text(encoding="utf-8"))

    bpm = args.bpm or prep.get("beat_grid", {}).get("bpm") or 120.0
    offset_global = args.offset if args.offset is not None else float(prep.get("beat_grid", {}).get("first_downbeat_sec", 0.0))
    key_str = prep.get("key", {}).get("best_key", "CMajor")

    start_sec = parse_timestamp(args.start)
    end_sec = parse_timestamp(args.end)

    sr = 22050
    # Clip-relative downbeat offset (needed before channel choice so
    # per-window stereo stats align to bars even for sliced audio).
    if start_sec is not None:
        bar_dur0 = (60.0 / float(bpm)) * args.beats_per_bar
        k0 = int(np.ceil((start_sec - offset_global - 0.05) / bar_dur0))
        rel_offset = max(0.0, (offset_global + k0 * bar_dur0) - start_sec)
    else:
        rel_offset = offset_global
    channel_mode = args.channel
    stereo = None
    stereo_windows: list[dict[str, Any]] = []
    if channel_mode == "mono":
        y, _ = load_mono(src, sr=sr, start=start_sec, end=end_sec)
        channel_signals = {"mono": y}
    else:
        stereo, _ = load_stereo(src, sr=sr, start=start_sec, end=end_sec)
        pan = stereo_pan_report(stereo, sr)
        if pan.get("channels") == 2:
            stereo_windows = stereo_window_report(
                stereo, sr, bpm=float(bpm), offset_sec=rel_offset,
                beats_per_bar=args.beats_per_bar)
            pan = {**pan, "windows4": stereo_windows}
        if channel_mode == "auto":
            # Per-window criterion: any stereo-strong 4-bar window runs
            # L/R passes; whole-song correlation dilutes short sections.
            channel_mode = auto_channel_from_stereo(pan)
        if channel_mode == "both":
            channel_signals = {"left": stereo[0].astype(np.float32),
                               "right": stereo[1].astype(np.float32)}
            y = (0.5 * (stereo[0] + stereo[1])).astype(np.float32)
        elif channel_mode == "mono":
            y = (0.5 * (stereo[0] + stereo[1])).astype(np.float32)
            channel_signals = {"mono": y}
        else:
            y = {"left": stereo[0], "right": stereo[1],
                 "mid": 0.5 * (stereo[0] + stereo[1]),
                 "side": 0.5 * (stereo[0] - stereo[1])}[channel_mode].astype(np.float32)
            channel_signals = {channel_mode: y}
    if args.mix_other:
        y2, _ = load_mono(Path(args.mix_other), sr=sr, start=start_sec, end=end_sec)

        def _blend(sig: np.ndarray) -> np.ndarray:
            m = min(len(sig), len(y2))
            out = sig[:m] + float(args.mix_gain) * y2[:m]
            peak = float(np.max(np.abs(out)) + 1e-9)
            return out * (0.95 / peak) if peak > 0.95 else out

        channel_signals = {k: _blend(v) for k, v in channel_signals.items()}
        y = _blend(y)

    # Detune: warn from prep.json, correct only on explicit opt-in.
    # Correction varispeeds the signal, so event times from every engine
    # are scaled back by time_scale below; bpm/offset/clip_dur stay in
    # the original timeline.
    detune_time_scale = 1.0
    if args.detune_cents is None:
        prep_det = prep.get("detune") or {}
        if prep_det.get("warning"):
            print(f"[transcribe] [!] DETUNE WARNING (from prep.json, not "
                  f"auto-applied): {prep_det['warning']}", file=sys.stderr)
    elif args.detune_cents != 0:
        channel_signals = {
            k: apply_detune_correction(v, sr, args.detune_cents)[0]
            for k, v in channel_signals.items()}
        y, detune_time_scale = apply_detune_correction(y, sr, args.detune_cents)
        print(f"[transcribe] detune correction {args.detune_cents:+.0f}c applied "
              f"(resample; event times x{detune_time_scale:.5f} back to "
              "original timeline)", file=sys.stderr)

    clip_dur = len(y) / sr * detune_time_scale

    # Frequency bounds derived from tuning
    open_pitches = resolve_tuning(args.tuning, capo=args.capo)
    min_midi = min(open_pitches) - 1
    max_midi = max(open_pitches) + 22
    min_freq = float(librosa.midi_to_hz(min_midi))
    max_freq = float(librosa.midi_to_hz(max_midi))

    def transcribe_signal(sig: np.ndarray,
                          engine: str | None = None) -> list[dict[str, Any]]:
        engine = engine or args.engine
        with tempfile.TemporaryDirectory(prefix="gtab_bp_") as tmp:
            wav_tmp = Path(tmp) / "input.wav"
            sf.write(str(wav_tmp), sig, sr, subtype="PCM_16")
            if engine == "basic-pitch":
                raw = run_basic_pitch_onnx(
                    wav_tmp,
                    onset_threshold=args.onset_th,
                    frame_threshold=args.frame_th,
                    min_note_len_ms=args.min_len_ms,
                    min_freq=min_freq,
                    max_freq=max_freq,
                )
            else:
                raw = run_external_transcriber(
                    wav_tmp, engine, weights_path=args.weights,
                    instrument_filter=backend_instrument,
                    timeout_sec=args.external_timeout)
        if detune_time_scale != 1.0:
            for e in raw:
                e["start"] = float(e["start"]) * detune_time_scale
                e["end"] = float(e["end"]) * detune_time_scale
                if "dur" in e:
                    e["dur"] = max(0.02, e["end"] - e["start"])
        events = suppress_overtone_ghosts(raw, min_amp=args.min_amp)
        for e in events:
            e.setdefault("confidence", round(float(e.get("amp", 0.7)), 3))
            e.setdefault("sources", [engine])
        return events

    def transcribe_engine(engine: str) -> list[dict[str, Any]]:
        """One engine over all channel signals; L-union-R when both."""
        per = {name: transcribe_signal(sig, engine)
               for name, sig in channel_signals.items()}
        if channel_mode == "both":
            return merge_channel_events(per["left"], per["right"])
        return next(iter(per.values()))

    dual_gate = None
    vote_details = None
    if args.vote:
        # 2-of-3 vote: basic-pitch + harmonica + external (benchmark
        # 2026-12-25; union/intersection generally lost). Each source
        # already includes the L-union-R merge when --channel both.
        vote_sources = {eng: transcribe_engine(eng)
                        for eng in ("basic-pitch", "harmonica", "external")}
        raw_events = [e for evs in vote_sources.values() for e in evs]
        vote_details = eb.vote_events_detailed(vote_sources, min_votes=2)
        cleaned = list(vote_details["accepted"])
        print(f"[transcribe] vote 2-of-3: "
              + ", ".join(f"{k}={len(v)}" for k, v in vote_sources.items())
              + f" -> {len(cleaned)} accepted, {len(vote_details['disputed'])} disputed",
              file=sys.stderr)
    else:
        per_channel = {name: transcribe_signal(sig)
                       for name, sig in channel_signals.items()}
        raw_events = [e for evs in per_channel.values() for e in evs]
        if channel_mode == "both":
            cleaned = merge_channel_events(per_channel["left"],
                                           per_channel["right"])
            dual_gate = dual_guitar_gate(
                per_channel["left"], per_channel["right"],
                bpm=float(bpm), offset_sec=rel_offset,
                beats_per_bar=args.beats_per_bar,
                stereo_windows=stereo_windows)
        else:
            cleaned = next(iter(per_channel.values()))

    crepe_rep = None
    if args.crepe or args.f0:
        crepe_rep = analyze_lead_f0(
            y, sr=sr, fmin=min_freq, fmax=max_freq,
            engine=args.f0_engine, crepe_model=args.crepe_model)
        f0_name = crepe_rep.get("engine", "crepe")
        if detune_time_scale != 1.0:
            for n in crepe_rep["notes"]:
                n["start"] = round(float(n["start"]) * detune_time_scale, 3)
                n["end"] = round(float(n["end"]) * detune_time_scale, 3)
        f0_events = [{
            "start": n["start"], "end": n["end"], "dur": max(0.02, n["end"] - n["start"]),
            "pitch": n["pitch"], "amp": n["conf"], "confidence": n["conf"],
            "bend_semis": n.get("bend_semis", 0.0),
        } for n in crepe_rep["notes"]]
        cleaned = fuse_engine_events(
            {args.engine: cleaned, f0_name: f0_events},
            weights={args.engine: 1.0, f0_name: 0.8},
            single_source_min_conf=args.fusion_single_min_conf,
        )

    if args.raw_events_out:
        rp = Path(args.raw_events_out)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")

    bass_guardrail = None
    if "bass" in args.tuning:
        bar_dur_g = (60.0 / float(bpm)) * args.beats_per_bar
        n_bars_g = max(1, int(np.ceil(
            max(0.0, clip_dur - rel_offset) / bar_dur_g)))
        bass_guardrail = bass_draft_guardrail(cleaned, n_bars_g)
        for w_ in bass_guardrail["warnings"]:
            print(f"[bass] WARNING: {w_}", file=sys.stderr)
        before = len(cleaned)
        cleaned = fold_bass_octaves(cleaned)
        n_folded = sum(1 for e in cleaned if "folded_from" in e)
        if n_folded:
            print(f"[bass] folded {n_folded}/{before} octave outliers "
                  "toward median register", file=sys.stderr)

    title = args.title or src.stem
    tab_json = quantize_events_to_tab_json(
        cleaned,
        bpm=float(bpm),
        offset_sec=rel_offset,
        total_duration_sec=clip_dur,
        beats_per_bar=args.beats_per_bar,
        grid_subdiv=args.grid // 4,
        tuning=args.tuning,
        capo=args.capo,
        instrument=args.instrument,
        track_name=args.track_name,
        title=title,
        artist=args.artist,
        key_str=key_str,
        max_polyphony=args.max_poly,
        prefer_pos=args.prefer_pos,
        prefer_open=not args.no_open,
        multi_grid=args.multi_grid,
    )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    vote_radar = None
    vote_radar_path = None
    if vote_details is not None:
        vote_radar = build_vote_radar(
            vote_details["accepted"],
            vote_details["disputed"],
            bpm=float(bpm),
            offset_sec=rel_offset,
            n_bars=len(tab_json["tracks"][0]["measures"]),
            beats_per_bar=args.beats_per_bar,
            total_voters=vote_details["total_voters"],
            min_votes=vote_details["min_votes"],
            voters=vote_details["voters"],
            audio_path=str(src),
            bar1_offset_global=offset_global,
            clip_start_sec=float(start_sec or 0.0),
        )
        attach_vote_radar_to_tab_json(tab_json, vote_radar)
        tc = vote_radar["tier_counts"]
        print(
            f"[vote-radar] TRUST={tc['TRUST']} CHECK={tc['CHECK']} "
            f"CONFLICT={tc['CONFLICT']} EMPTY={tc['EMPTY']}"
            + (f" | top_conflict={vote_radar['top_conflict_bars'][:8]}"
               if vote_radar["top_conflict_bars"] else ""),
            file=sys.stderr,
        )
        if args.vote_radar_out:
            vote_radar_path = Path(args.vote_radar_out)
            vote_radar_path.parent.mkdir(parents=True, exist_ok=True)
            vote_radar_path.write_text(
                json.dumps(vote_radar, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    out_p.write_text(json.dumps(tab_json, ensure_ascii=False, indent=2), encoding="utf-8")

    summary: dict[str, Any] = {
        "out_tab_json": str(out_p),
        "bpm": round(float(bpm), 2),
        "clip_offset_sec": round(rel_offset, 3),
        "raw_notes": len(raw_events),
        "cleaned_notes": len(cleaned),
        "bars_generated": len(tab_json["tracks"][0]["measures"]),
        "channel_mode": channel_mode,
        "engine": args.engine,
    }
    if args.vote:
        summary["vote"] = {"sources": ["basic-pitch", "harmonica",
                                       "external"],
                           "min_votes": 2, "model_size": model_size}
    if vote_radar is not None:
        summary["vote_radar"] = {
            "tier_counts": vote_radar["tier_counts"],
            "conflict_bars": vote_radar["conflict_bars"],
            "top_conflict_bars": vote_radar["top_conflict_bars"],
            "check_bars": vote_radar["check_bars"],
            "trust_bars": vote_radar["trust_bars"],
            "triage_commands": vote_radar["triage_commands"],
            **({"radar_json": str(vote_radar_path)} if vote_radar_path else {}),
        }
    if args.engine != "basic-pitch":
        summary["backend"] = {"protocol": eb.PROTOCOL_VERSION,
                              "weights": args.weights,
                              "model_size": model_size,
                              "instrument_filter": backend_instrument}
    if args.detune_cents:
        summary["detune_cents_corrected"] = args.detune_cents
    if dual_gate is not None:
        summary["dual_guitar_gate"] = dual_gate
    if bass_guardrail is not None:
        summary["bass_guardrail"] = bass_guardrail

    if crepe_rep is not None:
        crepe_path = Path(args.crepe_out) if args.crepe_out else out_p.with_suffix(".crepe.json")
        crepe_path.write_text(json.dumps(crepe_rep, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["crepe_json"] = str(crepe_path)
        summary["crepe_notes"] = crepe_rep["note_count"]
        summary["crepe_device"] = crepe_rep["device"]
        summary["crepe_model"] = crepe_rep["model"]
        summary["f0_engine"] = crepe_rep.get("engine", "crepe")
        summary["fused_notes"] = len(cleaned)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
