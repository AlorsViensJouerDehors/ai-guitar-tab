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

from audio_prep import load_mono, load_stereo, parse_timestamp
from fretboard_solver import resolve_tuning, solve_fingering
from gp_tool import QUARTER_TICKS, decompose_ticks_to_durations, duration_ticks

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def midi_to_name(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{(m // 12) - 1}"


def run_basic_pitch_onnx(
    wav_path: Path,
    onset_threshold: float = 0.50,
    frame_threshold: float = 0.35,
    min_note_len_ms: float = 75.0,
    min_freq: float = 75.0,
    max_freq: float = 1400.0,
) -> list[dict[str, Any]]:
    """Run Spotify Basic Pitch ONNX model and return clean note event dicts."""
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import Model, predict

    model = Model(ICASSP_2022_MODEL_PATH)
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


def analyze_lead_with_torchcrepe(
    audio_mono: np.ndarray,
    sr: int,
    fmin: float = 80.0,
    fmax: float = 1200.0,
    hop_ms: float = 20.0,
    model: str = "full",
) -> dict[str, Any]:
    """Run CUDA TorchCREPE monophonic pitch tracker for high-precision solo / melody / bend inspection."""
    import torch
    import torchcrepe

    device = "cuda" if torch.cuda.is_available() else "cpu"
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
        batch_size=1024,
        device=device,
        return_periodicity=True,
    )
    f0 = pitch.squeeze(0).cpu().numpy()
    conf = periodicity.squeeze(0).cpu().numpy()
    times = np.arange(len(f0)) * (hop_length / target_sr)

    # Segment voiced regions into discrete monophonic pitch notes with bend detection
    midi_cont = np.where(conf > 0.45, 69.0 + 12.0 * np.log2(np.maximum(f0, 1.0) / 440.0), np.nan)
    notes: list[dict[str, Any]] = []
    in_seg = False
    seg_start = 0
    for i in range(len(midi_cont)):
        val = midi_cont[i]
        if not np.isnan(val):
            if not in_seg:
                in_seg = True
                seg_start = i
            else:
                prev_med = float(np.nanmedian(midi_cont[seg_start:i]))
                if abs(val - prev_med) > 0.65:
                    # Pitch change -> close previous segment if >= 60ms
                    if (times[i] - times[seg_start]) >= 0.06:
                        seg_vals = midi_cont[seg_start:i]
                        base_m = int(round(float(np.nanmedian(seg_vals[: max(2, len(seg_vals) // 3)]))))
                        peak_dev = float(np.nanmax(seg_vals) - base_m)
                        notes.append({
                            "start": round(float(times[seg_start]), 3),
                            "end": round(float(times[i]), 3),
                            "pitch": base_m,
                            "note": midi_to_name(base_m),
                            "bend_semis": round(peak_dev, 2) if peak_dev >= 0.65 else 0.0,
                            "conf": round(float(np.mean(conf[seg_start:i])), 2),
                        })
                    seg_start = i
        else:
            if in_seg:
                if (times[i] - times[seg_start]) >= 0.06:
                    seg_vals = midi_cont[seg_start:i]
                    base_m = int(round(float(np.nanmedian(seg_vals[: max(2, len(seg_vals) // 3)]))))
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

    return {"device": device, "model": model, "note_count": len(notes), "notes": notes}



def fuse_engine_events(
    sources: dict[str, list[dict[str, Any]]],
    weights: dict[str, float] | None = None,
    single_source_min_conf: float = 0.55,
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
        conf = sum(c["_conf"] * c["_w"] for c in cl) / max(wsum, 1e-9)
        if len(srcs) >= 2:
            conf = min(1.0, conf + 0.18 * (len(srcs) - 1))
        elif conf < single_source_min_conf:
            continue
        base = max(cl, key=lambda c: c["_w"] * c["_conf"])
        merged = {k: v for k, v in base.items() if not k.startswith("_")}
        merged["start"] = float(np.average([c["start"] for c in cl], weights=[c["_w"] for c in cl]))
        merged["end"] = float(max(c["end"] for c in cl))
        merged["dur"] = max(0.02, merged["end"] - merged["start"])
        merged["amp"] = float(max(c.get("amp", c["_conf"]) for c in cl))
        merged["confidence"] = round(float(conf), 3)
        merged["sources"] = srcs
        out.append(merged)
    out.sort(key=lambda x: (x["start"], x["pitch"]))
    return out


def run_external_transcriber(wav_path: Path, engine: str) -> list[dict[str, Any]]:
    """Optional external transcription backend interface.

    - engine='muscriptor': uses a user-installed `muscriptor` package if
      present. Weights are NOT bundled (CC BY-NC); users download them
      themselves. Raises with guidance when unavailable.
    - engine='external': runs AI_GUITAR_TAB_TRANSCRIBER_CMD template with
      {input} {output}; the command must write events JSON
      [{start,end,pitch,amp}, ...]. No third-party (e.g. GPL) code is
      vendored or imported by this project.
    """
    if engine == "muscriptor":
        try:
            import muscriptor  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "MuScriptor backend not installed. Install it yourself and download "
                "its weights (CC BY-NC, non-commercial) from Hugging Face, or use "
                "--engine basic-pitch / external. This project bundles no weights."
            ) from exc
        raise RuntimeError(
            "muscriptor package found but its API varies by version; wrap it via "
            "--engine external with AI_GUITAR_TAB_TRANSCRIBER_CMD instead."
        )
    import shlex
    import subprocess as _sp
    tmpl = os.environ.get("AI_GUITAR_TAB_TRANSCRIBER_CMD")
    if not tmpl:
        raise RuntimeError("engine=external requires AI_GUITAR_TAB_TRANSCRIBER_CMD template with {input} {output}")
    with tempfile.TemporaryDirectory(prefix="gtab_ext_") as tmp:
        out_json = Path(tmp) / "events.json"
        cmd = tmpl.format(input=shlex.quote(str(wav_path)), output=shlex.quote(str(out_json)))
        _sp.check_call(cmd, shell=True)
        events = json.loads(out_json.read_text(encoding="utf-8"))
    for e in events:
        e.setdefault("dur", max(0.02, float(e["end"]) - float(e["start"])))
        e.setdefault("amp", float(e.get("confidence", 0.7)))
        e.setdefault("bend_semis", 0.0)
    return events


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
) -> dict[str, Any]:
    """Quantize continuous-time note events to exact bar/beat grid and solve fretboard fingerings."""
    beat_dur = 60.0 / bpm
    slot_dur = beat_dur / grid_subdiv
    slots_per_bar = beats_per_bar * grid_subdiv
    ticks_per_slot = QUARTER_TICKS // grid_subdiv

    # Filter events within [offset_sec - 0.5*slot_dur, total_duration_sec]
    n_bars = max(1, int(np.ceil((total_duration_sec - offset_sec) / (beat_dur * beats_per_bar))))
    total_slots = n_bars * slots_per_bar

    # Bucket notes into quantized onset slots
    slot_buckets: dict[int, list[dict[str, Any]]] = {}
    for ev in events:
        rel_t = ev["start"] - offset_sec
        if rel_t < -0.5 * slot_dur:
            continue
        slot_idx = int(round(rel_t / slot_dur))
        if 0 <= slot_idx < total_slots:
            slot_buckets.setdefault(slot_idx, []).append(ev)

    # Deduplicate same pitch inside same slot and cap polyphony by amplitude
    slot_events: list[dict[str, Any]] = []
    slot_indices_ordered: list[int] = sorted(slot_buckets.keys())
    clean_buckets: dict[int, list[dict[str, Any]]] = {}
    for si in slot_indices_ordered:
        by_pitch: dict[int, dict[str, Any]] = {}
        for ev in slot_buckets[si]:
            p = ev["pitch"]
            if p not in by_pitch or ev["amp"] > by_pitch[p]["amp"]:
                by_pitch[p] = ev
        chosen = sorted(by_pitch.values(), key=lambda x: x["amp"], reverse=True)[:max_polyphony]
        chosen.sort(key=lambda x: x["pitch"])
        clean_buckets[si] = chosen
        slot_events.append({
            "pitches": [c["pitch"] for c in chosen],
            "beat_pos": si / float(grid_subdiv),
        })

    # Solve playable string/fret fingerings across the whole timeline in one Viterbi pass!
    solved_sf = solve_fingering(
        slot_events,
        tuning=tuning,
        capo=capo,
        prefer_pos=prefer_pos,
        prefer_open=prefer_open,
    )
    open_pitches = resolve_tuning(tuning, capo=capo)
    slot_to_sf: dict[int, list[tuple[int, int]]] = dict(zip(slot_indices_ordered, solved_sf))

    # Build bar-by-bar GP5 beats using exact duration decomposition
    measures: list[dict[str, Any]] = []
    for bar_idx in range(n_bars):
        bar_slot_start = bar_idx * slots_per_bar
        bar_slot_end = bar_slot_start + slots_per_bar
        active_in_bar = [s for s in slot_indices_ordered if bar_slot_start <= s < bar_slot_end]

        beats: list[dict[str, Any]] = []
        cursor = bar_slot_start

        for idx_in_bar, s_pos in enumerate(active_in_bar):
            # Leading rest if cursor < s_pos
            if s_pos > cursor:
                gap_ticks = (s_pos - cursor) * ticks_per_slot
                for d_val, d_dot, d_ent, d_tim in decompose_ticks_to_durations(gap_ticks):
                    d_str = f"{d_val}{'.' if d_dot else ''}"
                    beats.append({"d": d_str})
                cursor = s_pos

            # Determine note span until next onset in bar or end of bar, bounded by audio note duration
            next_bound = active_in_bar[idx_in_bar + 1] if (idx_in_bar + 1 < len(active_in_bar)) else bar_slot_end
            evs_here = clean_buckets[s_pos]
            max_dur_slots = max(1, int(round(max(e["dur"] for e in evs_here) / slot_dur)))
            span_slots = min(next_bound - s_pos, max(1, max_dur_slots))
            span_ticks = span_slots * ticks_per_slot

            dur_parts = decompose_ticks_to_durations(span_ticks)
            if not dur_parts:
                continue

            sf_list = slot_to_sf.get(s_pos, [])
            # Map pitch -> bend / velocity metadata
            pitch_meta = {e["pitch"]: e for e in evs_here}
            notes_payload = []
            avg_amp = float(np.mean([e["amp"] for e in evs_here])) if evs_here else 0.7
            vel = int(np.clip(round(65 + avg_amp * 55), 55, 118))

            for st_num, fret in sf_list:
                p = open_pitches[st_num - 1] + fret
                meta = pitch_meta.get(p, {})
                flags = []
                bend_s = float(meta.get("bend_semis", 0.0))
                if bend_s >= 1.6:
                    flags.append("b1")
                elif bend_s >= 0.75:
                    flags.append("b0.5")
                if flags:
                    notes_payload.append([st_num, fret, ",".join(flags)])
                else:
                    notes_payload.append([st_num, fret])

            # First part gets the attack; subsequent decomposed parts get tied notes!
            for p_i, (d_val, d_dot, d_ent, d_tim) in enumerate(dur_parts):
                d_str = f"{d_val}{'.' if d_dot else ''}"
                if p_i == 0:
                    b_obj: dict[str, Any] = {"d": d_str, "n": notes_payload, "v": vel}
                else:
                    tied_notes = [[n[0], n[1], "t"] for n in notes_payload]
                    b_obj = {"d": d_str, "n": tied_notes, "v": vel}
                beats.append(b_obj)

            cursor = s_pos + span_slots

        # Trailing rest to fill bar
        if cursor < bar_slot_end:
            rem_ticks = (bar_slot_end - cursor) * ticks_per_slot
            for d_val, d_dot, d_ent, d_tim in decompose_ticks_to_durations(rem_ticks):
                d_str = f"{d_val}{'.' if d_dot else ''}"
                beats.append({"d": d_str})

        bar_confs = [float(e.get("confidence", e.get("amp", 0.7)))
                     for s_ in active_in_bar for e in clean_buckets[s_]]
        measure_obj: dict[str, Any] = {"beats": beats}
        if bar_confs:
            measure_obj["confidence"] = round(float(np.mean(bar_confs)), 3)
            if measure_obj["confidence"] < 0.55:
                measure_obj["uncertain"] = True
        measures.append(measure_obj)

    return {
        "title": title,
        "artist": artist,
        "tempo": int(round(bpm)),
        "time_signature": f"{beats_per_bar}/4",
        "key": key_str,
        "notes": f"Auto-transcribed draft (BPM={bpm:.2f}, offset={offset_sec:.3f}s, grid=1/{grid_subdiv*4}). Review & refine before final export.",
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Basic Pitch ONNX + TorchCREPE guitar/bass transcriber -> draft.tab.json")
    parser.add_argument("audio", help="Path to isolated guitar.wav (or bass.wav / song audio)")
    parser.add_argument("-o", "--out", required=True, help="Output draft.tab.json path")
    parser.add_argument("--prep-json", help="Optional prep.json from audio_prep.py (auto-fills BPM, offset, key)")
    parser.add_argument("--bpm", type=float, help="Tempo in BPM (overrides prep-json)")
    parser.add_argument("--offset", type=float, help="First downbeat timestamp in seconds (overrides prep-json)")
    parser.add_argument("--beats-per-bar", type=int, default=4)
    parser.add_argument("--grid", type=int, default=16, choices=[8, 16], help="Quantization grid: 8 (8th) or 16 (16th, default)")
    parser.add_argument("--start", help="Optional slice start (sec or mm:ss)")
    parser.add_argument("--end", help="Optional slice end (sec or mm:ss)")
    parser.add_argument("--mix-other", help="Optional secondary stem (e.g. other.wav) to blend in")
    parser.add_argument("--mix-gain", type=float, default=0.45)
    parser.add_argument("--tuning", default="standard", help="Tuning name (standard, drop_d, eb_standard, bass_standard, etc.)")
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
    parser.add_argument("--crepe", action="store_true", help="Run TorchCREPE and fuse its notes into the draft (confidence fusion)")
    parser.add_argument("--crepe-model", default="full", choices=["tiny", "small", "medium", "large", "full"],
                        help="TorchCREPE model size (default full; tiny is fastest/lowest accuracy)")
    parser.add_argument("--engine", default="basic-pitch", choices=["basic-pitch", "muscriptor", "external"],
                        help="Transcription backend (muscriptor/external are user-installed, no bundled weights/code)")
    parser.add_argument("--channel", default="mono", choices=["mono", "left", "right", "mid", "side"],
                        help="Stereo channel selection for hard-panned dual guitars")
    parser.add_argument("--fusion-single-min-conf", type=float, default=0.55,
                        help="Min confidence for single-engine events to survive fusion")
    parser.add_argument("--crepe-out", help="Optional JSON path for TorchCREPE lead contour report")
    parser.add_argument("--raw-events-out", help="Optional JSON path for raw cleaned note events")
    args = parser.parse_args()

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
    if args.channel == "mono":
        y, _ = load_mono(src, sr=sr, start=start_sec, end=end_sec)
    else:
        stereo, _ = load_stereo(src, sr=sr, start=start_sec, end=end_sec)
        y = {"left": stereo[0], "right": stereo[1],
             "mid": 0.5 * (stereo[0] + stereo[1]),
             "side": 0.5 * (stereo[0] - stereo[1])}[args.channel].astype(np.float32)
    if args.mix_other:
        y2, _ = load_mono(Path(args.mix_other), sr=sr, start=start_sec, end=end_sec)
        m = min(len(y), len(y2))
        y = y[:m] + float(args.mix_gain) * y2[:m]
        peak = float(np.max(np.abs(y)) + 1e-9)
        if peak > 0.95:
            y = y * (0.95 / peak)

    clip_dur = len(y) / sr
    # If sliced from start_sec, adjust offset relative to clip start (nearest downbeat >= start_sec)
    if start_sec is not None:
        bar_dur = (60.0 / bpm) * args.beats_per_bar
        k = int(np.ceil((start_sec - offset_global - 0.05) / bar_dur))
        rel_offset = max(0.0, (offset_global + k * bar_dur) - start_sec)
    else:
        rel_offset = offset_global

    # Frequency bounds derived from tuning
    open_pitches = resolve_tuning(args.tuning, capo=args.capo)
    min_midi = min(open_pitches) - 1
    max_midi = max(open_pitches) + 22
    min_freq = float(librosa.midi_to_hz(min_midi))
    max_freq = float(librosa.midi_to_hz(max_midi))

    with tempfile.TemporaryDirectory(prefix="gtab_bp_") as tmp:
        wav_tmp = Path(tmp) / "input.wav"
        sf.write(str(wav_tmp), y, sr, subtype="PCM_16")
        if args.engine == "basic-pitch":
            raw_events = run_basic_pitch_onnx(
                wav_tmp,
                onset_threshold=args.onset_th,
                frame_threshold=args.frame_th,
                min_note_len_ms=args.min_len_ms,
                min_freq=min_freq,
                max_freq=max_freq,
            )
        else:
            raw_events = run_external_transcriber(wav_tmp, args.engine)

    cleaned = suppress_overtone_ghosts(raw_events, min_amp=args.min_amp)
    for e in cleaned:
        e.setdefault("confidence", round(float(e.get("amp", 0.7)), 3))
        e.setdefault("sources", [args.engine])

    crepe_rep = None
    if args.crepe:
        crepe_rep = analyze_lead_with_torchcrepe(
            y, sr=sr, fmin=min_freq, fmax=max_freq, model=args.crepe_model)
        crepe_events = [{
            "start": n["start"], "end": n["end"], "dur": max(0.02, n["end"] - n["start"]),
            "pitch": n["pitch"], "amp": n["conf"], "confidence": n["conf"],
            "bend_semis": n.get("bend_semis", 0.0),
        } for n in crepe_rep["notes"]]
        cleaned = fuse_engine_events(
            {args.engine: cleaned, "crepe": crepe_events},
            weights={args.engine: 1.0, "crepe": 0.8},
            single_source_min_conf=args.fusion_single_min_conf,
        )

    if args.raw_events_out:
        rp = Path(args.raw_events_out)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")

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
    )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(tab_json, ensure_ascii=False, indent=2), encoding="utf-8")

    summary: dict[str, Any] = {
        "out_tab_json": str(out_p),
        "bpm": round(float(bpm), 2),
        "clip_offset_sec": round(rel_offset, 3),
        "raw_notes": len(raw_events),
        "cleaned_notes": len(cleaned),
        "bars_generated": len(tab_json["tracks"][0]["measures"]),
    }

    if crepe_rep is not None:
        crepe_path = Path(args.crepe_out) if args.crepe_out else out_p.with_suffix(".crepe.json")
        crepe_path.write_text(json.dumps(crepe_rep, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["crepe_json"] = str(crepe_path)
        summary["crepe_notes"] = crepe_rep["note_count"]
        summary["crepe_device"] = crepe_rep["device"]
        summary["crepe_model"] = crepe_rep["model"]
        summary["fused_notes"] = len(cleaned)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
