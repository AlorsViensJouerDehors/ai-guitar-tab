#!/usr/bin/env python3
"""
End-to-End Guitar Pro Transcription Draft & Verification Pipeline for ai-guitar-tab.

Orchestrates:
  1. audio_prep.py       (Demucs stem cache -> BPM/Downbeat/Key/4-bar phrase map)
  2. transcribe_notes.py (Basic Pitch ONNX + optional TorchCREPE -> draft.tab.json)
  3. gp_tool.py build    (compile draft.tab.json -> draft.gp5 with validation)
  4. gp_tool.py verify   (Synth render + Chroma/48-bin Octave-CQT scoring + Stereo L/R A/B preview)
  5. gp_tool.py ascii    (show first 8 bars ASCII tab for immediate review)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(SCRIPT_DIR))
from audio_prep import TAB_CACHE_ROOT, auto_channel_from_stereo, safe_slug
import external_backend as eb


def run_step(cmd: list[str], label: str) -> str:
    print(f"\n>>> [{label}]", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.stdout:
        print(res.stdout.strip())
    if res.returncode != 0:
        if res.stderr:
            print(res.stderr.strip(), file=sys.stderr)
        raise RuntimeError(f"Step '{label}' failed (exit {res.returncode})")
    return res.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description="One-command Guitar Pro draft transcription & verification pipeline")
    parser.add_argument("audio", help="Path to source song (.flac, .mp3, .wav)")
    parser.add_argument("--out-dir", help="Working output directory (default: .cache/tabs/<song>)")
    parser.add_argument("--bpm", type=float, help="Override BPM (if auto BPM is half/double time)")
    parser.add_argument("--beats-per-bar", type=int, default=4)
    parser.add_argument("--tuning", default="standard")
    parser.add_argument("--capo", type=int, default=0)
    parser.add_argument("--detune-cents", type=float, default=None,
                        help="Source detune vs A440 in cents (see analyze [Detune] report); "
                             "passed to transcription for resample correction. Never auto-applied")
    parser.add_argument("--instrument", default="electric_clean")
    parser.add_argument("--grid", type=int, default=16, choices=[8, 16])
    parser.add_argument("--multi-grid", action="store_true",
                        help="Per-bar triplet/swing-aware quantization grid choice")
    parser.add_argument("--prefer-pos", type=float, help="Target fret position bias (e.g. 5 or 7)")
    parser.add_argument("--mix-other-gain", type=float, default=0.0, help="Blend other.wav into guitar.wav (e.g. 0.4) if lead guitar leaked")
    parser.add_argument("--onset-th", type=float, default=0.50)
    parser.add_argument("--frame-th", type=float, default=0.35)
    parser.add_argument("--min-amp", type=float, default=0.22)
    parser.add_argument("--max-poly", type=int, default=4)
    parser.add_argument("--f0", action="store_true", help="Run monophonic F0 tracker (SwiftF0 default) and fuse into draft")
    parser.add_argument("--f0-engine", default="auto", choices=["auto", "swiftf0", "crepe"])
    parser.add_argument("--crepe", action="store_true", help="Legacy alias for --f0")
    parser.add_argument("--crepe-model", default="full", choices=["tiny", "full"])
    parser.add_argument("--engine", default="basic-pitch",
                        choices=["basic-pitch", "harmonica", "muscriptor", "guitab", "external"],
                        help="Transcription backend, default basic-pitch; harmonica "
                             "(opt-in; --model-size medium|large, pair with "
                             "--channel both) and muscriptor/guitab/external are "
                             "user wrappers (AI_GUITAR_TAB_<ENGINE>_CMD protocol "
                             "v1), no bundled/downloaded weights")
    parser.add_argument("--vote", action="store_true",
                        help="2-of-3 vote fusion basic-pitch+harmonica+external "
                             "(default off; needs AI_GUITAR_TAB_HARMONICA_CMD and "
                             "AI_GUITAR_TAB_EXTERNAL_CMD)")
    parser.add_argument("--weights", help="External backend weights path (preflight-checked, never downloaded)")
    parser.add_argument("--model-size", help="External backend model size (harmonica: medium default | large)")
    parser.add_argument("--backend-instrument", help="Instrument filter for multi-instrument backends")
    parser.add_argument("--backend", default="auto",
                        choices=["auto", "roformer-cascade", "demucs", "external"],
                        help="Separation backend passed to audio_prep analyze (default: auto -> roformer-cascade on CUDA with audio-separator, else demucs)")
    parser.add_argument("--beat-backend", default="librosa", choices=["librosa", "beat-this", "auto"],
                        help="Beat tracker passed to audio_prep analyze: librosa (default), "
                             "beat-this (optional MIT package, user-installed, weights "
                             "not bundled), or auto (librosa primary + Beat This! "
                             "cross-check alarm)")
    parser.add_argument("--beat-checkpoint", default="small0",
                        help="Beat This! checkpoint name or local .ckpt path")
    parser.add_argument("--beat-device", default="cpu", help="Beat This! device (cpu/cuda)")
    parser.add_argument("--beat-strict", action="store_true",
                        help="Explicit beat-this failure exits non-zero instead of librosa fallback (auto cross-check failure is recorded, never fatal)")
    parser.add_argument("--channel", default="auto",
                        choices=["mono", "left", "right", "mid", "side", "both", "auto"],
                        help="auto (default): transcribe L+R separately and merge when the guitar stem "
                             "shows strong stereo separation (hard-panned dual guitars), else mono")
    parser.add_argument("--dynamic-beats", action="store_true",
                        help="Verify with tracked beat_times (piecewise-linear alignment)")
    parser.add_argument("--verify-bars", default="1-16", help="Bar range for A/B preview & verification (default: 1-16)")
    parser.add_argument("--ascii-bars", default="1-8", help="Bar range to print as ASCII preview (default: 1-8)")
    parser.add_argument("--bass", action="store_true", help="Also auto-transcribe bass.wav as a second draft")
    parser.add_argument("--shifts", type=int, default=1, help="Demucs shifts (part of separation cache key)")
    parser.add_argument("--overlap", type=float, default=0.25, help="Demucs overlap (part of separation cache key)")
    args = parser.parse_args()

    # Preflight optional backends BEFORE separation: a missing wrapper or
    # typo'd checkpoint must fail in seconds, not after a Demucs run.
    preflight_engines = (["harmonica", "external"] if args.vote
                         else [args.engine] if args.engine != "basic-pitch"
                         else [])
    for eng in preflight_engines:
        pf = eb.preflight(
            eng, weights_path=args.weights,
            model_size=(args.model_size or "medium")
            if eng == "harmonica" else None)
        if not pf.ok:
            print(f"[pipeline] backend preflight failed ({eng}): "
                  f"{'; '.join(pf.problems)}\n{pf.guidance}", file=sys.stderr)
            return 2
    if args.beat_backend != "librosa":
        problem = eb.validate_beat_checkpoint(args.beat_checkpoint)
        if problem:
            print(f"[pipeline] beat preflight failed: {problem}\n"
                  f"{eb.BACKENDS['beat-this'].guidance}", file=sys.stderr)
            return 2

    audio_path = Path(args.audio).resolve()
    out_dir = Path(args.out_dir) if args.out_dir else (TAB_CACHE_ROOT / safe_slug(audio_path.stem))
    out_dir.mkdir(parents=True, exist_ok=True)

    py = sys.executable
    prep_json = out_dir / "prep.json"
    draft_json = out_dir / "draft_guitar.tab.json"
    draft_gp5 = out_dir / "draft_guitar.gp5"
    ab_wav = out_dir / "verify_ab_guitar.wav"
    vote_radar_json = out_dir / "vote_radar.json"

    # 1. Audio prep (separation + beat/key/structure)
    prep_cmd = [py, str(SCRIPT_DIR / "audio_prep.py"), "analyze", str(audio_path), "--beats-per-bar", str(args.beats_per_bar),
                "--shifts", str(args.shifts), "--overlap", str(args.overlap),
                "--backend", args.backend,
                "--beat-backend", args.beat_backend,
                "--beat-checkpoint", args.beat_checkpoint,
                "--beat-device", args.beat_device,
                *(["--beat-strict"] if args.beat_strict else []),
                "-o", str(prep_json)]
    if args.bpm:
        prep_cmd += ["--bpm", str(args.bpm)]
    run_step(prep_cmd, "1/5 Audio Prep (Demucs Cache + Beat Grid + Key + Structure)")

    prep = json.loads(prep_json.read_text(encoding="utf-8"))
    stems = prep.get("stems", {})
    guitar_wav = stems.get("guitar", str(audio_path))
    other_wav = stems.get("other")
    bass_wav = stems.get("bass")
    exact_bpm = float(prep["beat_grid"]["bpm"])
    offset_sec = float(prep["beat_grid"]["first_downbeat_sec"])

    # 2. Transcribe Guitar
    tr_cmd = [
        py, str(SCRIPT_DIR / "transcribe_notes.py"), str(guitar_wav),
        "-o", str(draft_json),
        "--prep-json", str(prep_json),
        "--beats-per-bar", str(args.beats_per_bar),
        "--grid", str(args.grid),
        *(["--multi-grid"] if args.multi_grid else []),
        "--tuning", args.tuning,
        "--capo", str(args.capo),
        "--instrument", args.instrument,
        "--title", audio_path.stem,
        "--onset-th", str(args.onset_th),
        "--frame-th", str(args.frame_th),
        "--min-amp", str(args.min_amp),
        "--max-poly", str(args.max_poly),
        "--raw-events-out", str(out_dir / "raw_guitar_events.json"),
    ]
    if args.prefer_pos is not None:
        tr_cmd += ["--prefer-pos", str(args.prefer_pos)]
    if args.mix_other_gain > 0 and other_wav and Path(other_wav).exists():
        tr_cmd += ["--mix-other", str(other_wav), "--mix-gain", str(args.mix_other_gain)]
    channel = args.channel
    if channel == "auto":
        pan = prep.get("stereo_guitar", {})
        # Per-4-bar-window criterion (any stereo-strong window -> L/R
        # passes); whole-song corr dilutes short dual-guitar sections.
        # Old prep reports without windows4 fall back to global stats.
        channel = auto_channel_from_stereo(pan)
        print(f"[pipeline] stereo_guitar corr={pan.get('lr_correlation')} "
              f"side/mid={pan.get('side_to_mid_db')}dB "
              f"strong_windows={pan.get('strong_windows')} "
              f"-> --channel {channel}")
    if args.detune_cents is not None:
        tr_cmd += ["--detune-cents", str(args.detune_cents)]
    tr_cmd += ["--engine", args.engine, "--channel", channel]
    if args.weights:
        tr_cmd += ["--weights", args.weights]
    if args.model_size:
        tr_cmd += ["--model-size", args.model_size]
    if args.backend_instrument:
        tr_cmd += ["--backend-instrument", args.backend_instrument]
    if args.vote:
        tr_cmd += ["--vote", "--vote-radar-out", str(vote_radar_json)]
    if args.crepe or args.f0:
        tr_cmd += ["--f0", "--f0-engine", args.f0_engine,
                   "--crepe-model", args.crepe_model,
                   "--crepe-out", str(out_dir / "lead_f0.json")]
    run_step(tr_cmd, "2/5 AI Transcription (Basic Pitch ONNX + Fretboard DP)")

    # Optional Bass auto-draft
    if args.bass and bass_wav and Path(bass_wav).exists():
        bass_json = out_dir / "draft_bass.tab.json"
        bass_cmd = [
            py, str(SCRIPT_DIR / "transcribe_notes.py"), str(bass_wav),
            "-o", str(bass_json),
            "--prep-json", str(prep_json),
            "--beats-per-bar", str(args.beats_per_bar),
            "--grid", "8",
            "--tuning", "bass_standard",
            "--instrument", "electric_bass_finger",
            "--track-name", "Bass (Auto Draft)",
            "--max-poly", "1",
            "--min-amp", "0.25",
        ]
        if args.detune_cents is not None:
            bass_cmd += ["--detune-cents", str(args.detune_cents)]
        run_step(bass_cmd, "2b/5 Bass Auto-Draft")

    # 3. Compile GP5
    run_step(
        [py, str(SCRIPT_DIR / "gp_tool.py"), "build", str(draft_json), "-o", str(draft_gp5)],
        "3/5 Build & Validate GP5",
    )

    # 4. Verify against isolated guitar.wav + Stereo A/B WAV
    verify_cmd = [
        py, str(SCRIPT_DIR / "gp_tool.py"), "verify", str(draft_gp5),
        "--ref", str(guitar_wav),
        "--bar1-offset", str(offset_sec),
        "--bpm", str(exact_bpm),
        "--bars", args.verify_bars,
        "--auto-align",
        "--ab-out", str(ab_wav),
    ]
    if args.dynamic_beats and prep.get("beat_grid", {}).get("beat_times"):
        verify_cmd += ["--beat-times", str(prep_json)]
    run_step(verify_cmd, "4/5 Audio Synthesis & Dual-Metric A/B Verification")

    # 5. ASCII preview (pass draft_json when --vote so [!] / [?] radar badges & details render)
    ascii_target = draft_json if args.vote else draft_gp5
    run_step(
        [py, str(SCRIPT_DIR / "gp_tool.py"), "ascii", str(ascii_target), "--bars", args.ascii_bars],
        "5/5 ASCII Tab Preview",
    )

    print(f"\n=== Draft Pipeline Complete ===")
    print(f"  Workspace : {out_dir}")
    print(f"  Prep JSON : {prep_json}")
    print(f"  Draft JSON: {draft_json}")
    print(f"  Draft GP5 : {draft_gp5}")
    print(f"  Stereo A/B: {ab_wav}")
    if args.vote and vote_radar_json.exists():
        radar = json.loads(vote_radar_json.read_text(encoding="utf-8"))
        tc = radar.get("tier_counts", {})
        print(f"  Vote Radar: {vote_radar_json}")
        print(f"    Tiers   : TRUST={tc.get('TRUST', 0)} CHECK={tc.get('CHECK', 0)} "
              f"CONFLICT={tc.get('CONFLICT', 0)} EMPTY={tc.get('EMPTY', 0)}")
        top_c = radar.get("top_conflict_bars") or []
        if top_c:
            print(f"    Top CONFLICT bars: {', '.join(f'M{b}' for b in top_c[:10])}")
        triage = radar.get("triage_commands") or []
        if triage:
            print("    Suggested LLM triage commands (focus listening/chord-probe on CONFLICT windows):")
            for item in triage:
                print(f"      [Bars {item['bars']} | {item['disputed_notes']} disputed]")
                print(f"        listen     : {item['listen_cmd']}")
                print(f"        chord-probe: {item['chord_probe_cmd']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
