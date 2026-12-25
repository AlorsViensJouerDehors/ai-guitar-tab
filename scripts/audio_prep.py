#!/usr/bin/env python3
"""
Audio Preparation, Stem Separation, Beat/Downbeat Grid, Key/Chord Estimation,
Exact-Octave Chord Probe & Slow-Down/Click Preview Tool for ai-guitar-tab.

Automatically caches separated Demucs stems (htdemucs_6s) under .cache/stems/
so stems are never computed twice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

import librosa
import numpy as np
import soundfile as sf

SKILL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import external_backend as eb  # noqa: E402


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
CACHE_BASE = Path(os.environ.get("AI_GUITAR_TAB_CACHE", str(WORKSPACE_ROOT / ".cache"))).resolve()
CACHE_ROOT = CACHE_BASE / "stems"
TAB_CACHE_ROOT = CACHE_BASE / "tabs"

# The pipeline/analyze only ever needs these four stems. `separate`
# defaults to the same set: the old default ("all" = 6 stems incl.
# vocals/piano) missed a pipeline-populated 4-stem cache and silently
# re-ran full Demucs separation (~1.5x realtime). Pass --stems all
# explicitly for all six.
PIPELINE_STEMS = ("guitar", "other", "bass", "drums")
DEFAULT_STEMS = ",".join(PIPELINE_STEMS)
ALL_STEMS = ("drums", "bass", "other", "vocals", "guitar", "piano")

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Krumhansl-Schmuckler key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)


def ensure_ffmpeg() -> tuple[str, str]:
    try:
        import static_ffmpeg
        static_ffmpeg.add_paths()
    except Exception:
        pass
    import shutil
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg/ffprobe not found. Install system ffmpeg or `pip install static-ffmpeg`.")
    return ffmpeg, ffprobe


def parse_timestamp(ts: str | None) -> float | None:
    if ts is None or not str(ts).strip():
        return None
    s = str(ts).strip()
    if ":" not in s:
        return float(s)
    parts = [float(p) for p in s.split(":")]
    if len(parts) == 2:
        return parts[0] * 60.0 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    raise ValueError(f"Unsupported timestamp: {ts}")


def fmt_mmss(sec: float) -> str:
    m = int(max(0.0, sec) // 60)
    s = max(0.0, sec) % 60
    return f"{m}:{s:05.2f}" if s < 10 else f"{m}:{s:05.2f}"


def safe_slug(text: str) -> str:
    slug = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", text).strip("_")
    return slug[:48] or "audio"


def load_stereo(path: Path, sr: int = 22050, start: float | None = None, end: float | None = None) -> tuple[np.ndarray, int]:
    """Load audio as (2, N) float32 stereo (mono sources duplicated).
    Preserves L/R pan information that load_mono used to discard."""
    try:
        info = sf.info(str(path))
        file_sr = info.samplerate
        s0 = int((start or 0.0) * file_sr)
        s1 = int(end * file_sr) if end is not None else None
        data, file_sr = sf.read(str(path), start=s0, stop=s1, dtype="float32", always_2d=True)
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        elif data.shape[1] > 2:
            data = data[:, :2]
        stereo = data.T
        if file_sr != sr:
            stereo = np.stack([librosa.resample(ch, orig_sr=file_sr, target_sr=sr) for ch in stereo])
        return stereo.astype(np.float32), sr
    except Exception:
        ffmpeg, _ = ensure_ffmpeg()
        with tempfile.TemporaryDirectory(prefix="gtab_load_") as tmp:
            wav = Path(tmp) / "tmp.wav"
            cmd = [ffmpeg, "-y", "-v", "error"]
            if start is not None:
                cmd += ["-ss", f"{start:.3f}"]
            cmd += ["-i", str(path)]
            if end is not None:
                cmd += ["-t", f"{max(0.1, end - (start or 0.0)):.3f}"]
            cmd += ["-ar", str(sr), "-ac", "2", "-c:a", "pcm_f32le", str(wav)]
            subprocess.check_call(cmd)
            data, file_sr = sf.read(str(wav), dtype="float32", always_2d=True)
            return data.T.astype(np.float32), file_sr


def load_mono(path: Path, sr: int = 22050, start: float | None = None, end: float | None = None) -> tuple[np.ndarray, int]:
    """Robustly load mono float32 audio (falls back to ffmpeg for flac/mp3/mp4 if needed)."""
    stereo, out_sr = load_stereo(path, sr=sr, start=start, end=end)
    return np.mean(stereo, axis=0).astype(np.float32), out_sr


def stereo_pan_report(stereo: np.ndarray, sr: int) -> dict[str, Any]:
    """Summarize L/R balance & correlation: hard-panned rhythm/lead guitars
    show up as low correlation + side energy. First step toward per-channel
    transcription (full dual-channel pipeline is future work)."""
    if stereo.ndim != 2 or stereo.shape[0] < 2 or stereo.shape[1] < sr:
        return {"channels": 1}
    left, right = stereo[0], stereo[1]
    rms_l = float(np.sqrt(np.mean(left ** 2)) + 1e-10)
    rms_r = float(np.sqrt(np.mean(right ** 2)) + 1e-10)
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    rms_mid = float(np.sqrt(np.mean(mid ** 2)) + 1e-10)
    rms_side = float(np.sqrt(np.mean(side ** 2)) + 1e-10)
    corr = float(np.corrcoef(left, right)[0, 1]) if np.std(left) > 1e-9 and np.std(right) > 1e-9 else 1.0
    # Per-second pan of the louder channel to spot alternating L/R guitars
    pan_series = []
    for i in range(0, len(left) - sr, sr * 4):
        seg_l = float(np.sqrt(np.mean(left[i:i + sr] ** 2)))
        seg_r = float(np.sqrt(np.mean(right[i:i + sr] ** 2)))
        pan_series.append(round((seg_r - seg_l) / (seg_r + seg_l + 1e-10), 2))
    return {
        "channels": 2,
        "rms_left_db": round(20 * np.log10(rms_l), 1),
        "rms_right_db": round(20 * np.log10(rms_r), 1),
        "balance_db": round(20 * np.log10(rms_r / rms_l), 2),
        "lr_correlation": round(corr, 3),
        "side_to_mid_db": round(20 * np.log10(rms_side / rms_mid), 1),
        "pan_series_4s": pan_series[:60],
        "hint": ("strong stereo separation: consider --channel left/right transcription passes"
                 if corr < 0.6 or rms_side > rms_mid * 0.5 else "mostly mono-compatible"),
    }


# Dual-guitar stereo criteria, calibrated on two songs only (one true
# dual-guitar chorus, 4 positive 4-bar windows; one near-mono song).
# Positive windows: corr 0.198-0.415 / side-mid -4.7..-1.7dB; all other
# windows corr >=0.693 / side-mid <=-9.87dB. Thresholds 0.6 / -6dB sit
# inside that gap, but this is a max-margin rule on n=2 songs, NOT a
# statistical calibration -- a third dual-guitar song may land outside.
STEREO_CORR_STRONG = 0.6
STEREO_SIDE_DB_STRONG = -6.0


def stereo_strong(lr_correlation: float | None,
                  side_to_mid_db: float | None) -> bool:
    """Strong L/R separation in one window (or globally)."""
    return bool((lr_correlation is not None
                 and lr_correlation < STEREO_CORR_STRONG)
                or (side_to_mid_db is not None
                    and side_to_mid_db > STEREO_SIDE_DB_STRONG))


def stereo_window_report(stereo: np.ndarray, sr: int, bpm: float,
                         offset_sec: float,
                         beats_per_bar: int = 4) -> list[dict[str, Any]]:
    """Per-4-bar-window L/R correlation + side/mid dB, aligned to the beat
    grid (window w = bars 4w+1..4w+4). Song-level auto channel choice
    uses these windows: a short dual-guitar section must not be diluted
    by whole-song correlation (ruchang: 23/27 windows corr>=0.69 yet
    whole-song corr 0.524, carried by one loud chorus)."""
    if stereo.ndim != 2 or stereo.shape[0] < 2 or bpm <= 0:
        return []
    beat_dur = 60.0 / bpm
    win_dur = beat_dur * beats_per_bar * 4
    total_sec = stereo.shape[1] / sr
    out: list[dict[str, Any]] = []
    w = 0
    while True:
        lo = offset_sec + w * win_dur
        if lo >= total_sec:
            break
        i0 = max(0, int(lo * sr))
        i1 = min(stereo.shape[1], int((lo + win_dur) * sr))
        if i1 - i0 >= sr // 2:  # at least ~0.5s of audio in window
            left, right = stereo[0][i0:i1], stereo[1][i0:i1]
            mid = 0.5 * (left + right)
            side = 0.5 * (left - right)
            rms_mid = float(np.sqrt(np.mean(mid ** 2)) + 1e-10)
            rms_side = float(np.sqrt(np.mean(side ** 2)) + 1e-10)
            corr = (float(np.corrcoef(left, right)[0, 1])
                    if np.std(left) > 1e-9 and np.std(right) > 1e-9 else 1.0)
            side_db = round(20 * np.log10(rms_side / rms_mid), 2)
            out.append({
                "bars": f"{w * 4 + 1}-{w * 4 + 4}",
                "lr_correlation": round(corr, 3),
                "side_to_mid_db": side_db,
                "stereo_strong": stereo_strong(corr, side_db),
            })
        w += 1
    return out


def auto_channel_from_stereo(stereo_info: dict[str, Any]) -> str:
    """Song-level --channel auto decision: 'both' iff ANY 4-bar window is
    stereo-strong; falls back to whole-song stats for old prep reports
    without windows. See sample-size warning above."""
    if stereo_info.get("channels") != 2:
        return "mono"
    windows = stereo_info.get("windows4") or []
    if windows:
        return ("both" if any(w.get("stereo_strong") or stereo_strong(
            w.get("lr_correlation"), w.get("side_to_mid_db"))
            for w in windows) else "mono")
    return ("both" if stereo_strong(stereo_info.get("lr_correlation"),
                                    stereo_info.get("side_to_mid_db"))
            else "mono")


def stem_cache_dir(audio_path: Path, model: str, backend: str = "demucs",
                   shifts: int = 1, overlap: float = 0.25,
                   segment: float | None = None) -> Path:
    """Cache directory for a separation configuration. The key includes
    backend/shifts/overlap/segment: previously it did not, so changing
    those parameters silently reused stems separated with old settings."""
    audio_path = audio_path.resolve()
    st = audio_path.stat()
    key = (f"{audio_path}|{st.st_size}|{int(st.st_mtime)}|{model}|{backend}"
           f"|shifts={shifts}|overlap={overlap}|segment={segment}")
    fp = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    return CACHE_ROOT / f"{safe_slug(audio_path.stem)}_{fp}"


def _legacy_stem_cache_dir(audio_path: Path, model: str) -> Path:
    """Pre-parameter-key cache location (segment was hard-coded 7.0s)."""
    audio_path = audio_path.resolve()
    st = audio_path.stat()
    key = f"{audio_path}|{st.st_size}|{int(st.st_mtime)}|{model}|None|None"
    fp = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    return CACHE_ROOT / f"{safe_slug(audio_path.stem)}_{fp}"


ROFORMER_KIM_MODEL = "vocals_mel_band_roformer.ckpt"
ROFORMER_SW_MODEL = "BS-Roformer-SW.ckpt"
ROFORMER_CASCADE_MODEL = "kim_to_bs_sw"


def _resolve_roformer_model_dir() -> Path:
    """Resolve local model cache directory for RoFormer weights.
    Order: AI_GUITAR_TAB_ROFORMER_DIR env -> existing .cache/exp_gpu_sep/models
    -> .cache/models/audio-separator."""
    env_dir = os.environ.get("AI_GUITAR_TAB_ROFORMER_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    exp_dir = CACHE_ROOT.parent / "exp_gpu_sep" / "models"
    if exp_dir.exists() and (exp_dir / ROFORMER_KIM_MODEL).exists():
        return exp_dir
    return CACHE_ROOT.parent / "models" / "audio-separator"


def _roformer_cascade_available() -> tuple[bool, str]:
    """Return (available, reason) for auto-selecting roformer-cascade."""
    try:
        import torch
    except ImportError:
        return False, "torch is not installed"
    if not torch.cuda.is_available():
        return False, "CUDA GPU unavailable (roformer-cascade is GPU-only by default)"
    try:
        import audio_separator.separator  # noqa: F401
    except ImportError:
        return False, "audio-separator is not installed"
    return True, "ok"


def _resolve_separation_backend(backend: str, model: str) -> tuple[str, str]:
    """Resolve backend='auto' to 'roformer-cascade' when CUDA + audio-separator
    are available, otherwise fall back loudly to 'demucs' (htdemucs_6s)."""
    if backend == "auto":
        ok, reason = _roformer_cascade_available()
        if ok:
            resolved_model = ROFORMER_CASCADE_MODEL if model in ("htdemucs_6s", "auto", ROFORMER_CASCADE_MODEL) else model
            return "roformer-cascade", resolved_model
        print(f"[audio_prep] NOTE: backend=auto falling back to demucs ({reason}).", file=sys.stderr)
        resolved_model = "htdemucs_6s" if model in ("auto", ROFORMER_CASCADE_MODEL) else model
        return "demucs", resolved_model
    if backend == "roformer-cascade":
        resolved_model = ROFORMER_CASCADE_MODEL if model in ("htdemucs_6s", "auto") else model
        return "roformer-cascade", resolved_model
    return backend, model


def _extract_roformer_stem_name(filename: str) -> str | None:
    """Return the final parenthesized stem tag (e.g. 'guitar') from an
    audio-separator output filename, so pass-1 prefixes like '_(other)_'
    do not shadow pass-2 stems."""
    tags = [m for m in re.findall(r"\(([^()]+)\)", filename.lower()) if m in ALL_STEMS]
    return tags[-1] if tags else None


def _separate_roformer_cascade(
    audio_path: Path,
    cache_dir: Path,
    wanted: list[str],
    stems: str,
    device: str,
) -> dict[str, Any]:
    """Run two-stage Kim Mel-Band RoFormer -> BS-RoFormer-SW cascade with VRAM
    cleanup between passes. Preserves stereo 44.1 kHz WAV stems."""
    import gc
    import shutil
    try:
        import torch
        from audio_separator.separator import Separator
    except ImportError as exc:
        raise RuntimeError(
            "backend=roformer-cascade requires python-audio-separator and PyTorch. "
            "Install safely without clobbering CUDA torch: "
            "pip install --no-deps audio-separator\n" + eb.BACKENDS["roformer-cascade"].guidance
        ) from exc

    if device == "cpu":
        print("[RoFormer] WARNING: running roformer-cascade on CPU is extremely slow "
              "(tens of minutes per song). Consider --backend demucs on CPU.", file=sys.stderr)

    print("[RoFormer] License notice: Kim Mel-Band RoFormer (MIT) + BS-RoFormer-SW "
          "(UNKNOWN license; weights never bundled, user-downloaded).", file=sys.stderr)

    model_dir = _resolve_roformer_model_dir()
    model_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    use_autocast = bool(torch.cuda.is_available() and device != "cpu")
    ffmpeg, _ = ensure_ffmpeg()
    ffmpeg_dir = str(Path(ffmpeg).resolve().parent)
    old_path = os.environ.get("PATH", "")
    if ffmpeg_dir not in old_path:
        os.environ["PATH"] = ffmpeg_dir + os.pathsep + old_path

    t0 = time.time()
    saved_stems: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="gtab_roformer_") as tmp:
        kim_dir = Path(tmp) / "kim"
        sw_dir = Path(tmp) / "sw"
        kim_dir.mkdir()
        sw_dir.mkdir()

        print(f"[RoFormer 1/2] Separating vocals via {ROFORMER_KIM_MODEL} "
              f"(model_dir={model_dir}, autocast={use_autocast})...", file=sys.stderr)
        sep1 = Separator(
            output_dir=str(kim_dir),
            model_file_dir=str(model_dir),
            output_format="WAV",
            use_autocast=use_autocast,
        )
        sep1.load_model(model_filename=ROFORMER_KIM_MODEL)
        out1 = [Path(p) if Path(p).is_absolute() else (kim_dir / p)
                for p in sep1.separate(str(audio_path))]
        inst_wav = None
        voc_wav = None
        for p in out1:
            low = p.name.lower()
            if "(other)" in low or "(instrumental)" in low or "(no vocals)" in low:
                inst_wav = p
            elif "(vocals)" in low:
                voc_wav = p
        if inst_wav is None or not inst_wav.exists():
            raise RuntimeError(f"Kim pass did not emit an instrumental WAV (got: {[p.name for p in out1]})")

        del sep1
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"[RoFormer 2/2] Separating 6 stems via {ROFORMER_SW_MODEL}...", file=sys.stderr)
        sep2 = Separator(
            output_dir=str(sw_dir),
            model_file_dir=str(model_dir),
            output_format="WAV",
            use_autocast=use_autocast,
        )
        sep2.load_model(model_filename=ROFORMER_SW_MODEL)
        out2 = [Path(p) if Path(p).is_absolute() else (sw_dir / p)
                for p in sep2.separate(str(inst_wav))]

        del sep2
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        found: dict[str, Path] = {}
        if voc_wav and voc_wav.exists():
            found["vocals"] = voc_wav
        for p in out2:
            # Match the final stem tag so pass-1 prefixes like "_(other)_" do not shadow pass-2 stems.
            stem_name = _extract_roformer_stem_name(p.name)
            if stem_name and not (stem_name == "vocals" and "vocals" in found):
                found[stem_name] = p

        for stem_name in ALL_STEMS:
            if stems != "all" and stem_name not in wanted:
                continue
            src = found.get(stem_name)
            if src and src.exists():
                dst = cache_dir / f"{stem_name}.wav"
                shutil.move(str(src), str(dst))
                saved_stems[stem_name] = str(dst)

    if "guitar" not in saved_stems and (stems == "all" or "guitar" in wanted):
        raise RuntimeError(f"roformer-cascade produced no guitar stem in {cache_dir}")

    return {
        "source_file": str(audio_path),
        "model": ROFORMER_CASCADE_MODEL,
        "backend": "roformer-cascade",
        "models": [ROFORMER_KIM_MODEL, ROFORMER_SW_MODEL],
        "weights_license": eb.BACKENDS["roformer-cascade"].weights_license,
        "device": "cuda" if (torch.cuda.is_available() and device != "cpu") else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if (torch.cuda.is_available() and device != "cpu") else None,
        "elapsed_sec": round(time.time() - t0, 2),
        "cached": False,
        "output_dir": str(cache_dir),
        "stems": saved_stems,
    }


def find_or_separate_stems(
    audio_path: Path,
    stems: str = DEFAULT_STEMS,
    model: str = "htdemucs_6s",
    backend: str = "demucs",
    device: str = "auto",
    segment: float | None = None,
    shifts: int = 1,
    overlap: float = 0.25,
    force: bool = False,
) -> dict[str, Any]:
    """Reuse existing stem cache under .cache/stems/ or run separation
    (`demucs`, `roformer-cascade`, `external`, or `auto`). ``segment=None``
    uses the model's native segment length (htdemucs_6s: 7.8s)."""
    audio_path = audio_path.resolve()
    backend, model = _resolve_separation_backend(backend, model)
    cache_dir = stem_cache_dir(audio_path, model, backend, shifts, overlap, segment)
    manifest_path = cache_dir / "manifest.json"

    wanted = (
        list(ALL_STEMS)
        if stems == "all"
        else [s.strip() for s in stems.split(",") if s.strip()]
    )
    # Cache hit = requested stems are a SUBSET of cached stems (extra
    # cached stems are fine and returned too); only requesting a stem
    # that is not cached re-runs separation.

    if not force and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing = manifest.get("stems", {})
        if all(s in existing and Path(existing[s]).exists() for s in wanted):
            manifest["cached"] = True
            return manifest

    # Adopt a pre-parameter-key cache for default-equivalent settings
    # (demucs/shifts=1/overlap=0.25, segment native-or-7.0) instead of
    # re-separating whole songs; parameter effects measured <=0.2pt.
    if (not force and backend == "demucs" and shifts == 1 and overlap == 0.25
            and segment in (None, 7.0)):
        legacy_manifest = _legacy_stem_cache_dir(audio_path, model) / "manifest.json"
        if legacy_manifest.exists() and legacy_manifest != manifest_path:
            manifest = json.loads(legacy_manifest.read_text(encoding="utf-8"))
            existing = manifest.get("stems", {})
            if all(s in existing and Path(existing[s]).exists() for s in wanted):
                manifest["cached"] = True
                manifest["adopted_legacy_cache"] = True
                return manifest

    if backend == "roformer-cascade":
        manifest = _separate_roformer_cascade(audio_path, cache_dir, wanted, stems, device)
        manifest["shifts"] = shifts
        manifest["overlap"] = overlap
        manifest["segment"] = segment
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return manifest

    if backend == "external":
        # External separator interface (e.g. BS-RoFormer via audio-separator):
        # AI_GUITAR_TAB_SEPARATOR_CMD is a command template with {input}
        # {outdir} (run without a shell, see external_backend); it must
        # write <stem>.wav files into {outdir}. No third-party code or
        # weights are bundled with this project.
        tmpl = os.environ.get("AI_GUITAR_TAB_SEPARATOR_CMD")
        if not tmpl:
            raise RuntimeError("backend=external requires AI_GUITAR_TAB_SEPARATOR_CMD env template with {input} {outdir}")
        cache_dir.mkdir(parents=True, exist_ok=True)
        eb.run_template_cmd(tmpl, {"input": str(audio_path),
                                   "outdir": str(cache_dir)},
                            label="external separator")
        saved = {s_: str(cache_dir / f"{s_}.wav") for s_ in wanted if (cache_dir / f"{s_}.wav").exists()}
        if not saved:
            raise RuntimeError(f"External separator produced no stems in {cache_dir}")
        manifest = {"source_file": str(audio_path), "model": model, "backend": "external",
                    "shifts": shifts, "overlap": overlap, "segment": segment,
                    "cached": False, "output_dir": str(cache_dir), "stems": saved}
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return manifest

    try:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except ImportError as exc:
        raise RuntimeError(
            "Demucs / PyTorch not installed. Install with `pip install demucs torch` "
            "(or requirements-separation.txt; torchaudio is not used), "
            "or pass `--no-separate` / `--stems-dir` if you already have isolated guitar audio."
        ) from exc

    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    print(f"[Demucs] Loading '{model}' on {device}...", file=sys.stderr)
    demucs_model = get_model(model)
    demucs_model.to(device)
    demucs_model.eval()
    sr = demucs_model.samplerate

    ffmpeg, _ = ensure_ffmpeg()
    with tempfile.TemporaryDirectory(prefix="gtab_demucs_") as tmp:
        wav_path = Path(tmp) / "input.wav"
        subprocess.check_call([
            ffmpeg, "-y", "-v", "error",
            "-i", str(audio_path),
            "-ar", str(sr), "-ac", "2", "-c:a", "pcm_f32le", str(wav_path),
        ])
        audio_np, file_sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        assert file_sr == sr

    wav_tensor = torch.from_numpy(audio_np.T).unsqueeze(0).to(device)
    ref = wav_tensor.mean(0)
    wav_norm = (wav_tensor - ref.mean()) / (ref.std() + 1e-8)

    print(f"[Demucs] Separating {audio_np.shape[0] / sr:.1f}s audio "
          f"(segment={segment if segment is not None else 'native'}, shifts={shifts}, overlap={overlap})...",
          file=sys.stderr)
    with torch.no_grad():
        sources = apply_model(
            demucs_model,
            wav_norm,
            device=device,
            shifts=shifts,
            split=True,
            overlap=overlap,
            segment=segment,
            progress=False,
        )[0]
    sources = sources * (ref.std() + 1e-8) + ref.mean()
    sources_np = sources.detach().cpu().numpy()

    saved_stems: dict[str, str] = {}
    if manifest_path.exists() and not force:
        prev = json.loads(manifest_path.read_text(encoding="utf-8")).get("stems", {})
        for k_s, v_s in prev.items():
            if Path(v_s).exists():
                saved_stems[k_s] = v_s

    for idx, stem_name in enumerate(demucs_model.sources):
        if stems != "all" and stem_name not in wanted:
            continue
        stem_audio = sources_np[idx].T
        peak = float(np.max(np.abs(stem_audio)))
        if peak > 0.99:
            stem_audio = stem_audio * (0.99 / peak)
        stem_path = cache_dir / f"{stem_name}.wav"
        sf.write(str(stem_path), stem_audio, sr, subtype="PCM_16")
        saved_stems[stem_name] = str(stem_path)

    manifest = {
        "source_file": str(audio_path),
        "model": model,
        "backend": backend,
        "shifts": shifts,
        "overlap": overlap,
        "segment": segment,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "duration_sec": round(audio_np.shape[0] / sr, 2),
        "elapsed_sec": round(time.time() - t0, 2),
        "cached": False,
        "output_dir": str(cache_dir),
        "stems": saved_stems,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def estimate_key(chroma_mean: np.ndarray) -> dict[str, Any]:
    """Estimate musical key using Krumhansl-Schmuckler profiles."""
    c = chroma_mean / (np.linalg.norm(chroma_mean) + 1e-9)
    scores: list[tuple[float, str]] = []
    for root in range(12):
        maj = np.roll(MAJOR_PROFILE, root)
        minp = np.roll(MINOR_PROFILE, root)
        r_maj = float(np.corrcoef(c, maj)[0, 1])
        r_min = float(np.corrcoef(c, minp)[0, 1])
        scores.append((r_maj, f"{NOTE_NAMES[root]} Major"))
        scores.append((r_min, f"{NOTE_NAMES[root]} Minor"))
    scores.sort(key=lambda x: x[0], reverse=True)
    return {
        "best_key": scores[0][1],
        "confidence": round(scores[0][0], 3),
        "top_candidates": [{"key": k, "score": round(s, 3)} for s, k in scores[:4]],
    }

# --- Global detune (cents vs A440) -------------------------------------
# A guitar tuned ~0.43 st off A440 makes frame-based transcribers drop /
# misplace most notes, and a naive auto-correction near the semitone
# midpoint (+-50c) flips the correction direction (the reading is modulo
# 100c: +56c sharp and -44c flat a semitone up are indistinguishable).
# So: detect up front, warn at >=25c, never auto-correct; the user opts
# in with transcribe --detune-cents. Measured on the two reference songs
# (varispeed shifts of the guitar stems): spectral-peak KDE delta error
# <=0.4c for |shift|<=40c, synthetic harmonic chords <=1c absolute;
# librosa.estimate_tuning was up to 7c off and is not used. This is the
# front-end (cents, pre-transcription) counterpart of verify's TUNING
# SHIFT WARNING (semitones, post-tab, mode+>=60% gated): if a midpoint
# correction chose the wrong semitone, TUNING is the arbiter.

DETUNE_WARN_CENTS = 25.0
DETUNE_AMBIGUOUS_CENTS = 40.0
DETUNE_NOTE_CENTS = 15.0


def wrap_cents(cents: float) -> float:
    """Wrap a cents deviation to (-50, +50] (modulo one semitone)."""
    w = (float(cents) + 50.0) % 100.0 - 50.0
    return 50.0 if w == -50.0 else w


def _detune_peak_kde(y: np.ndarray, sr: int) -> dict[str, Any] | None:
    """STFT spectral peaks -> cents-deviation circular KDE peak.

    Parabolic-interpolated local maxima (70-1600 Hz, loud frames) map to
    their deviation from the nearest equal-tempered note; the weighted
    KDE peak (period 100c, bw 7c) is the global detune. Confidence is
    the weighted peak mass within +-12c; peak_runner is the peak /
    best-score-at->=25c-away ratio (bimodal chorus / noise score low).
    """
    if y is None or len(y) < sr // 2 or not np.any(np.abs(y) > 1e-6):
        return None
    n_fft, hop = 8192, 2048
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, window="hann"))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    lo = int(np.searchsorted(freqs, 70.0))
    hi = int(np.searchsorted(freqs, 1600.0))
    frame_max = S.max(axis=0)
    nz = frame_max[frame_max > 0]
    if len(nz) == 0:
        return None
    loud = frame_max >= np.percentile(nz, 30)
    logS = np.log(S + 1e-12)
    devs: list[float] = []
    weights: list[float] = []
    for t in range(S.shape[1]):
        if not loud[t]:
            continue
        col = S[lo:hi, t]
        if col.max() <= 0:
            continue
        mid = col[1:-1]
        idx = np.where((mid > col[:-2]) & (mid >= col[2:]) &
                       (mid >= 0.08 * col.max()))[0] + 1
        if len(idx) > 24:
            idx = idx[np.argsort(col[idx])[-24:]]
        for j in idx:
            k = lo + int(j)
            a, b, c = logS[k - 1, t], logS[k, t], logS[k + 1, t]
            denom = a - 2 * b + c
            delta = float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5)) if denom else 0.0
            f = (k + delta) * sr / n_fft
            midi = 69.0 + 12.0 * np.log2(f / 440.0)
            devs.append((midi - round(midi)) * 100.0)
            weights.append(float(S[k, t]))
    if len(devs) < 200:
        return None
    dev_arr = np.array(devs)
    w = np.array(weights)
    w = w / w.sum()
    ds = np.arange(-50.0, 50.01, 0.5)
    kappa = (100.0 / (2 * np.pi * 7.0)) ** 2
    score = np.array([
        float(np.sum(w * np.exp(kappa * (np.cos(2 * np.pi * (d - dev_arr) / 100.0) - 1))))
        for d in ds])
    i = int(np.argmax(score))
    d = float(ds[i])
    if 0 < i < len(ds) - 1:
        a, b, c = score[i - 1], score[i], score[i + 1]
        if a - 2 * b + c:
            d += 0.5 * (a - c) / (a - 2 * b + c) * 0.5
    dist = np.abs((dev_arr - d + 50.0) % 100.0 - 50.0)
    far = np.abs((ds - d + 50.0) % 100.0 - 50.0) >= 25.0
    runner = float(score[far].max()) if far.any() else 0.0
    return {"cents": wrap_cents(d),
            "confidence": round(float(w[dist <= 12].sum()), 3),
            "peak_runner": round(float(score[i]) / (runner + 1e-12), 3),
            "n_peaks": int(len(dev_arr))}


def _detune_cqt_fold(y: np.ndarray, sr: int) -> float | None:
    """Cross-check: 60-bin/octave CQT energy folded modulo 100c.

    Independent of the peak KDE (different bias: harmonic profile vs
    peak picking); agreement within ~5c on both reference songs.
    """
    try:
        C = np.abs(librosa.cqt(y, sr=sr, hop_length=1024,
                               fmin=librosa.note_to_hz("E2"),
                               n_bins=240, bins_per_octave=60))
    except Exception:
        return None
    fe = C.sum(axis=0)
    if not np.any(fe > 0):
        return None
    C = C[:, fe >= np.percentile(fe[fe > 0], 40)]
    Cn = C / (C.sum(axis=0, keepdims=True) + 1e-12)
    w = (Cn ** 2).mean(axis=1)
    offs = (np.arange(len(w)) * 20.0) % 100.0
    uniq: dict[float, float] = {}
    for o, wi in zip(offs, w):
        uniq[float(o)] = uniq.get(float(o), 0.0) + float(wi)
    o_arr = np.array(sorted(uniq))
    w_arr = np.array([uniq[o] for o in o_arr])
    ds = np.arange(-50.0, 50.01, 0.5)
    score = np.cos(np.pi * (o_arr[None, :] - ds[:, None]) / 100.0) ** 2 @ w_arr
    return wrap_cents(float(ds[int(np.argmax(score))]))


def detune_assessment(cents: float | None, confidence: float,
                      peak_runner: float) -> dict[str, Any]:
    """Level + terminal warning text for a detune reading.

    Reliable = peak mass >=0.40 and peak_runner >=1.8 (reference stems
    0.52-0.71 / >=3.0; white noise 0.27 / 1.1; wide chorus 0.47 / 1.4).
    Unreliable readings never warn. |cents|>=40 is the semitone-midpoint
    ambiguity zone: warn, but do not suggest a correction direction.
    """
    if cents is None or confidence < 0.40 or peak_runner < 1.8:
        return {"level": "unreliable", "warning": None, "note": None}
    a = abs(cents)
    direction = "sharp" if cents > 0 else "flat"
    if a >= DETUNE_AMBIGUOUS_CENTS:
        return {"level": "ambiguous", "note": None, "warning": (
            f"Global detune {cents:+.0f} cents ({direction}) is near the "
            "semitone midpoint (+-50c): the reading is modulo 100c, so "
            f"{cents:+.0f}c and {cents - 100 * (1 if cents > 0 else -1):+.0f}c "
            "a semitone away are indistinguishable and auto-correction "
            "could flip direction. Check the actual tuning/capo first; "
            "if you correct with --detune-cents, let verify's TUNING "
            "SHIFT WARNING arbitrate the semitone (mode +-1 st in >=60% "
            "of bars means flip the correction by 100c).")}
    if a >= DETUNE_WARN_CENTS:
        return {"level": "warning", "note": None, "warning": (
            f"Global detune {cents:+.0f} cents ({direction} vs A440): "
            "transcribers drop/misplace notes at this offset. Re-run "
            f"transcription with --detune-cents {cents:.0f} to resample-"
            "correct before note detection (reported, NOT auto-applied).")}
    if a >= DETUNE_NOTE_CENTS:
        return {"level": "note", "warning": None, "note": (
            f"Global detune {cents:+.0f} cents ({direction} vs A440); "
            "below the 25c warning threshold, no correction suggested.")}
    return {"level": "ok", "warning": None, "note": None}


def estimate_detune(y: np.ndarray, sr: int = 22050) -> dict[str, Any]:
    """Global detune of a mono signal: peak-KDE primary + CQT check."""
    primary = _detune_peak_kde(y, sr)
    if primary is None:
        return {"cents": None, "confidence": 0.0, "peak_runner": 0.0,
                "n_peaks": 0, "cqt_cents": None, "method_agreement_cents": None,
                "level": "unreliable", "warning": None, "note": None}
    cqt = _detune_cqt_fold(y, sr)
    agree = (round(abs(wrap_cents(primary["cents"] - cqt)), 1)
             if cqt is not None else None)
    assess = detune_assessment(primary["cents"], primary["confidence"],
                               primary["peak_runner"])
    return {"cents": round(primary["cents"], 1),
            "confidence": primary["confidence"],
            "peak_runner": primary["peak_runner"],
            "n_peaks": primary["n_peaks"],
            "cqt_cents": round(cqt, 1) if cqt is not None else None,
            "method_agreement_cents": agree,
            **assess}


def apply_detune_correction(y: np.ndarray, sr: int,
                            detune_cents: float) -> tuple[np.ndarray, float]:
    """Resample-correct a signal that is `detune_cents` off A440.

    Varispeed (soxr): pitch shifts by -detune_cents, duration scales by
    1/ratio. Returns (corrected, time_scale) where an event at t in the
    corrected signal sits at t * time_scale in the original timeline
    (ratio = 2**(-detune_cents/1200); verified with an impulse test).
    |detune_cents| may reach 100 so a midpoint flip (estimate -44c ->
    correct as +56c) is expressible; beyond that use --tuning/capo.
    """
    if not -100.0 <= detune_cents <= 100.0:
        raise ValueError(
            f"--detune-cents {detune_cents} out of range [-100, 100]; "
            "a whole-semitone offset is a tuning/capo choice, not detune")
    if detune_cents == 0:
        return y, 1.0
    ratio = 2.0 ** (-float(detune_cents) / 1200.0)
    corrected = librosa.resample(y, orig_sr=sr, target_sr=sr / ratio,
                                 res_type="soxr_hq").astype(np.float32)
    return corrected, ratio


def build_chord_templates() -> tuple[list[str], np.ndarray]:
    """Build 12-dim chroma templates for Major, Minor, and Power (5) chords."""
    names: list[str] = []
    mats: list[np.ndarray] = []
    for root in range(12):
        # Major triad
        v = np.zeros(12, dtype=np.float64)
        v[root] = 1.0
        v[(root + 4) % 12] = 0.85
        v[(root + 7) % 12] = 0.90
        names.append(NOTE_NAMES[root])
        mats.append(v / np.linalg.norm(v))
        # Minor triad
        v = np.zeros(12, dtype=np.float64)
        v[root] = 1.0
        v[(root + 3) % 12] = 0.85
        v[(root + 7) % 12] = 0.90
        names.append(f"{NOTE_NAMES[root]}m")
        mats.append(v / np.linalg.norm(v))
        # Power chord (root + 5th)
        v = np.zeros(12, dtype=np.float64)
        v[root] = 1.0
        v[(root + 7) % 12] = 0.85
        names.append(f"{NOTE_NAMES[root]}5")
        mats.append(v / np.linalg.norm(v))
    return names, np.vstack(mats)



def _anchored_beat_times(tracked, anchor_offset: float, beat_dur: float) -> list[float]:
    if tracked is None or len(tracked) < 4:
        return []
    idx = np.rint((np.asarray(tracked, dtype=float) - anchor_offset) / beat_dur).astype(int)
    by_idx: dict[int, float] = {}
    for i, t in zip(idx, tracked):
        if i >= 0 and i not in by_idx:
            by_idx[int(i)] = float(t)
    if not by_idx:
        return []
    max_i = max(by_idx)
    out = []
    for i in range(max_i + 1):
        out.append(round(by_idx.get(i, anchor_offset + i * beat_dur), 4))
    out[0] = round(float(anchor_offset), 4)
    return out


def estimate_beat_grid(
    rhythm_mono: np.ndarray,
    sr: int,
    forced_bpm: float | None = None,
    beats_per_bar: int = 4,
    audio_start_ref: np.ndarray | None = None,
) -> dict[str, Any]:
    """Estimate BPM, candidate tempos, beat timestamps, and downbeat alignment."""
    hop = 512
    onset_env = librosa.onset.onset_strength(y=rhythm_mono, sr=sr, hop_length=hop)

    # Identify active frames of rhythm source so silent drumless intros don't corrupt phase/jitter
    rms_r = librosa.feature.rms(y=rhythm_mono, frame_length=2048, hop_length=hop)[0]
    rms_db = 20.0 * np.log10(rms_r + 1e-10)
    active_thresh = float(np.percentile(rms_db, 95)) - 22.0

    # Tempogram peaks for alternative BPM inspection
    tempogram = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr, hop_length=hop)
    ac_global = np.mean(tempogram, axis=1)
    freqs = librosa.tempo_frequencies(len(ac_global), sr=sr, hop_length=hop)
    valid = (freqs >= 55.0) & (freqs <= 210.0)
    v_freqs = freqs[valid]
    v_scores = ac_global[valid]
    top_idx = np.argsort(v_scores)[::-1]
    bpm_candidates: list[float] = []
    for idx in top_idx:
        cand = round(float(v_freqs[idx]), 1)
        if all(abs(cand - prev) > 3.5 for prev in bpm_candidates):
            bpm_candidates.append(cand)
        if len(bpm_candidates) >= 4:
            break

    if forced_bpm is not None:
        tempo_val, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env, sr=sr, hop_length=hop, start_bpm=forced_bpm, tightness=200
        )
        bpm = float(forced_bpm)
    else:
        tempo_val, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env, sr=sr, hop_length=hop, start_bpm=115.0
        )
        bpm = float(tempo_val[0]) if np.ndim(tempo_val) > 0 else float(tempo_val)

    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)
    # Filter beats inside active rhythm region for ultra-clean BPM & phase estimation
    active_beat_mask = np.array([
        rms_db[min(len(rms_db) - 1, f)] > active_thresh for f in beat_frames
    ], dtype=bool) if len(beat_frames) else np.array([], dtype=bool)
    active_beats = beat_times[active_beat_mask] if np.sum(active_beat_mask) >= 8 else beat_times
    active_frames = beat_frames[active_beat_mask] if np.sum(active_beat_mask) >= 8 else beat_frames

    if len(active_beats) < 4:
        beat_dur = 60.0 / max(bpm, 60.0)
        total_sec = len(rhythm_mono) / sr
        active_beats = np.arange(0.0, total_sec, beat_dur)
    else:
        ibis = np.diff(active_beats)
        med_ibi = float(np.median(ibis))
        good_ibis = ibis[(ibis > med_ibi * 0.85) & (ibis < med_ibi * 1.15)]
        if forced_bpm is None and len(good_ibis) >= 4:
            # Eliminate hop-frame quantization via linear regression on contiguous beat runs!
            # Assign integer beat indices across the active drum timeline relative to med_ibi
            runs: list[list[float]] = [[float(active_beats[0])]]
            for t_prev, t_cur in zip(active_beats[:-1], active_beats[1:]):
                dt = float(t_cur - t_prev)
                if 0.85 * med_ibi <= dt <= 1.15 * med_ibi:
                    runs[-1].append(float(t_cur))
                else:
                    runs.append([float(t_cur)])
            # Weighted slope from all contiguous runs of length >= 6 (or longest run)
            long_runs = [r for r in runs if len(r) >= 6]
            if not long_runs:
                long_runs = [max(runs, key=len)]
            slopes = []
            weights = []
            for run in long_runs:
                if len(run) >= 4:
                    xs = np.arange(len(run), dtype=np.float64)
                    ys = np.array(run, dtype=np.float64)
                    sl, ic = np.polyfit(xs, ys, 1)
                    # Reject outlier beats > 45ms from line and re-fit
                    res = np.abs(ys - (sl * xs + ic))
                    inliers = res < 0.045
                    if np.sum(inliers) >= 4:
                        sl, _ = np.polyfit(xs[inliers], ys[inliers], 1)
                    if 0.85 * med_ibi <= sl <= 1.15 * med_ibi:
                        slopes.append(float(sl))
                        weights.append(float(len(run)))
            if slopes:
                best_ibi = float(np.average(slopes, weights=weights))
                bpm = round(60.0 / best_ibi, 2)
            else:
                bpm = round(60.0 / float(np.median(good_ibis)), 2)

    # Estimate which beat phase (0..beats_per_bar-1) is Downbeat 1 using onset accent energy
    beat_strengths = onset_env[np.clip(active_frames, 0, len(onset_env) - 1)] if len(active_frames) else np.ones(len(active_beats))
    phase_scores = []
    for phase in range(beats_per_bar):
        idxs = np.arange(phase, len(beat_strengths), beats_per_bar)
        score = float(np.mean(beat_strengths[idxs])) if len(idxs) else 0.0
        phase_scores.append(score)
    best_phase = int(np.argmax(phase_scores))

    # Find first audible audio onset in full mix/guitar so Bar 1 aligns tightly to actual song start
    ref_arr = audio_start_ref if audio_start_ref is not None else rhythm_mono
    ref_rms = librosa.feature.rms(y=ref_arr, frame_length=1024, hop_length=256)[0]
    ref_db = 20.0 * np.log10(ref_rms + 1e-10)
    audible = np.where(ref_db > (float(np.percentile(ref_db, 95)) - 26.0))[0]
    first_sound_sec = float(audible[0] * 256 / sr) if len(audible) else 0.0

    # Build clean uniform grid anchored at the circular mean phase of active beats
    beat_dur = 60.0 / bpm
    bar_dur = beat_dur * beats_per_bar
    downbeat_times_tracked = active_beats[best_phase::beats_per_bar]
    if len(downbeat_times_tracked) >= 2:
        angles = 2.0 * np.pi * (downbeat_times_tracked % bar_dur) / bar_dur
        mean_angle = float(np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles))))
        if mean_angle < 0:
            mean_angle += 2.0 * np.pi
        anchor_offset = (mean_angle / (2.0 * np.pi)) * bar_dur

        # Align anchor_offset to the closest bar downbeat near first_sound_sec (avoid empty Bar 1!)
        while anchor_offset - bar_dur >= max(0.0, first_sound_sec - 0.35 * beat_dur):
            anchor_offset -= bar_dur
        while anchor_offset + bar_dur <= first_sound_sec + 0.35 * beat_dur:
            anchor_offset += bar_dur
    else:
        anchor_offset = float(active_beats[best_phase]) if len(active_beats) > best_phase else first_sound_sec

    # Measure beat drift on active beats only
    if len(active_beats) >= 8:
        grid_diffs = np.mod(active_beats - anchor_offset + 0.5 * beat_dur, beat_dur) - 0.5 * beat_dur
        tempo_jitter_ms = round(float(np.std(grid_diffs) * 1000.0), 1)
    else:
        tempo_jitter_ms = 0.0

    return {
        "bpm": round(bpm, 2),
        "bpm_rounded": int(round(bpm)),
        "half_bpm": round(bpm / 2.0, 2),
        "double_bpm": round(bpm * 2.0, 2),
        "candidate_bpms": bpm_candidates,
        "beats_per_bar": beats_per_bar,
        "first_downbeat_sec": round(anchor_offset, 4),
        "first_sound_sec": round(first_sound_sec, 4),
        "beat_dur_sec": round(beat_dur, 4),
        "bar_dur_sec": round(beat_dur * beats_per_bar, 4),
        "tempo_jitter_ms": tempo_jitter_ms,
        "tempo_stability": "rock-steady" if tempo_jitter_ms < 25 else ("moderate" if tempo_jitter_ms < 55 else "drifting/rubato"),
        "tracked_beat_count": int(len(beat_times)),
        # Dynamic beat map anchored so index 0 = Bar 1 beat 1
        # (first_downbeat_sec); tracked beats are snapped onto integer beat
        # indices, gaps filled at the fitted tempo. Used by verify/chord-probe
        # --beat-times for piecewise-linear alignment.
        "beat_times": _anchored_beat_times(beat_times, anchor_offset, beat_dur),
    }




# ----------------------------------------------------------------------------
# Optional Beat This! backend (CPJKU, ISMIR 2024; code + weights MIT).
# Lazily imported only when --beat-backend beat-this|auto is requested; the
# package and its checkpoint are NOT bundled -- the user installs them:
#   pip install beat-this rotary-embedding-torch
# NOTE: beat-this pulls in torchaudio (version-bound to torch) even though
# this project removed torchaudio elsewhere; installing it brings it back.
# Checkpoint 'small0' ~8MB or 'final0' ~78MB auto-downloads on first use,
# or pass a local .ckpt path.
#
# Measured on two full songs (small0): beat positions are good (median
# phase error 7-22ms) but downbeat PHASE was systematically +2 beats on
# both, and one song came out half-time (69.74 BPM for a 138 BPM song).
# So Beat This! is a cross-check / explicit opt-in, never the default:
# --beat-backend auto keeps the librosa grid and only alarms when the two
# disagree (BPM >1% or downbeat phase >=1 beat). Conversion guardrails
# below (octave correction, circular-mean anchor, inlier jitter) keep an
# explicit opt-in grid usable instead of silently destructive.
# ----------------------------------------------------------------------------

def _downbeat_bar_dur(down_arr: np.ndarray, med_spacing: float) -> float:
    """Bar duration from downbeats: robust regression slope over bar
    indices (removes the tracker's 20ms quantization), falling back to
    the median spacing when the fit is implausible."""
    idx = np.rint((down_arr - down_arr[0]) / med_spacing)
    keep = np.ones(len(down_arr), dtype=bool)
    slope = med_spacing
    for _ in range(3):
        if keep.sum() < 3:
            break
        slope, intercept = np.polyfit(idx[keep], down_arr[keep], 1)
        keep = np.abs(down_arr - (slope * idx + intercept)) < 0.09
    if keep.mean() >= 0.5 and abs(slope - med_spacing) / med_spacing <= 0.03:
        return float(slope)
    return float(med_spacing)


def grid_from_beats_downbeats(
    beats: Any,
    downbeats: Any,
    beats_per_bar: int = 4,
    first_sound_sec: float | None = None,
) -> dict[str, Any]:
    """Convert tracked beat/downbeat timestamps to the estimate_beat_grid
    schema. Pure function (no model import) so it is unit-testable.

    Guardrails from the small0 A/B measurement:
    - Octave correction: median downbeat spacing ~= half (or double)
      beats_per_bar * beat_dur means the tracker ran half-time (or
      double-time); beat_dur is re-derived from the downbeat spacing
      instead of emitting a half-tempo grid with only a warning.
    - Anchor: circular-mean phase of the downbeat sequence (not
      downbeats[0], which may sit in a sparse intro), shifted by whole
      bars to sit near first_sound_sec, mirroring the librosa path.
    - Jitter: inlier local-IBI deviation (|IBI - k*beat_dur| < 70ms),
      not std over all beats vs a fixed grid -- intro/outro irregular
      beats and slow phase drift otherwise report ~126ms "rubato" for
      a grid whose beats are 85% within +-70ms."""
    beats_arr = np.asarray(sorted(float(b) for b in beats), dtype=np.float64)
    down_arr = np.asarray(sorted(float(d) for d in downbeats), dtype=np.float64)
    if len(beats_arr) < 4:
        raise ValueError(f"Beat tracker returned only {len(beats_arr)} beats")
    ibis = np.diff(beats_arr)
    med_ibi = float(np.median(ibis))
    # Regression slope over inlier beats removes frame quantization, mirroring
    # the librosa path; beat indices come from rounding against the median IBI.
    idx = np.rint((beats_arr - beats_arr[0]) / med_ibi)
    keep = np.ones(len(beats_arr), dtype=bool)
    for _ in range(2):
        slope, intercept = np.polyfit(idx[keep], beats_arr[keep], 1)
        resid = np.abs(beats_arr - (slope * idx + intercept))
        keep = resid < 0.045
        if keep.sum() < 4:
            keep = np.ones(len(beats_arr), dtype=bool)
            slope, intercept = np.polyfit(idx, beats_arr, 1)
            break
    beat_dur = float(slope) if 0.85 * med_ibi <= slope <= 1.15 * med_ibi else med_ibi

    octave_correction = None
    spacing_warning = None
    if len(down_arr) >= 3:
        med_spacing = float(np.median(np.diff(down_arr)))
        expected = beats_per_bar * beat_dur
        ratio = med_spacing / expected if expected > 0 else 1.0
        kind = None
        if 0.42 <= ratio <= 0.60:
            kind = "half_time"      # beats tracked every 2 beats
        elif 1.65 <= ratio <= 2.40:
            kind = "double_time"    # beats tracked every half beat
        if kind:
            raw_bpm = round(60.0 / beat_dur, 2)
            beat_dur = _downbeat_bar_dur(down_arr, med_spacing) / beats_per_bar
            octave_correction = {
                "kind": kind,
                "raw_bpm": raw_bpm,
                "corrected_bpm": round(60.0 / beat_dur, 2),
                "downbeat_spacing_sec": round(med_spacing, 4),
                "warning": (
                    f"Beat tracker ran {kind.replace('_', '-')}: downbeat "
                    f"spacing {med_spacing:.3f}s is ~{'half' if kind == 'half_time' else 'double'} "
                    f"of {beats_per_bar} tracked beats; BPM corrected "
                    f"{raw_bpm} -> {round(60.0 / beat_dur, 2)} from downbeat "
                    "spacing. Confirm tempo octave by ear."),
            }
            expected = beats_per_bar * beat_dur
        if expected > 0 and abs(med_spacing - expected) / expected > 0.15:
            spacing_warning = (
                f"downbeat spacing {med_spacing:.3f}s != {beats_per_bar} beats "
                f"({expected:.3f}s): time-signature inference or pickup bar "
                "may be off; first_downbeat may be a pickup, not bar 1")
    bpm = round(60.0 / beat_dur, 2)
    bar_dur = beat_dur * beats_per_bar

    if len(down_arr) >= 2:
        angles = 2.0 * np.pi * (down_arr % bar_dur) / bar_dur
        mean_sin, mean_cos = float(np.mean(np.sin(angles))), float(np.mean(np.cos(angles)))
        if np.hypot(mean_sin, mean_cos) >= 0.3:
            mean_angle = float(np.arctan2(mean_sin, mean_cos)) % (2.0 * np.pi)
            anchor = (mean_angle / (2.0 * np.pi)) * bar_dur
        else:  # downbeat phases incoherent: trust the first one only
            anchor = float(down_arr[0] % bar_dur)
        if first_sound_sec is not None:
            while anchor - bar_dur >= max(0.0, first_sound_sec - 0.35 * beat_dur):
                anchor -= bar_dur
            while anchor + bar_dur <= first_sound_sec + 0.35 * beat_dur:
                anchor += bar_dur
        else:
            while anchor + bar_dur <= float(down_arr[0]):
                anchor += bar_dur
    elif len(down_arr) == 1:
        anchor = float(down_arr[0])
    else:
        anchor = float(beats_arr[0])

    # Inlier local-IBI jitter: deviation of each inter-beat interval
    # from the nearest whole number of beats (half-time grids have
    # k=2 intervals), |resid| < 70ms subset, per-beat scale (/sqrt2).
    k = np.rint(ibis / beat_dur)
    ibi_resid = ibis - k * beat_dur
    inliers = (k >= 1) & (np.abs(ibi_resid) < 0.070)
    if inliers.sum() >= 4:
        jitter_ms = round(float(np.std(ibi_resid[inliers]) / np.sqrt(2.0) * 1000.0), 1)
        jitter_inlier_fraction = round(float(inliers.mean()), 3)
    else:
        grid_diffs = np.mod(beats_arr - anchor + 0.5 * beat_dur, beat_dur) - 0.5 * beat_dur
        jitter_ms = round(float(np.std(grid_diffs) * 1000.0), 1)
        jitter_inlier_fraction = round(float(inliers.mean()), 3) if len(ibis) else 0.0

    candidates = []
    for cand in (bpm, round(bpm / 2.0, 2), round(bpm * 2.0, 2)):
        if all(abs(cand - prev) > 3.5 for prev in candidates):
            candidates.append(cand)
    return {
        "bpm": bpm,
        "bpm_rounded": int(round(bpm)),
        "half_bpm": round(bpm / 2.0, 2),
        "double_bpm": round(bpm * 2.0, 2),
        "candidate_bpms": candidates,
        "beats_per_bar": beats_per_bar,
        "first_downbeat_sec": round(anchor, 4),
        **({"first_sound_sec": round(float(first_sound_sec), 4)}
           if first_sound_sec is not None else {}),
        "beat_dur_sec": round(beat_dur, 4),
        "bar_dur_sec": round(bar_dur, 4),
        "tempo_jitter_ms": jitter_ms,
        "tempo_jitter_inlier_fraction": jitter_inlier_fraction,
        "tempo_stability": "rock-steady" if jitter_ms < 25 else (
            "moderate" if jitter_ms < 55 else "drifting/rubato"),
        "tracked_beat_count": int(len(beats_arr)),
        "beat_times": _anchored_beat_times(beats_arr, anchor, beat_dur),
        "downbeat_times": [round(float(d), 4) for d in down_arr],
        **({"beat_octave_correction": octave_correction}
           if octave_correction else {}),
        **({"downbeat_spacing_warning": spacing_warning}
           if spacing_warning else {}),
    }


def beat_grid_cross_check(primary: dict, secondary: dict,
                          primary_name: str = "librosa",
                          secondary_name: str = "beat-this") -> dict[str, Any]:
    """Second-opinion comparison of two beat grids. Alarms (warning
    string) when BPMs differ by >1% or downbeat phase by >=1 beat --
    the exact failure measured for Beat This! small0 (+2 beat phase on
    both test songs, half-time BPM on one). Phase is measured modulo
    the primary bar, folded to (-beats_per_bar/2, beats_per_bar/2]."""
    beats_per_bar = int(primary.get("beats_per_bar", 4))
    bpm_p, bpm_s = float(primary["bpm"]), float(secondary["bpm"])
    bpm_rel_diff_pct = abs(bpm_s - bpm_p) / bpm_p * 100.0 if bpm_p else 0.0
    bar_dur = float(primary.get("bar_dur_sec") or
                    beats_per_bar * float(primary["beat_dur_sec"]))
    beat_dur = float(primary["beat_dur_sec"])
    phase_sec = (float(secondary["first_downbeat_sec"])
                 - float(primary["first_downbeat_sec"])) % bar_dur
    phase_beats = phase_sec / beat_dur
    if phase_beats > beats_per_bar / 2.0 + 1e-9:
        phase_beats -= beats_per_bar
    problems = []
    if bpm_rel_diff_pct > 1.0:
        problems.append(
            f"BPM {primary_name} {bpm_p} vs {secondary_name} {bpm_s} "
            f"({bpm_rel_diff_pct:.2f}% apart, >1%)")
    if abs(phase_beats) >= 1.0:
        problems.append(
            f"downbeat phase {phase_beats:+.2f} beats apart "
            f"({primary_name} first_downbeat {primary['first_downbeat_sec']}s vs "
            f"{secondary_name} {secondary['first_downbeat_sec']}s)")
    warning = None
    if problems:
        warning = ("Beat grid cross-check disagreement: " + "; ".join(problems)
                   + ". Confirm tempo/downbeat phase manually (drums/kick "
                   "on beat 1) before trusting bar numbering.")
    return {
        "primary_backend": primary_name,
        "secondary_backend": secondary_name,
        "secondary_bpm": bpm_s,
        "secondary_first_downbeat_sec": secondary["first_downbeat_sec"],
        "bpm_rel_diff_pct": round(bpm_rel_diff_pct, 3),
        "phase_diff_beats": round(phase_beats, 3),
        "warning": warning,
    }


def estimate_beat_grid_beat_this(
    audio_path: Path,
    beats_per_bar: int = 4,
    checkpoint: str = "small0",
    device: str = "cpu",
    first_sound_sec: float | None = None,
) -> dict[str, Any]:
    """Beat This! grid for a full-mix file. Raises ImportError with install
    instructions when the optional package is absent. Checkpoint names are
    validated first so a typo fails fast instead of triggering a doomed
    auto-download; nothing is downloaded by this project itself."""
    problem = eb.validate_beat_checkpoint(checkpoint)
    if problem:
        raise ValueError(problem + "\n" + eb.BACKENDS["beat-this"].guidance)
    try:
        from beat_this.inference import File2Beats
    except ImportError as exc:
        raise ImportError(
            "Beat This! backend requested but 'beat_this' is not installed. "
            "Install the optional MIT-licensed package (weights are not bundled; "
            "note it pulls in torchaudio): "
            "pip install beat-this rotary-embedding-torch  "
            f"(checkpoint '{checkpoint}' downloads on first use). "
            f"Original error: {exc}"
        ) from exc
    if first_sound_sec is None:
        # Anchor bar 1 near the first audible sound, same -26dB rule as
        # the librosa path, so bar numbering is comparable across backends.
        mix, sr = load_mono(Path(audio_path), sr=22050)
        ref_rms = librosa.feature.rms(y=mix, frame_length=1024, hop_length=256)[0]
        ref_db = 20.0 * np.log10(ref_rms + 1e-10)
        audible = np.where(ref_db > (float(np.percentile(ref_db, 95)) - 26.0))[0]
        first_sound_sec = float(audible[0] * 256 / sr) if len(audible) else 0.0
    tracker = File2Beats(checkpoint_path=checkpoint, device=device, dbn=False)
    beats, downbeats = tracker(str(audio_path))
    grid = grid_from_beats_downbeats(beats, downbeats, beats_per_bar=beats_per_bar,
                                     first_sound_sec=first_sound_sec)
    grid["beat_backend"] = "beat-this"
    grid["beat_checkpoint"] = checkpoint
    try:
        from importlib.metadata import version as _pkg_version
        grid["beat_this_version"] = _pkg_version("beat-this")
    except Exception:
        grid["beat_this_version"] = None
    ckpt_path = Path(checkpoint).expanduser()
    if ckpt_path.exists():  # local offline checkpoint: pin its identity
        grid["beat_checkpoint_sha256"] = hashlib.sha256(
            ckpt_path.read_bytes()).hexdigest()
    return grid


def select_beat_grid(
    backend: str,
    librosa_grid_fn,
    beat_this_grid_fn,
    strict: bool = False,
) -> dict[str, Any]:
    """Backend dispatch. backend: librosa|beat-this|auto.

    - librosa: librosa grid only (default; Beat This! not called).
    - auto: librosa grid is PRIMARY; Beat This! runs only as a cross-
      check (beat_grid_cross_check). Measured small0 downbeat phase was
      +2 beats off on both test songs, so auto must not silently switch
      the grid source. Cross-check failure is recorded, never fatal.
    - beat-this: explicit opt-in, Beat This! grid is primary, librosa
      cross-checks it (warning on >1% BPM / >=1 beat phase disagreement).
      Failure falls back to librosa loudly, or propagates when
      strict=True."""
    if backend == "librosa":
        grid = librosa_grid_fn()
        grid.setdefault("beat_backend", "librosa")
        return grid
    if backend not in ("beat-this", "auto"):
        raise ValueError(f"Unknown beat backend '{backend}'")
    if backend == "auto":
        grid = librosa_grid_fn()
        grid["beat_backend"] = "librosa"
        try:
            secondary = beat_this_grid_fn()
        except Exception as exc:  # import, download or runtime failure
            print(f"[audio_prep] WARNING: Beat This! cross-check unavailable "
                  f"({exc}); librosa grid used without a second opinion.",
                  file=sys.stderr)
            grid["beat_cross_check"] = {"status": "unavailable",
                                        "error": str(exc), "warning": None}
            grid["beat_backend_fallback"] = (
                f"beat-this cross-check unavailable: {exc}")
            return grid
        check = beat_grid_cross_check(grid, secondary)
        grid["beat_cross_check"] = check
        if check["warning"]:
            print(f"[audio_prep] WARNING: {check['warning']}", file=sys.stderr)
        return grid
    # explicit beat-this
    try:
        grid = beat_this_grid_fn()
    except Exception as exc:  # import, download or runtime failure
        if strict:
            raise
        print(f"[audio_prep] WARNING: Beat This! backend unavailable ({exc}); "
              "falling back to librosa beat grid.", file=sys.stderr)
        grid = librosa_grid_fn()
        grid["beat_backend"] = "librosa"
        grid["beat_backend_fallback"] = f"beat-this unavailable: {exc}"
        return grid
    grid.setdefault("beat_backend", "beat-this")
    try:
        secondary = librosa_grid_fn()
    except Exception as exc:
        grid["beat_cross_check"] = {"status": "unavailable",
                                    "error": str(exc), "warning": None}
        return grid
    check = beat_grid_cross_check(grid, secondary,
                                  primary_name="beat-this",
                                  secondary_name="librosa")
    grid["beat_cross_check"] = check
    if check["warning"]:
        print(f"[audio_prep] WARNING: {check['warning']}", file=sys.stderr)
    return grid


def energy_mean_db(db_values: list[float]) -> float:
    """Energy-average of dB values: 10*log10(mean(10^(db/10))).

    Arithmetic dB averaging mislabels phrases SILENT: [-60,-60,-60,-20]
    averages to -50 (silent) while the energy mean is -26 (one loud bar
    is real content, e.g. a pickup/gradual entry)."""
    vals = [float(v) for v in db_values if v is not None]
    if not vals:
        return -80.0
    return round(float(10.0 * np.log10(np.mean(10.0 ** (np.array(vals) / 10.0)))), 1)


# Bump when analyze output semantics change (phrase features, grid
# fitting, ...) so stale prep reports are never silently reused.
PREP_CACHE_VERSION = 5  # + detune estimate in prep report


def _file_fingerprint(path: Path) -> list:
    try:
        st = Path(path).stat()
        return [str(Path(path).resolve()), st.st_size, int(st.st_mtime)]
    except OSError:
        return [str(path), None, None]


def prep_cache_path(audio_path: Path, stems: dict, params: dict) -> Path:
    """Cache file for an analyze() report, keyed by audio + stem file
    fingerprints (path/size/mtime) and every analysis parameter.
    analyze recomputes beat grid/key/phrases from scratch (~19s on a
    full song) even when stems are cached; the pipeline pays that on
    every run."""
    key_obj = {
        "version": PREP_CACHE_VERSION,
        "audio": _file_fingerprint(audio_path),
        "stems": {k: _file_fingerprint(Path(v))
                  for k, v in sorted((stems or {}).items())},
        "params": params,
    }
    fp = hashlib.sha1(json.dumps(key_obj, sort_keys=True).encode()).hexdigest()[:12]
    return CACHE_BASE / "prep" / f"{safe_slug(Path(audio_path).stem)}_{fp}.json"


def _load_prep_cache(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        rep = data.get("report") if isinstance(data, dict) else None
        if isinstance(rep, dict) and "beat_grid" in rep:
            rep = dict(rep)
            rep["prep_cached"] = True
            return rep
    except Exception:
        pass  # corrupt/foreign cache file -> recompute, never crash
    return None


def _save_prep_cache(path: Path, rep: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": PREP_CACHE_VERSION, "report": rep},
                                  ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        pass  # cache is an optimisation; failure must not fail analyze



def phrase_feature_vector(bar_vecs: list[np.ndarray],
                          p_bars: list[dict[str, Any]]) -> np.ndarray:
    """4-bar phrase feature: per-bar chroma (48 dims) + energy dims.

    Chroma alone grouped a whole same-chord-loop song into one phrase
    group (corn wave: drums absent -64dB for 16 bars, then -21dB —
    an obvious section change the map never showed). Appended dims:
    drums-present (binary, weight 1.5 — section-defining), scaled
    guitar/other energy (weight 0.75). Same-chroma phrases split when
    drums enter; dynamics wobble within a section does not."""
    vec = np.concatenate(bar_vecs) if bar_vecs else np.zeros(0)
    if len(vec) < 48:
        vec = np.pad(vec, (0, 48 - len(vec)))

    def scaled(db: float | None) -> float:
        if db is None:
            return 0.0
        return float(np.clip((db + 55.0) / 35.0, 0.0, 1.0))

    g_db = energy_mean_db([b["guitar_db"] for b in p_bars])
    o_db = (energy_mean_db([b["other_db"] for b in p_bars])
            if p_bars and p_bars[0]["other_db"] is not None else None)
    d_db = (energy_mean_db([b["drums_db"] for b in p_bars])
            if p_bars and p_bars[0]["drums_db"] is not None else None)
    drums_present = 1.0 if (d_db is not None and d_db > -35.0) else 0.0
    energy = np.array([1.5 * drums_present,
                       0.75 * scaled(g_db),
                       0.75 * scaled(o_db)])
    vec = np.concatenate([vec, energy])
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 1e-6 else vec

def analyze_song(
    audio_path: Path,
    stems_dir: Path | None = None,
    forced_bpm: float | None = None,
    beats_per_bar: int = 4,
    no_separate: bool = False,
    shifts: int = 1,
    overlap: float = 0.25,
    segment: float | None = None,
    backend: str = "demucs",
    beat_backend: str = "librosa",
    beat_checkpoint: str = "small0",
    beat_device: str = "cpu",
    beat_strict: bool = False,
    use_prep_cache: bool = True,
) -> dict[str, Any]:
    # Preflight before separation: a typo'd checkpoint must not cost a
    # Demucs run (or trigger a doomed checkpoint download).
    if beat_backend != "librosa":
        problem = eb.validate_beat_checkpoint(beat_checkpoint)
        if problem:
            raise ValueError(problem + "\n" + eb.BACKENDS["beat-this"].guidance)
    audio_path = audio_path.resolve()
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio not found: {audio_path}")

    stems: dict[str, str] = {}
    if stems_dir and (stems_dir / "manifest.json").exists():
        manifest = json.loads((stems_dir / "manifest.json").read_text(encoding="utf-8"))
        stems = manifest.get("stems", {})
    elif not no_separate:
        # First check if cached guitar/other/bass already exists; if drums missing we can still check if cache exists
        manifest = find_or_separate_stems(audio_path, stems=DEFAULT_STEMS,
                                          shifts=shifts, overlap=overlap,
                                          segment=segment, backend=backend)
        stems = manifest.get("stems", {})

    prep_params = {
        "forced_bpm": forced_bpm, "beats_per_bar": beats_per_bar,
        "no_separate": no_separate, "shifts": shifts, "overlap": overlap,
        "segment": segment, "backend": backend,
        "beat_backend": beat_backend, "beat_checkpoint": beat_checkpoint,
        "beat_device": beat_device, "beat_strict": beat_strict,
        "stems_dir": str(stems_dir) if stems_dir else None,
    }
    prep_path = prep_cache_path(audio_path, stems, prep_params)
    if use_prep_cache:
        cached_rep = _load_prep_cache(prep_path)
        if cached_rep is not None:
            return cached_rep

    sr = 22050
    mix_mono, _ = load_mono(audio_path, sr=sr)
    total_sec = len(mix_mono) / sr

    guitar_path = Path(stems["guitar"]) if "guitar" in stems and Path(stems["guitar"]).exists() else audio_path
    other_path = Path(stems["other"]) if "other" in stems and Path(stems["other"]).exists() else None
    bass_path = Path(stems["bass"]) if "bass" in stems and Path(stems["bass"]).exists() else None
    drums_path = Path(stems["drums"]) if "drums" in stems and Path(stems["drums"]).exists() else None

    guitar_mono, _ = load_mono(guitar_path, sr=sr)
    other_mono = load_mono(other_path, sr=sr)[0] if other_path else None
    bass_mono = load_mono(bass_path, sr=sr)[0] if bass_path else None
    drums_mono = load_mono(drums_path, sr=sr)[0] if drums_path else None

    # Prefer pure drums stem when drums are active (>=10s audible) to avoid rubato/bleed bias from drumless intros
    use_pure_drums = False
    if drums_mono is not None:
        d_rms = librosa.feature.rms(y=drums_mono, frame_length=2048, hop_length=512)[0]
        d_active_sec = float(np.sum(20.0 * np.log10(d_rms + 1e-10) > -45.0) * 512 / sr)
        use_pure_drums = d_active_sec >= 10.0

    rhythm_src = drums_mono[: len(mix_mono)] if (use_pure_drums and drums_mono is not None) else (
        (0.7 * drums_mono[: len(mix_mono)] + 0.3 * mix_mono[: len(drums_mono)]) if drums_mono is not None else mix_mono
    )
    def _librosa_grid() -> dict[str, Any]:
        return estimate_beat_grid(rhythm_src, sr=sr, forced_bpm=forced_bpm,
                                  beats_per_bar=beats_per_bar, audio_start_ref=guitar_mono)

    # Guitar first onset up front: the Beat This! anchor is placed near
    # the same first_sound the librosa path uses, so the two grids'
    # bar numbering (and the cross-check phase) are comparable.
    g_rms_arr = librosa.feature.rms(y=guitar_mono, frame_length=1024, hop_length=256)[0]
    g_db_arr = 20.0 * np.log10(g_rms_arr + 1e-10)
    g_aud = np.where(g_db_arr > (float(np.percentile(g_db_arr, 95)) - 26.0))[0]
    guitar_start_sec = round(float(g_aud[0] * 256 / sr), 4) if len(g_aud) else 0.0

    if forced_bpm is not None or beat_backend == "librosa":
        # A forced BPM is an explicit user override; the model backend would
        # only fight it, so it is skipped (and that is recorded).
        grid = _librosa_grid()
        grid["beat_backend"] = "librosa"
        if forced_bpm is not None and beat_backend != "librosa":
            grid["beat_backend_fallback"] = "forced --bpm overrides beat backend"
    else:
        # Beat This! is trained on full mixes, not isolated stems.
        grid = select_beat_grid(
            beat_backend, _librosa_grid,
            lambda: estimate_beat_grid_beat_this(
                audio_path, beats_per_bar=beats_per_bar,
                checkpoint=beat_checkpoint, device=beat_device,
                first_sound_sec=guitar_start_sec),
            strict=beat_strict)

    grid["guitar_start_sec"] = guitar_start_sec
    grid.setdefault("first_sound_sec", grid["guitar_start_sec"])
    if (grid.get("beat_backend") == "beat-this"
            and grid["guitar_start_sec"] < grid["first_downbeat_sec"] - grid["beat_dur_sec"]):
        grid["first_downbeat_warning"] = (
            "guitar starts >1 beat before first_downbeat: first downbeat "
            "may be a pickup/bar-2 anchor, check bar numbering")
    if grid.get("beat_backend") == "beat-this":
        grid["bpm_source"] = f"beat_this_{beat_checkpoint}"
    else:
        grid["bpm_source"] = "drums_active_linear_fit" if use_pure_drums else "mix_linear_fit"

    # Harmonic chroma from guitar + bass
    chroma_g = librosa.feature.chroma_cqt(y=guitar_mono, sr=sr, hop_length=512)
    if bass_mono is not None:
        chroma_b = librosa.feature.chroma_cqt(y=bass_mono[: len(guitar_mono)], sr=sr, hop_length=512)
        min_f = min(chroma_g.shape[1], chroma_b.shape[1])
        chroma_hb = 0.65 * chroma_g[:, :min_f] + 0.35 * chroma_b[:, :min_f]
    else:
        chroma_hb = chroma_g

    key_info = estimate_key(np.mean(chroma_hb, axis=1))

    # Detect lowest significant guitar pitch (tuning check!)
    cqt_mag = np.abs(librosa.cqt(y=guitar_mono, sr=sr, hop_length=1024, fmin=librosa.note_to_hz("C2"), n_bins=48, bins_per_octave=12))
    bin_energy = np.percentile(cqt_mag, 92, axis=1)
    max_e = float(np.max(bin_energy) + 1e-9)
    active_bins = np.where(bin_energy > max_e * 0.25)[0]
    lowest_midi = int(36 + active_bins[0]) if len(active_bins) else 40
    tuning_hint = "standard (E2=40)"
    if lowest_midi == 39:
        tuning_hint = "Possible Eb Standard (lowest ~Eb2)"
    elif lowest_midi == 38:
        tuning_hint = "Possible Drop D or D Standard (lowest ~D2)"
    elif lowest_midi < 38:
        tuning_hint = f"Possible Downtuned (lowest MIDI {lowest_midi}, {librosa.midi_to_note(lowest_midi)})"

    # Global detune (cents vs A440) on the guitar stem (mix fallback):
    # front-end counterpart of verify's TUNING warning; warn-only here,
    # correction is opt-in via transcribe --detune-cents. Bass is a
    # cross-check only (it can sit a few cents off the guitar).
    detune = estimate_detune(guitar_mono, sr=sr)
    detune["source"] = "guitar_stem" if "guitar" in stems else "mix"
    if bass_mono is not None:
        bass_det = estimate_detune(bass_mono[: len(guitar_mono)], sr=sr)
        detune["bass_cents"] = bass_det["cents"]
        detune["bass_confidence"] = bass_det["confidence"]

    # Per-bar analysis: chords, RMS of guitar/other/bass/drums, and 4-bar phrase clustering
    chord_names, chord_mat = build_chord_templates()
    bar_dur = grid["bar_dur_sec"]
    t0 = grid["first_downbeat_sec"]
    n_bars = int(max(1, np.floor((total_sec - t0) / bar_dur)))
    fps = sr / 512.0

    bars_summary: list[dict[str, Any]] = []
    bar_vectors: list[np.ndarray] = []

    def rms_db(arr: np.ndarray | None, a: float, b: float) -> float | None:
        if arr is None:
            return None
        i0, i1 = max(0, int(a * sr)), min(len(arr), int(b * sr))
        if i1 <= i0:
            return -80.0
        val = float(np.sqrt(np.mean(arr[i0:i1] ** 2)) + 1e-10)
        return round(20.0 * np.log10(val), 1)

    for bar_idx in range(n_bars):
        b_start = t0 + bar_idx * bar_dur
        b_end = min(total_sec, b_start + bar_dur)
        f0, f1 = int(b_start * fps), max(int(b_start * fps) + 1, int(b_end * fps))
        f1 = min(f1, chroma_hb.shape[1])
        c_bar = np.mean(chroma_hb[:, f0:f1], axis=1) if f1 > f0 else np.zeros(12)
        c_norm = c_bar / (np.linalg.norm(c_bar) + 1e-9)
        sims = chord_mat @ c_norm
        best_c = int(np.argmax(sims))
        g_rms = rms_db(guitar_mono, b_start, b_end) or -80.0
        o_rms = rms_db(other_mono, b_start, b_end)
        b_rms = rms_db(bass_mono, b_start, b_end)
        d_rms = rms_db(drums_mono, b_start, b_end)
        chord_label = chord_names[best_c] if g_rms > -42.0 else "N.C."
        bar_vectors.append(c_norm if g_rms > -42.0 else np.zeros(12))
        bars_summary.append({
            "bar": bar_idx + 1,
            "start_sec": round(b_start, 2),
            "end_sec": round(b_end, 2),
            "chord": chord_label,
            "chord_conf": round(float(sims[best_c]), 2),
            "guitar_db": g_rms,
            "other_db": o_rms,
            "bass_db": b_rms,
            "drums_db": d_rms,
        })

    # Group into 4-bar phrases and cluster repeating phrases by cosine similarity
    phrases: list[dict[str, Any]] = []
    phrase_vecs: list[np.ndarray] = []
    for p_start in range(0, n_bars, 4):
        p_bars = bars_summary[p_start : p_start + 4]
        vec = phrase_feature_vector(
            [bar_vectors[i] for i in range(p_start, min(n_bars, p_start + 4))],
            p_bars)
        phrase_vecs.append(vec)
        avg_g = energy_mean_db([b["guitar_db"] for b in p_bars])
        avg_o = energy_mean_db([b["other_db"] for b in p_bars]) if p_bars[0]["other_db"] is not None else None
        avg_d = energy_mean_db([b["drums_db"] for b in p_bars]) if p_bars[0]["drums_db"] is not None else None
        phrases.append({
            "bars": f"{p_bars[0]['bar']}-{p_bars[-1]['bar']}",
            "time": f"{fmt_mmss(p_bars[0]['start_sec'])}-{fmt_mmss(p_bars[-1]['end_sec'])}",
            "start_sec": p_bars[0]["start_sec"],
            "end_sec": p_bars[-1]["end_sec"],
            "chords": [b["chord"] for b in p_bars],
            "guitar_db": avg_g,
            "other_db": avg_o,
            "drums_db": avg_d,
            "label": "SILENT" if avg_g < -40.0 else "",
        })

    # Assign phrase pattern labels (A, B, C, ...) via greedy similarity clustering (>0.86)
    prototypes: list[tuple[str, np.ndarray]] = []
    alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for p, vec in zip(phrases, phrase_vecs):
        if p["label"] == "SILENT" or np.linalg.norm(vec) < 1e-6:
            continue
        matched = None
        for lbl, proto in prototypes:
            if float(np.dot(vec, proto)) >= 0.86:
                matched = lbl
                break
        if matched is None:
            lbl = alpha[len(prototypes)] if len(prototypes) < len(alpha) else f"P{len(prototypes)+1}"
            prototypes.append((lbl, vec))
            p["label"] = lbl
        else:
            p["label"] = matched

    # Check if `other.wav` carries significant guitar-band energy
    other_bleed_warning = False
    if other_mono is not None:
        g_all = float(np.sqrt(np.mean(guitar_mono**2)) + 1e-10)
        o_all = float(np.sqrt(np.mean(other_mono**2)) + 1e-10)
        if o_all > g_all * 0.55:
            other_bleed_warning = True

    try:
        guitar_stereo, _ = load_stereo(guitar_path, sr=sr)
        stereo_info = stereo_pan_report(guitar_stereo, sr)
        if stereo_info.get("channels") == 2:
            stereo_info["windows4"] = stereo_window_report(
                guitar_stereo, sr, bpm=float(grid["bpm"]),
                offset_sec=float(grid["first_downbeat_sec"]),
                beats_per_bar=beats_per_bar)
            stereo_info["strong_windows"] = [
                w["bars"] for w in stereo_info["windows4"]
                if w["stereo_strong"]]
    except Exception:
        stereo_info = {"channels": 1}

    rep = {
        "stereo_guitar": stereo_info,
        "source_file": str(audio_path),
        "duration_sec": round(total_sec, 2),
        "stems": stems,
        "beat_grid": grid,
        "key": key_info,
        "lowest_guitar_midi": lowest_midi,
        "lowest_guitar_note": librosa.midi_to_note(lowest_midi),
        "tuning_hint": tuning_hint,
        "detune": detune,
        "other_bleed_warning": other_bleed_warning,
        "phrases_4bar": phrases,
        "bars": bars_summary,
        "prep_cached": False,
    }
    if use_prep_cache:
        _save_prep_cache(prep_path, rep)
    return rep


def print_prep_report(rep: dict[str, Any]) -> None:
    g = rep["beat_grid"]
    k = rep["key"]
    print(f"=== Guitar Tab Prep Report: {Path(rep['source_file']).name} ({rep['duration_sec']}s) ===")
    print(
        f"[Beat Grid] BPM: {g['bpm']} (rounded: {g['bpm_rounded']}, half={g['half_bpm']}, double={g['double_bpm']}) | "
        f"Candidates: {g['candidate_bpms']}"
    )
    print(
        f"            First Downbeat: {g['first_downbeat_sec']}s (Guitar start: {g.get('guitar_start_sec', g.get('first_sound_sec', 0.0))}s) | "
        f"Bar={g['bar_dur_sec']}s ({g['beats_per_bar']}/4) | "
        f"Stability: {g['tempo_stability']} (jitter={g['tempo_jitter_ms']}ms, src={g.get('bpm_source', 'auto')})"
    )
    print(f"[Key & Tuning] Key: {k['best_key']} (r={k['confidence']}) | Top: {[c['key'] for c in k['top_candidates']]}")
    print(f"               Lowest guitar note: {rep['lowest_guitar_note']} (MIDI {rep['lowest_guitar_midi']}) -> {rep['tuning_hint']}")
    det = rep.get("detune") or {}
    if det.get("cents") is not None:
        bass_txt = (f", bass {det['bass_cents']:+.0f}c"
                    if det.get("bass_cents") is not None else "")
        print(f"[Detune] {det['cents']:+.0f} cents vs A440 ({det.get('source', 'guitar_stem')}, "
              f"conf {det.get('confidence')}, CQT check {det.get('cqt_cents')}c{bass_txt})")
        if det.get("warning"):
            print(f"  [!] DETUNE WARNING: {det['warning']}")
        elif det.get("note"):
            print(f"  [i] {det['note']}")
    st = rep.get("stereo_guitar", {})
    if st.get("channels") == 2:
        print(f"[Stereo] L {st['rms_left_db']}dB R {st['rms_right_db']}dB balance {st['balance_db']}dB corr {st['lr_correlation']} side/mid {st['side_to_mid_db']}dB -> {st['hint']}")
    if rep["other_bleed_warning"]:
        print("  [!] WARNING: other.wav has strong energy relative to guitar.wav — inspect/listen to other.wav for leaked lead/distorted guitar!")

    print("\n[4-Bar Phrase Map & Repeating Structure]")
    print(f"{'Grp':<4} | {'Bars':<7} | {'Time':<15} | {'Gtr dB':>6} | {'Oth dB':>6} | {'Drm dB':>6} | Chords (4 bars)")
    print("-" * 82)
    for p in rep["phrases_4bar"]:
        o_str = f"{p['other_db']:>6.1f}" if p["other_db"] is not None else "   n/a"
        d_str = f"{p['drums_db']:>6.1f}" if p["drums_db"] is not None else "   n/a"
        ch = " | ".join(f"{c:<4}" for c in p["chords"])
        print(f"{p['label']:<4} | {p['bars']:<7} | {p['time']:<15} | {p['guitar_db']:>6.1f} | {o_str} | {d_str} | {ch}")


def cmd_listen(args: argparse.Namespace) -> int:
    """Create a compact <=35s 22kHz WAV preview with optional pitch-preserving slowdown & click track."""
    src = Path(args.audio)
    start = parse_timestamp(args.start) or 0.0
    end = parse_timestamp(args.end)
    dur = args.duration if end is None else max(1.0, end - start)
    # Cap raw source duration so even after slowdown output stays <= 35s (~3MB)
    speed = float(args.speed)
    if speed <= 0.25 or speed > 2.0:
        raise ValueError("--speed must be in (0.25, 2.0]")
    max_src_dur = 34.0 * speed
    if dur > max_src_dur:
        dur = max_src_dur

    sr = 22050
    y, _ = load_mono(src, sr=sr, start=start, end=start + dur)

    # Optional blend with secondary stem (e.g. other.wav or bass.wav)
    if args.mix_with:
        y2, _ = load_mono(Path(args.mix_with), sr=sr, start=start, end=start + dur)
        m = min(len(y), len(y2))
        y = y[:m] + float(args.mix_gain) * y2[:m]

    # Optional metronome click overlay (aligned to original timeline before time-stretch!)
    if args.click_bpm:
        bpm = float(args.click_bpm)
        offset = float(args.click_offset or 0.0)
        bpb = int(args.beats_per_bar)
        beat_dur = 60.0 / bpm
        # Find all beats in [start, start + dur]
        first_k = int(np.ceil((start - offset) / beat_dur))
        click_track = np.zeros_like(y)
        # Generate short woodblock pings (1200Hz downbeat, 800Hz other beats)
        click_len = int(0.025 * sr)
        t_c = np.arange(click_len) / sr
        env = np.exp(-t_c * 140.0)
        hi_ping = (0.35 * np.sin(2 * np.pi * 1400 * t_c) * env).astype(np.float32)
        lo_ping = (0.22 * np.sin(2 * np.pi * 900 * t_c) * env).astype(np.float32)
        k = first_k
        while True:
            t_beat = offset + k * beat_dur
            if t_beat >= start + dur:
                break
            idx = int((t_beat - start) * sr)
            if 0 <= idx < len(click_track):
                ping = hi_ping if (k % bpb == 0) else lo_ping
                end_idx = min(len(click_track), idx + len(ping))
                click_track[idx:end_idx] += ping[: end_idx - idx]
            k += 1
        y = y + click_track

    if abs(speed - 1.0) > 1e-3:
        y = librosa.effects.time_stretch(y, rate=speed)

    peak = float(np.max(np.abs(y)) + 1e-9)
    if peak > 0.95:
        y = y * (0.95 / peak)

    if args.out:
        out_path = Path(args.out)
    else:
        spd_tag = f"_x{int(round(speed * 100))}" if abs(speed - 1.0) > 1e-3 else ""
        clk_tag = "_click" if args.click_bpm else ""
        out_path = TAB_CACHE_ROOT / "previews" / f"{safe_slug(src.stem)}_{int(start)}s_{int(start + dur)}s{spd_tag}{clk_tag}.wav"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), y, sr, subtype="PCM_16")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(json.dumps({
        "preview_wav": str(out_path),
        "source_start_sec": round(start, 2),
        "source_duration_sec": round(dur, 2),
        "speed": speed,
        "output_duration_sec": round(len(y) / sr, 2),
        "size_mb": round(size_mb, 2),
    }, ensure_ascii=False))
    return 0


def _parse_bar_list(spec: str) -> list[int]:
    bars: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            bars.extend(range(int(a), int(b) + 1))
        else:
            bars.append(int(part))
    return sorted(set(bars))


HARMONIC_PROFILES = {
    # (semitone offset, weight) per harmonic. Experiments on 《如常》 showed
    # the profile acts as spectral smoothing/regularisation, not timbre
    # matching: the 1/k "geom" decay beat clean/distorted as a default, and
    # the literal "distorted" profile did not help distorted sections.
    "geom": [(s, 1.0 / (i + 1)) for i, s in enumerate([0, 12, 19, 24, 28, 31, 34, 36])],
    "clean": [(0, 1.0), (12, 0.72), (19, 0.42), (24, 0.28)],
    "distorted": [(0, 1.0), (12, 0.85), (19, 0.68), (24, 0.52), (28, 0.38), (31, 0.26)],
}

# Chord-quality complexity prior: extended qualities must earn their extra
# notes with extra spectral evidence, otherwise wide templates (m11 etc.)
# steal cosine-similarity mass from plain triads. Core qualities are exempt.
CORE_QUALITIES = {"5", "maj", "min"}
_HEAVY_EXTENDED_QUALITIES = {"m11", "7sus4"}


def quality_prior_factor(quality: str, lam: float = 0.1) -> float:
    """Multiplicative prior for a chord quality (lam~0.1 calibrated)."""
    if quality in CORE_QUALITIES or quality.startswith("custom") or lam <= 0:
        return 1.0
    if quality in _HEAVY_EXTENDED_QUALITIES:
        return max(0.0, 1.0 - 1.6 * lam)
    return max(0.0, 1.0 - lam)


def bass_pc_energy(b_avg: np.ndarray, fmin_midi: int = 28) -> np.ndarray:
    """Pitch-class energy from a bass CQT whose lowest bin is ``fmin_midi``.

    The bass CQT starts at E1 (MIDI 28, pc=4); bin i is pc (fmin_midi+i)%12.
    Aggregating b_avg[pc::12] without that offset shifts every root by
    +4 semitones (measured root accuracy 2% vs 50% corrected).
    """
    pc_energy = np.zeros(12, dtype=np.float64)
    for i, val in enumerate(np.asarray(b_avg, dtype=np.float64)):
        pc_energy[(fmin_midi + i) % 12] += val
    return pc_energy


def probe_confidence(margin: float, raw_score_pct: float) -> str:
    """Three-tier confidence from the deduped top1-top2 margin.

    Calibrated on 《如常》: margin<1 was right <7% of the time, 1-4 means
    "report the candidate set", >=4 with raw score>=55 was ~79% exact.
    """
    if margin < 1.0:
        return "undecidable"
    if margin >= 4.0 and raw_score_pct >= 55.0:
        return "trustworthy"
    return "candidate_set"


_TEMPLATE_CACHE: dict[tuple, np.ndarray] = {}


def _harmonic_template_48(midis: list[int], fmin_midi: int = 40, n_bins: int = 48,
                          profile: str = "geom") -> np.ndarray:
    """Build idealized guitar harmonic spectrum template across 48 semitones
    (cached: scoring a whole bank per bar otherwise rebuilds ~600 templates)."""
    key = (tuple(midis), fmin_midi, n_bins, profile)
    cached = _TEMPLATE_CACHE.get(key)
    if cached is not None:
        return cached
    vec = np.zeros(n_bins, dtype=np.float64)
    for m in midis:
        for h_semi, w in HARMONIC_PROFILES.get(profile, HARMONIC_PROFILES["geom"]):
            idx = (m + h_semi) - fmin_midi
            if 0 <= idx < n_bins:
                vec[idx] += w
    norm = np.linalg.norm(vec)
    vec = vec / norm if norm > 1e-9 else vec
    _TEMPLATE_CACHE[key] = vec
    return vec


def _build_exact_octave_chord_bank(root_filter: str | None = None,
                                   bank: str = "full") -> list[dict[str, Any]]:
    """Generate exact-octave GUITAR voicing templates: CAGED open shapes,
    E/A-shape barres, power chords and drop-2 voicings (not piano close
    position). Intervals are relative to the root, low register.

    ``bank="core"`` keeps only maj/min/5 (best exact rate on triad-heavy
    songs); ``bank="full"`` (default) keeps extended qualities, which are
    held in check by the quality-complexity prior at scoring time. Each
    entry carries an explicit ``root_pc``/``quality`` so scoring never has
    to guess the root from the lowest note (wrong for inversions).
    Note: maj/min have no drop2 shape here -- [0,11,16,19]/[0,10,15,19]
    are maj7/m7 voicings and live under those qualities only.
    """
    # quality -> list of (shape_name, intervals_from_root)
    qualities: dict[str, list[tuple[str, list[int]]]] = {
        "5": [("power", [0, 7, 12]), ("power+oct", [0, 7, 12, 19])],
        "maj": [("open/E-barre", [0, 7, 12, 16, 19, 24]),
                ("A-barre", [0, 7, 12, 16, 19]),
                ("triad", [0, 4, 7, 12])],
        "min": [("open/E-barre", [0, 7, 12, 15, 19, 24]),
                ("A-barre", [0, 7, 12, 15, 19]),
                ("triad", [0, 3, 7, 12])],
        "7": [("E-barre", [0, 7, 10, 16, 19, 24]), ("A-barre", [0, 7, 10, 16, 19]),
              ("drop2", [0, 10, 16, 19])],
        "m7": [("E-barre", [0, 7, 10, 15, 19, 24]), ("A-barre", [0, 7, 10, 15, 19]),
               ("drop2", [0, 10, 15, 19])],
        "maj7": [("open", [0, 7, 11, 16, 19, 24]), ("drop2", [0, 11, 16, 19])],
        "sus4": [("open", [0, 7, 12, 17, 19, 24]), ("barre", [0, 7, 12, 17, 19])],
        "sus2": [("open", [0, 7, 14, 19, 24]), ("add9-shape", [0, 7, 14, 19])],
        "add9": [("open", [0, 7, 14, 16, 19, 24])],
        "6": [("open", [0, 7, 9, 16, 19, 24])],
        "m11": [("open", [0, 7, 10, 15, 17, 24])],
        "7sus4": [("barre", [0, 7, 10, 17, 19])],
    }
    roots_allowed: set[int] | None = None
    if root_filter:
        roots_allowed = set()
        for tok in root_filter.split(","):
            tok = tok.strip().replace("♯", "#").replace("♭", "b")
            enh = {"Db": "C#", "D#": "Eb", "Gb": "F#", "G#": "Ab", "A#": "Bb"}
            tok = enh.get(tok, tok)
            if tok in NOTE_NAMES:
                roots_allowed.add(NOTE_NAMES.index(tok))

    if bank == "core":
        qualities = {q: s for q, s in qualities.items() if q in CORE_QUALITIES}
    entries: list[dict[str, Any]] = []
    for r_pc in range(12):
        if roots_allowed is not None and r_pc not in roots_allowed:
            continue
        r_name = NOTE_NAMES[r_pc]
        low_root = 40 + ((r_pc - 4) % 12)
        high_root = low_root + 12
        for q_name, shapes in qualities.items():
            seen: set[tuple[int, ...]] = set()
            for shape_name, ivs in shapes:
                for reg, root in (("low", low_root), ("high", high_root)):
                    midis = tuple(root + iv for iv in ivs)
                    if midis in seen:
                        continue
                    seen.add(midis)
                    entries.append({
                        "label": f"{r_name}{q_name} {shape_name} ({reg}, root={NOTE_NAMES[root % 12]}{root // 12 - 1})",
                        "chord": f"{r_name}{q_name}",
                        "root_pc": r_pc,
                        "quality": q_name,
                        "midis": list(midis),
                    })
    return entries


def score_chord_bank(avg_spec: np.ndarray, entries: list[dict[str, Any]],
                     profile: str = "geom",
                     bass_dist: np.ndarray | None = None,
                     bass_weight: float = 0.2,
                     quality_lambda: float = 0.1) -> list[dict[str, Any]]:
    """Score voicing templates against a mean 48-bin spectrum.

    Applies the quality-complexity prior and, when ``bass_dist`` (12-dim,
    max-normalised pitch-class distribution from the bass stem) is given,
    a soft root prior ``score *= 1 + bass_weight * bass_dist[root_pc]``
    (w=0.2 calibrated; a hard argmax prior over-shoots). Results are
    deduplicated by (root_pc, quality), keeping the best voicing, so the
    top list / margin are meaningful. ``raw_score_pct`` is the unadjusted
    cosine x100 used for confidence gating.
    """
    avg_norm = avg_spec / (np.linalg.norm(avg_spec) + 1e-9)
    if not entries:
        return []
    matrix = np.stack([_harmonic_template_48(e["midis"], profile=profile)
                       for e in entries])
    raw_scores = (matrix @ avg_norm) * 100.0
    factors = np.array([quality_prior_factor(e["quality"], quality_lambda)
                        for e in entries])
    if bass_dist is not None and bass_weight > 0:
        factors = factors * (1.0 + bass_weight
                             * np.asarray(bass_dist, dtype=np.float64)[
                                 [e["root_pc"] for e in entries]])
    scores = raw_scores * factors
    best: dict[tuple[int, str], dict[str, Any]] = {}
    for entry, raw, score in zip(entries, raw_scores, scores):
        key = (entry["root_pc"], entry["quality"])
        if key not in best or score > best[key]["_score"]:
            best[key] = {
                "chord": entry["chord"],
                "voicing": entry["label"],
                "root_pc": entry["root_pc"],
                "quality": entry["quality"],
                "midis": entry["midis"],
                "score_pct": round(float(score), 1),
                "raw_score_pct": round(float(raw), 1),
                "_score": float(score),
            }
    ranked = sorted(best.values(), key=lambda x: x["_score"], reverse=True)
    for cand in ranked:
        del cand["_score"]
        cand["notes"] = [f"{NOTE_NAMES[m % 12]}{m // 12 - 1}" for m in cand["midis"]]
    return ranked


def segment_cqt_mean(path: Path, intervals: list[tuple[float, float]],
                     sr: int = 22050, hop: int = 256,
                     fmin_hz: float = 82.41, n_bins: int = 48,
                     pad_sec: float = 0.75) -> np.ndarray | None:
    """Mean CQT spectrum over ``intervals`` loading ONLY those spans
    (plus ``pad_sec`` context each side for CQT edge effects, trimmed
    back off before averaging).

    chord-probe used to load + CQT the whole file to inspect one bar
    (186s song, 1 bar: 8.6s). Pooling repeating bars (3,7,11,15) now
    loads each bar separately instead of the whole span between them.
    Returns None when no interval overlaps the audio."""
    vecs = []
    for start, end in intervals:
        if end <= 0:
            continue
        load_start = max(0.0, start - pad_sec)
        y, _ = load_mono(Path(path), sr=sr, start=load_start,
                         end=end + pad_sec)
        if len(y) < hop * 2:
            continue
        C = np.abs(librosa.cqt(y=y, sr=sr, hop_length=hop, fmin=fmin_hz,
                               n_bins=n_bins, bins_per_octave=12))
        offset = start - load_start  # seconds of pad actually present
        f0 = max(0, int(librosa.time_to_frames(offset, sr=sr, hop_length=hop)))
        f1 = min(C.shape[1],
                 max(f0 + 1, int(librosa.time_to_frames(
                     offset + (end - start), sr=sr, hop_length=hop))))
        if f0 < C.shape[1]:
            vecs.append(np.mean(C[:, f0:f1], axis=1))
    if not vecs:
        return None
    return np.mean(vecs, axis=0)


def cmd_chord_probe(args: argparse.Namespace) -> int:
    """Average 48-bin exact-octave CQT across repeating bar(s) to disambiguate chord quality & octave."""
    src = Path(args.audio)
    sr = 22050
    bpm = float(args.bpm)
    bpb = int(args.beats_per_bar)
    beat_dur = 60.0 / bpm
    bar_dur = beat_dur * bpb
    t0 = float(args.bar1_offset)
    bars = _parse_bar_list(args.bars)
    if not bars:
        raise ValueError("Provide at least one bar via --bars (e.g. '3,7,11,15' or '17')")

    b_from, b_to = 0.0, float(bpb)
    if args.beat_range:
        parts = args.beat_range.split("-")
        b_from, b_to = float(parts[0]), float(parts[1])

    hop = 256
    note_names_48 = [f"{NOTE_NAMES[(40 + i) % 12]}{(40 + i) // 12 - 1}" for i in range(48)]

    beat_times = None
    if getattr(args, "beat_times", None):
        bt_data = json.loads(Path(args.beat_times).read_text(encoding="utf-8"))
        if isinstance(bt_data, dict):
            bt_data = bt_data.get("beat_grid", {}).get("beat_times") or bt_data.get("beat_times")
        beat_times = [float(x) for x in bt_data] if bt_data else None

    def beat_to_sec(beat_float: float) -> float:
        # Piecewise-linear mapping via tracked beats; beat 0 = bar1 beat1.
        if beat_times and len(beat_times) >= 4:
            return float(np.interp(beat_float, np.arange(len(beat_times), dtype=float),
                                   np.asarray(beat_times, dtype=float)))
        return t0 + beat_float * beat_dur

    intervals = [(beat_to_sec((b - 1) * bpb + b_from),
                  beat_to_sec((b - 1) * bpb + b_to)) for b in bars]
    avg_spec = segment_cqt_mean(src, intervals, sr=sr, hop=hop,
                                fmin_hz=librosa.note_to_hz("E2"), n_bins=48)
    if avg_spec is None:
        raise ValueError("Selected bars are out of audio bounds; check --bar1-offset and --bpm.")

    # Top individual MIDI pitches present
    top_idx = np.argsort(avg_spec)[::-1][:10]
    top_pitches = [
        {"note": note_names_48[i], "midi": int(40 + i), "amp": round(float(avg_spec[i]), 2)}
        for i in top_idx if avg_spec[i] >= float(np.max(avg_spec)) * 0.25
    ]

    bank_name = getattr(args, "bank", "full")
    bank = _build_exact_octave_chord_bank(root_filter=args.roots, bank=bank_name)
    # Optional custom voicing candidates: e.g. "Asus4_custom:45,50,52,57;Gadd9_hi:55,62,69"
    if args.custom:
        for idx, item in enumerate(args.custom.split(";")):
            item = item.strip()
            if ":" in item:
                lbl, mstr = item.split(":", 1)
                ms = [int(x.strip()) for x in mstr.split(",") if x.strip()]
                if ms:
                    bank.append({"label": f"[custom] {lbl.strip()}",
                                 "chord": lbl.strip(), "root_pc": ms[0] % 12,
                                 # unique quality key so customs never dedupe away
                                 "quality": f"custom{idx}", "midis": ms})

    # Optional bass-root prior: soft pitch-class distribution from bass.wav
    # (bass often plays fifths/pedals, so a hard argmax lock over-shoots).
    bass_root_pc = None
    bass_dist = None
    if getattr(args, "bass_audio", None):
        b_avg = segment_cqt_mean(Path(args.bass_audio), intervals, sr=sr,
                                 hop=hop, fmin_hz=librosa.note_to_hz("E1"),
                                 n_bins=36)
        if b_avg is not None:
            # Bass CQT fmin=E1 (MIDI 28): bin i is pc (28+i)%12, not i%12.
            pc_energy = bass_pc_energy(b_avg, fmin_midi=28)
            bass_root_pc = int(np.argmax(pc_energy))
            bass_dist = pc_energy / (float(np.max(pc_energy)) + 1e-9)

    profile = getattr(args, "harmonic_profile", "geom")
    bass_weight = float(getattr(args, "bass_weight", 0.2))
    quality_lambda = float(getattr(args, "quality_lambda", 0.1))
    scored = score_chord_bank(avg_spec, bank, profile=profile,
                              bass_dist=bass_dist, bass_weight=bass_weight,
                              quality_lambda=quality_lambda)
    top_k = scored[: int(args.top)]
    margin = round(top_k[0]["score_pct"] - top_k[1]["score_pct"], 1) if len(top_k) >= 2 else None
    confidence = (probe_confidence(margin, top_k[0]["raw_score_pct"])
                  if margin is not None and top_k else "undecidable")

    result = {
        "audio": str(src),
        "bars": bars,
        "beat_range": f"{b_from}-{b_to}",
        "bpm": bpm,
        "bar1_offset_sec": t0,
        "top_pitches": top_pitches,
        "top_chords": top_k,
        "margin": margin,
        "confidence": confidence,
        "bass_root_pc": bass_root_pc,
        "bass_pc_distribution": ([round(float(x), 3) for x in bass_dist]
                                 if bass_dist is not None else None),
        "bass_weight": bass_weight if bass_dist is not None else None,
        "bank": bank_name,
        "quality_lambda": quality_lambda,
        "harmonic_profile": profile,
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"=== Exact-Octave Chord Probe: {src.name} | Bars {bars} (beats {b_from}-{b_to} @ {bpm} BPM) ===")
        p_str = "  ".join(f"{p['note']}({p['midi']}):{p['amp']}" for p in top_pitches[:8])
        print(f"  Strongest Pitches : {p_str}")
        print(f"  Margin (deduped top1-top2): {margin} -> confidence: {confidence}"
              + ("  [margin<1: do not trust top1; widen window / pool bars / check bass root]"
                 if confidence == "undecidable" else ""))
        print("  Top Chords (deduped by root+quality, best voicing shown):")
        for r in top_k:
            print(f"    {r['score_pct']:>5.1f}% (raw {r['raw_score_pct']:>5.1f}) | {r['voicing']:<38s} | {r['notes']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Audio prep, stem separation, beat/key/chord analysis, chord-probe & slow-down preview for ai-guitar-tab")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sep = sub.add_parser("separate", help="Isolate guitar/bass/drums/other stems via Demucs (htdemucs_6s) with disk cache")
    p_sep.add_argument("audio", help="Path to source song (.flac, .mp3, .wav, .mp4)")
    p_sep.add_argument("--model", default="htdemucs_6s", help="Demucs model (default: htdemucs_6s)")
    p_sep.add_argument("--stems", default=DEFAULT_STEMS,
                       help="Comma-separated stems to save, or 'all' for all 6 "
                            "(default: guitar,other,bass,drums — same set analyze/pipeline "
                            "caches, so a cached song is not re-separated)")
    p_sep.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p_sep.add_argument("--segment", type=float, default=None,
                       help="Chunk segment length in seconds (default: model native, 7.8s for htdemucs_6s)")
    p_sep.add_argument("--shifts", type=int, default=1,
                       help="Demucs test-time shift augmentation passes (default 1; 2 = 2x cost, no measured gain)")
    p_sep.add_argument("--overlap", type=float, default=0.25,
                       help="Demucs chunk overlap fraction (default 0.25; 0.5 ~1.7x cost, marginal gain)")
    p_sep.add_argument("--no-cache", action="store_true", help="Force re-separation ignoring cache")
    p_sep.add_argument("--backend", default="auto",
                       choices=["auto", "roformer-cascade", "demucs", "external"],
                       help="auto (default): roformer-cascade (Kim -> BS-RoFormer-SW) when CUDA + audio-separator are available, else demucs; "
                            "external = AI_GUITAR_TAB_SEPARATOR_CMD template, no bundled weights")

    p_ana = sub.add_parser("analyze", help="Separate (cached) and analyze BPM, beat grid, key, chords & structure")
    p_ana.add_argument("audio", help="Path to source song (.flac, .mp3, .wav)")
    p_ana.add_argument("--stems-dir", help="Optional existing Demucs/RoFormer stems cache directory")
    p_ana.add_argument("--bpm", type=float, help="Override BPM instead of auto-detecting")
    p_ana.add_argument("--beats-per-bar", type=int, default=4, help="Time signature numerator (default: 4)")
    p_ana.add_argument("--no-separate", action="store_true", help="Analyze input audio directly without separation")
    p_ana.add_argument("--backend", default="auto",
                       choices=["auto", "roformer-cascade", "demucs", "external"],
                       help="Separation backend (default: auto -> roformer-cascade on CUDA with audio-separator, else demucs)")
    p_ana.add_argument("--shifts", type=int, default=1, help="Demucs shifts (separation cache key includes it)")
    p_ana.add_argument("--overlap", type=float, default=0.25, help="Demucs overlap (separation cache key includes it)")
    p_ana.add_argument("--segment", type=float, default=None, help="Demucs segment seconds (default: model native)")
    p_ana.add_argument("--beat-backend", default="librosa", choices=["librosa", "beat-this", "auto"],
                       help="Beat/downbeat tracker: librosa (default), optional Beat This! "
                            "(pip install beat-this rotary-embedding-torch, pulls torchaudio; "
                            "MIT, weights not bundled), or auto (librosa grid primary, "
                            "Beat This! cross-check only: alarms on >1%% BPM or >=1 beat "
                            "downbeat-phase disagreement)")
    p_ana.add_argument("--beat-checkpoint", default="small0",
                       help="Beat This! checkpoint: small0 (~8MB, default), final0 (~78MB) or local .ckpt path")
    p_ana.add_argument("--beat-device", default="cpu", help="Beat This! device (cpu/cuda)")
    p_ana.add_argument("--beat-strict", action="store_true",
                       help="Explicit --beat-backend beat-this failure exits non-zero "
                            "instead of falling back to librosa (auto cross-check "
                            "failure is recorded, never fatal)")
    p_ana.add_argument("--no-prep-cache", action="store_true",
                       help="Recompute beat/key/phrase analysis even if a cached prep report exists")
    p_ana.add_argument("-o", "--out", help="Save full JSON report to this path")
    p_ana.add_argument("--json", action="store_true", help="Print JSON instead of text report")

    p_lis = sub.add_parser("listen", help="Render compact <=35s WAV preview with optional slowdown & metronome click")
    p_lis.add_argument("audio", help="Path to guitar.wav or song audio")
    p_lis.add_argument("--start", default="0", help="Start timestamp (sec or mm:ss)")
    p_lis.add_argument("--end", help="Optional end timestamp")
    p_lis.add_argument("--duration", type=float, default=18.0, help="Clip duration in seconds (default: 18s)")
    p_lis.add_argument("--speed", type=float, default=1.0, help="Pitch-preserving speed multiplier (e.g. 0.7 for slow-down)")
    p_lis.add_argument("--click-bpm", type=float, help="Overlay metronome click at this BPM")
    p_lis.add_argument("--click-offset", type=float, default=0.0, help="First downbeat timestamp in seconds")
    p_lis.add_argument("--beats-per-bar", type=int, default=4)
    p_lis.add_argument("--mix-with", help="Optional second stem to blend in (e.g. other.wav)")
    p_lis.add_argument("--mix-gain", type=float, default=0.5)
    p_lis.add_argument("-o", "--out")

    p_prb = sub.add_parser("chord-probe", help="Exact-octave 48-bin harmonic template matching across repeating bars")
    p_prb.add_argument("audio", help="Path to isolated guitar.wav")
    p_prb.add_argument("--bpm", type=float, required=True, help="Exact BPM")
    p_prb.add_argument("--bar1-offset", type=float, required=True, help="Timestamp (sec) of Bar 1 downbeat")
    p_prb.add_argument("--bars", required=True, help="Bar numbers/ranges to average, e.g. '3,7,11,15' or '17'")
    p_prb.add_argument("--beats-per-bar", type=int, default=4)
    p_prb.add_argument("--beat-range", help="Sub-bar beat range (0-indexed), e.g. '0-3.5' or '1-2.5'")
    p_prb.add_argument("--roots", help="Optional comma-separated root filter, e.g. 'A,D,G'")
    p_prb.add_argument("--custom", help="Optional custom MIDI voicings 'Name:m1,m2,m3;Name2:...'")
    p_prb.add_argument("--top", type=int, default=10, help="Number of top candidates to print (default: 10)")
    p_prb.add_argument("--harmonic-profile", choices=["geom", "clean", "distorted"], default="geom",
                       help="Harmonic template profile (default geom = 1/k decay; acts as spectral regularisation)")
    p_prb.add_argument("--bank", choices=["full", "core"], default="full",
                       help="Template bank: full (extended qualities + complexity prior) or core (maj/min/5 only)")
    p_prb.add_argument("--quality-lambda", type=float, default=0.1,
                       help="Extended-quality complexity prior strength (default 0.1; 0 disables)")
    p_prb.add_argument("--bass-audio", help="Optional bass.wav for soft root-note prior")
    p_prb.add_argument("--bass-weight", type=float, default=0.2,
                       help="Soft bass root prior weight (default 0.2; 0 disables)")
    p_prb.add_argument("--beat-times", help="JSON list or prep.json with beat_times for dynamic slicing")
    p_prb.add_argument("--json", action="store_true")

    args = parser.parse_args()
    if args.cmd == "separate":
        manifest = find_or_separate_stems(
            Path(args.audio),
            stems=args.stems,
            model=args.model,
            device=args.device,
            segment=args.segment,
            shifts=args.shifts,
            overlap=args.overlap,
            backend=args.backend,
            force=args.no_cache,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "listen":
        return cmd_listen(args)
    if args.cmd == "chord-probe":
        return cmd_chord_probe(args)

    rep = analyze_song(
        Path(args.audio),
        stems_dir=Path(args.stems_dir) if args.stems_dir else None,
        forced_bpm=args.bpm,
        beats_per_bar=args.beats_per_bar,
        no_separate=args.no_separate,
        shifts=args.shifts,
        overlap=args.overlap,
        segment=args.segment,
        backend=args.backend,
        beat_backend=args.beat_backend,
        beat_checkpoint=args.beat_checkpoint,
        beat_device=args.beat_device,
        beat_strict=args.beat_strict,
        use_prep_cache=not args.no_prep_cache,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print_prep_report(rep)
        if args.out:
            print(f"\nSaved prep JSON: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
