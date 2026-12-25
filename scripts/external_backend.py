#!/usr/bin/env python3
"""Unified external-backend protocol v1 for ai-guitar-tab.

Design goals:
- One notes-JSON contract for MuScriptor / guitab / any user wrapper,
  validated + normalised before it reaches quantize_events_to_tab_json
  (which requires start/end/dur/pitch/amp/bend_semis).
- Optional string/fret/instrument/technique preserved (guitab's whole
  value is string/fret; MuScriptor's is instrument separation) instead
  of being silently dropped by the current [{start,end,pitch,amp}] shape.
- Preflight (fail BEFORE Demucs separation, not after) + licence-aware
  guidance text. No external code is imported or vendored here; backends
  run as user-configured subprocesses only.
- No shell=True: template is shlex-split, {input}/{output} substituted
  per-token, so paths with spaces/braces cannot break or inject.
"""
from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = 1

# ---------------------------------------------------------------- licence registry
@dataclass(frozen=True)
class BackendInfo:
    name: str
    kind: str                      # "transcribe" | "beat" | "separate"
    code_license: str
    weights_license: str
    weights_bundled: bool = False  # always False in this project
    guidance: str = ""

BACKENDS: dict[str, BackendInfo] = {
    "muscriptor": BackendInfo(
        "muscriptor", "transcribe", "MIT", "CC BY-NC 4.0 (gated on Hugging Face)",
        guidance=(
            "MuScriptor weights are CC BY-NC 4.0 and gated: create a free "
            "Hugging Face account, accept the licence on the model page "
            "(MuScriptor/muscriptor-small|medium|large), then authenticate "
            "locally (hf auth login or HF_TOKEN). Non-commercial use only; "
            "the model card also requires you to hold rights to the music "
            "you transcribe. This project never bundles or downloads these "
            "weights for you. Wrap your install via AI_GUITAR_TAB_TRANSCRIBER_CMD "
            "emitting protocol-v1 notes JSON, filtering to the guitar part."
        )),
    "guitab": BackendInfo(
        "guitab", "transcribe", "MIT", "CC BY-NC-SA 4.0 (danmor/guitab on HF)",
        guidance=(
            "guitab weights are CC BY-NC-SA 4.0 (trained on GAPS CC BY-NC-SA "
            "+ SynthTab CC BY-NC): non-commercial AND share-alike — derivative "
            "works you distribute may inherit SA obligations; get advice before "
            "publishing tabs produced with it commercially. Download weights "
            "yourself (hf download danmor/guitab); never bundled here. Input "
            "domain is solo guitar recording, not a full mix — feed it the "
            "isolated guitar stem. Emit string/fret in protocol-v1 JSON so "
            "the fingering is not thrown away."
        )),
    "beat-this": BackendInfo(
        "beat-this", "beat", "MIT", "MIT (CPJKU; small0 ~8.1MB / final0 ~78MB)",
        guidance=(
            "Beat This! code and published weights are MIT (CPJKU, ISMIR 2024). "
            "Install the official PyPI package yourself: pip install beat-this "
            "rotary-embedding-torch (plus torch>=2, torchaudio -- beat-this "
            "imports it, so installing brings torchaudio back, version-bound "
            "to torch -- einops, soxr). "
            "Checkpoints auto-download from CPJKU's cloud space on first use, "
            "or pass a local .ckpt path for offline use. Note the authors' "
            "caveat: some training files are copyrighted / limited-CC, and it "
            "is up to the user to assess impact on their use case. The int8 "
            "ONNX files in danmor/guitab are a third-party conversion (still "
            "MIT), not an official CPJKU release."
        )),
    "roformer-cascade": BackendInfo(
        "roformer-cascade", "separate", "MIT (audio-separator)",
        "Kim Mel-Band RoFormer: MIT; BS-RoFormer-SW: unknown/no license declared (jarredou)",
        guidance=(
            "Two-stage RoFormer cascade (Pass 1: vocals_mel_band_roformer.ckpt [MIT] "
            "-> Pass 2: BS-Roformer-SW.ckpt [UNKNOWN license; original uploader jarredou "
            "deleted account]). Weights are NEVER bundled in this repo and auto-download "
            "on first use via user-installed python-audio-separator. Assess licensing risk "
            "before any commercial or redistribution use. To avoid overwriting CUDA PyTorch "
            "on Windows/Linux, install with: pip install --no-deps audio-separator "
            "(plus rotary-embedding-torch/einops/ml-collections/beartype if missing). "
            "Set AI_GUITAR_TAB_ROFORMER_DIR to reuse a custom local model directory."
        )),
    "harmonica": BackendInfo(
        "harmonica", "transcribe",
        "no licence granted by upstream (unofficial reproduction)",
        "no licence granted; trained on multiple non-commercial corpora",
        guidance=(
            "Harmonica (harmonica-amt on PyPI, z-huang/harmonica) is an "
            "unofficial reproduction of Ou et al. with NO licence granted "
            "for code or weights, and its training corpora include "
            "non-commercial datasets. Treat it as personal, non-commercial "
            "use only at your own risk; do not redistribute the weights or "
            "use its output commercially without your own legal review. "
            "Install/download it yourself (pip install harmonica-amt); "
            "this project never bundles or downloads it. Wrap your install "
            "via AI_GUITAR_TAB_HARMONICA_CMD (or the generic "
            "AI_GUITAR_TAB_TRANSCRIBER_CMD) emitting protocol-v1 notes "
            "JSON. Benchmark (2026-12-25, four true-GT songs, F1@110): "
            "medium with --channel both (L-union-R) macro .551 was the "
            "strongest single engine; large wins only on distortion walls "
            "(Teen Spirit Chorus .808). --model-size medium (default) or "
            "large records which tier your wrapper runs."
        )),
    "external": BackendInfo(
        "external", "transcribe", "user-supplied", "user-supplied",
        guidance=(
            "You are responsible for the licence of whatever command you "
            "configure in AI_GUITAR_TAB_TRANSCRIBER_CMD and of its weights. "
            "Do not point it at GPL code expecting this project to absorb "
            "that obligation, and do not redistribute non-commercial weights."
        )),
}


class BackendError(RuntimeError):
    """User-actionable backend failure (missing config/weights/bad output)."""


# ---------------------------------------------------------------- notes protocol v1
# Wire format (either shape accepted):
#   [{"start":0.0,"end":0.4,"pitch":64,"amp":0.8, ...}, ...]
#   {"protocol":1,"backend":"guitab","notes":[ ... ]}
# Required per note: start>=0, end>start (seconds, float), pitch (MIDI int 0-127)
# Optional: amp/confidence 0..1 (default 0.7), velocity 1..127 (->amp),
#   string 1..6 + fret 0..24 (both or neither), instrument str,
#   technique str (bend|slide|hammer|pull|mute|harmonic...), bend_semis float.
_ALIASES = {"start_sec": "start", "onset": "start", "end_sec": "end",
            "offset": "end", "midi": "pitch", "midi_pitch": "pitch"}


def normalize_events(raw: Any, *, backend: str = "external",
                     instrument_filter: str | None = None) -> list[dict[str, Any]]:
    if isinstance(raw, dict):
        if raw.get("protocol", PROTOCOL_VERSION) != PROTOCOL_VERSION:
            raise BackendError(f"unsupported notes protocol {raw.get('protocol')!r}, "
                               f"expected {PROTOCOL_VERSION}")
        raw = raw.get("notes", raw.get("events"))
    if not isinstance(raw, list):
        raise BackendError("backend output must be a JSON list of notes or "
                           '{"protocol":1,"notes":[...]}')
    out: list[dict[str, Any]] = []
    for i, e in enumerate(raw):
        if not isinstance(e, dict):
            raise BackendError(f"note #{i}: expected object, got {type(e).__name__}")
        e = {_ALIASES.get(k, k): v for k, v in e.items()}
        try:
            start, end = float(e["start"]), float(e["end"])
            pitch_f = float(e["pitch"])
        except (KeyError, TypeError, ValueError) as exc:
            raise BackendError(f"note #{i}: needs numeric start/end/pitch ({exc})") from exc
        if isinstance(e["pitch"], bool) or not pitch_f.is_integer():
            raise BackendError(f"note #{i}: pitch {e['pitch']!r} is not an integer MIDI note")
        pitch = int(pitch_f)
        if not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end <= start:
            raise BackendError(f"note #{i}: invalid span start={start} end={end}")
        if not 0 <= pitch <= 127:
            raise BackendError(f"note #{i}: pitch {pitch} outside MIDI 0-127")
        if instrument_filter and e.get("instrument") not in (None, instrument_filter):
            continue
        try:
            if "amp" in e or "confidence" in e:
                amp = float(e.get("amp", e.get("confidence")))
            elif "velocity" in e:
                amp = float(e["velocity"]) / 127.0
            else:
                amp = 0.7
            bend = float(e.get("bend_semis", 0.0))
        except (TypeError, ValueError) as exc:
            raise BackendError(f"note #{i}: non-numeric amp/velocity/bend_semis ({exc})") from exc
        if not math.isfinite(bend):
            raise BackendError(f"note #{i}: non-finite bend_semis")
        if not math.isfinite(amp):
            raise BackendError(f"note #{i}: non-finite amp")
        ev: dict[str, Any] = {
            "start": start, "end": end, "dur": max(0.02, end - start),
            "pitch": pitch, "amp": min(1.0, max(0.0, amp)),
            "confidence": round(min(1.0, max(0.0, amp)), 3),
            "bend_semis": bend,
            "sources": [backend],
        }
        if ("string" in e) != ("fret" in e):
            raise BackendError(f"note #{i}: string and fret must come together")
        if "string" in e:
            try:
                sf_, ff_ = float(e["string"]), float(e["fret"])
            except (TypeError, ValueError) as exc:
                raise BackendError(f"note #{i}: non-numeric string/fret ({exc})") from exc
            if not (sf_.is_integer() and ff_.is_integer()):
                raise BackendError(f"note #{i}: string/fret must be integers")
            s, f = int(sf_), int(ff_)
            if not (1 <= s <= 6 and 0 <= f <= 24):
                raise BackendError(f"note #{i}: string/fret out of range {s}/{f}")
            ev["string"], ev["fret"] = s, f
        for k in ("instrument", "technique"):
            if e.get(k) is not None:
                ev[k] = str(e[k])
        out.append(ev)
    out.sort(key=lambda x: (x["start"], x["pitch"]))
    return out


# ---------------------------------------------------------------- preflight + runner
@dataclass
class Preflight:
    ok: bool
    problems: list[str] = field(default_factory=list)
    guidance: str = ""


BEAT_CHECKPOINTS = ("small0", "small1", "small2", "final0", "final1", "final2")


def validate_beat_checkpoint(checkpoint: str) -> str | None:
    """None if checkpoint is a known Beat This! name or an existing local
    .ckpt file; else a problem string. Catches typos at preflight instead
    of triggering a doomed auto-download. Never downloads anything."""
    if checkpoint in BEAT_CHECKPOINTS:
        return None
    p = Path(checkpoint).expanduser()
    if p.suffix == ".ckpt" and p.exists():
        return None
    return (f"unknown Beat This! checkpoint {checkpoint!r}: expected one of "
            f"{', '.join(BEAT_CHECKPOINTS)} or an existing local .ckpt path "
            "(download it yourself for offline use; see guidance)")


TRANSCRIBE_BACKENDS = ("muscriptor", "guitab", "harmonica", "external")
HARMONICA_MODEL_SIZES = ("medium", "large")


def cmd_env_var(backend: str) -> str:
    """Per-backend wrapper env var, e.g. AI_GUITAR_TAB_HARMONICA_CMD.
    Lets --vote run several wrappers side by side; the generic
    AI_GUITAR_TAB_TRANSCRIBER_CMD remains the fallback for any backend."""
    return f"AI_GUITAR_TAB_{backend.upper().replace('-', '_')}_CMD"


def resolve_cmd_template(backend: str,
                         env: dict[str, str]) -> tuple[str, str]:
    """(template, env var it came from); ('', specific var) if unset."""
    specific = cmd_env_var(backend)
    if env.get(specific):
        return env[specific], specific
    if env.get("AI_GUITAR_TAB_TRANSCRIBER_CMD"):
        return env["AI_GUITAR_TAB_TRANSCRIBER_CMD"], \
            "AI_GUITAR_TAB_TRANSCRIBER_CMD"
    return "", specific


def preflight(backend: str, *, env: dict[str, str] | None = None,
              weights_path: str | None = None,
              beat_checkpoint: str | None = None,
              model_size: str | None = None) -> Preflight:
    """Cheap checks runnable BEFORE separation. Never imports external code,
    never downloads anything."""
    env = os.environ if env is None else env
    info = BACKENDS.get(backend)
    problems: list[str] = []
    if info is None:
        problems.append(f"unknown backend {backend!r} (known: {sorted(BACKENDS)})")
        return Preflight(False, problems)
    if backend in TRANSCRIBE_BACKENDS:
        tmpl, var = resolve_cmd_template(backend, env)
        if not tmpl:
            problems.append(f"{var} is not set (template with "
                            "{input} {output}; generic "
                            "AI_GUITAR_TAB_TRANSCRIBER_CMD also accepted)")
        elif "{input}" not in tmpl or "{output}" not in tmpl:
            problems.append(f"{var} must contain {{input}} and {{output}}")
    if backend == "harmonica" and model_size is not None \
            and model_size not in HARMONICA_MODEL_SIZES:
        problems.append(f"unknown harmonica --model-size {model_size!r}: "
                        f"expected {' or '.join(HARMONICA_MODEL_SIZES)} "
                        "(medium default, large for distortion walls)")
    if backend == "beat-this" and beat_checkpoint is not None:
        problem = validate_beat_checkpoint(beat_checkpoint)
        if problem:
            problems.append(problem)
    if weights_path and not Path(weights_path).expanduser().exists():
        problems.append(f"weights path does not exist: {weights_path} "
                        "(download it yourself; see guidance)")
    return Preflight(not problems, problems, info.guidance)


def run_transcriber_cmd(wav_path: Path, *, backend: str = "external",
                        env: dict[str, str] | None = None,
                        timeout_sec: float = 1800.0,
                        instrument_filter: str | None = None) -> list[dict[str, Any]]:
    env = os.environ if env is None else env
    pf = preflight(backend, env=env)
    if not pf.ok:
        raise BackendError("; ".join(pf.problems) + "\n" + pf.guidance)
    tmpl, _var = resolve_cmd_template(backend, env)
    with tempfile.TemporaryDirectory(prefix="gtab_ext_") as tmp:
        out_json = Path(tmp) / "notes.json"
        res = run_template_cmd(
            tmpl, {"input": str(wav_path), "output": str(out_json)},
            label=f"backend {backend}", timeout_sec=timeout_sec)
        if not out_json.exists():
            raise BackendError(f"backend {backend} wrote no output file "
                               f"(stderr tail: {(res.stderr or '')[-500:]})")
        try:
            raw = json.loads(out_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise BackendError(f"backend {backend} output is not valid JSON: {exc}") from exc
    return normalize_events(raw, backend=backend, instrument_filter=instrument_filter)


def run_template_cmd(tmpl: str, placeholders: dict[str, str], *,
                     label: str = "external backend",
                     timeout_sec: float = 1800.0) -> subprocess.CompletedProcess:
    """Run a user command template WITHOUT a shell: shlex-split, then
    substitute {name} placeholders per token, so paths with spaces or
    braces cannot break quoting or inject shell syntax. Every placeholder
    named in `placeholders` must appear in the template."""
    missing = [k for k in placeholders if "{" + k + "}" not in tmpl]
    if missing:
        raise BackendError(
            f"{label} command template must contain "
            + " ".join("{" + k + "}" for k in missing))
    argv = []
    is_win = os.name == "nt"
    for tok in shlex.split(tmpl, posix=not is_win):
        if is_win and len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
            tok = tok[1:-1]
        for k, v in placeholders.items():
            tok = tok.replace("{" + k + "}", v)
        argv.append(tok)
    if not argv:
        raise BackendError(f"{label} command template is empty")
    try:
        res = subprocess.run(argv, capture_output=True, text=True,
                             timeout=timeout_sec)
    except subprocess.TimeoutExpired as exc:
        raise BackendError(f"{label} timed out after {timeout_sec}s") from exc
    except OSError as exc:
        raise BackendError(f"cannot launch {label} command {argv[:1]}: {exc}") from exc
    if res.returncode != 0:
        tail = (res.stderr or res.stdout or "")[-2000:]
        raise BackendError(f"{label} exited {res.returncode}:\n{tail}")
    return res


# ---------------------------------------------------------------- vote fusion
def vote_events_detailed(sources: dict[str, list[dict[str, Any]]],
                         min_votes: int = 2,
                         tol_sec: float = 0.06) -> dict[str, Any]:
    """Majority-vote fusion returning both accepted (>= min_votes) and
    disputed (1 .. min_votes-1) clusters for per-bar disagreement analysis.

    Same-pitch onsets within ``tol_sec`` from distinct sources cluster;
    clusters backed by >= ``min_votes`` sources go to ``accepted`` while
    under-threshold clusters go to ``disputed`` so downstream review/LLM
    triage can inspect which engine proposed each dropped note.
    """
    if min_votes < 1:
        raise BackendError("min_votes must be >= 1")
    voters = sorted(sources.keys())
    total_voters = len(voters)
    tagged: list[dict[str, Any]] = []
    for src_name, evs in sources.items():
        for e in evs:
            tagged.append({**e, "_src": src_name})
    tagged.sort(key=lambda x: (x["start"], x["pitch"]))
    clusters: list[list[dict[str, Any]]] = []
    for ev in tagged:
        placed = False
        for cl in clusters[-32:]:
            head = cl[0]
            if head["pitch"] == ev["pitch"] \
                    and abs(head["start"] - ev["start"]) <= tol_sec:
                if all(c["_src"] != ev["_src"] for c in cl):
                    cl.append(ev)
                    placed = True
                    break
        if not placed:
            clusters.append([ev])
    accepted: list[dict[str, Any]] = []
    disputed: list[dict[str, Any]] = []
    for cl in clusters:
        srcs = sorted({c["_src"] for c in cl})
        base = max(cl, key=lambda c: float(c.get("confidence",
                                                  c.get("amp", 0.5))))
        merged = {k: v for k, v in base.items() if not k.startswith("_")}
        merged["start"] = sum(float(c["start"]) for c in cl) / len(cl)
        merged["end"] = float(max(c["end"] for c in cl))
        merged["dur"] = max(0.02, merged["end"] - merged["start"])
        merged["confidence"] = round(
            sum(float(c.get("confidence", c.get("amp", 0.5)))
                for c in cl) / len(cl), 3)
        merged["sources"] = srcs
        merged["votes"] = len(srcs)
        merged["vote_total"] = total_voters
        if len(srcs) >= min_votes:
            accepted.append(merged)
        else:
            disputed.append(merged)
    accepted.sort(key=lambda x: (x["start"], x["pitch"]))
    disputed.sort(key=lambda x: (x["start"], x["pitch"]))
    return {
        "accepted": accepted,
        "disputed": disputed,
        "voters": voters,
        "total_voters": total_voters,
        "min_votes": min_votes,
    }


def vote_events(sources: dict[str, list[dict[str, Any]]],
                min_votes: int = 2,
                tol_sec: float = 0.06) -> list[dict[str, Any]]:
    """Majority-vote fusion across transcription engines (default 2-of-3).

    Same-pitch onsets within ``tol_sec`` from distinct sources cluster;
    clusters backed by >= ``min_votes`` sources survive. Benchmark
    2026-12-25 (four true-GT songs): 2-of-3 voting was the only fusion
    with cross-song stable gain (Crazy Train .577, +.063 over the best
    single engine); plain union/intersection generally lost. Output
    events carry ``sources`` (the voters), ``votes``, and ``vote_total``.
    """
    return vote_events_detailed(
        sources, min_votes=min_votes, tol_sec=tol_sec)["accepted"]
