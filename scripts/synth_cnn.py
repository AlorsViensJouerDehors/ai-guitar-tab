#!/usr/bin/env python3
"""Optional synthetic-CNN candidate engine -- INTERFACE ONLY, default off.

What the experiments established (two songs, zero-shot):
- A small CNN trained on domain-randomized synthetic guitar gives
  useful pitch *ranking* (recall@4 ~0.90, @5 ~0.96 on the second song)
  but its probabilities are NOT calibrated across songs: a fixed 0.70
  threshold went F1 0.730 (song 1) -> 0.553 (song 2, oracle 0.618 at
  0.84), flooding sparse textures with +12 octave-harmonic false
  positives. Consume the output as top-k candidates / a rank prior
  for fusion or chord-probe, or calibrate the threshold per song
  (see threshold_for_target_density). Never hard-code 0.70 as a
  pitch-set threshold, and never use it as a Basic Pitch filter
  (no measurable gain there).
- Weights trained with real-song background stems mixed in are
  same-song adaptation containing real recording material: they must
  NOT be redistributed. Only purely-synthetic-trained weights are
  licence-clean, and even those are NOT bundled with this repo --
  the user supplies/trains their own weights file.

So this module is deliberately only the contract:
  pitch_probs(stem, beat_grid) -> PitchProbs  (n_windows x 37 frame
  probabilities for MIDI 40-76, one window per beat by default)
plus weights-path resolution, validation, top-k and per-song
threshold calibration helpers. No model architecture, training code
or weights ship here. The default runner lazily imports torch
(optional extra) and calls a user-exported TorchScript model on
caller-supplied window features; tests and embedders can inject any
runner callable instead. Disabled unless explicitly enabled.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

PITCH_MIN = 40
PITCH_MAX = 76
N_PITCHES = PITCH_MAX - PITCH_MIN + 1  # 37
WEIGHTS_ENV = "AI_GUITAR_TAB_SYNTH_CNN_WEIGHTS"

GUIDANCE = (
    "Synthetic-CNN engine is interface-only and ships no weights: "
    "supply your own purely-synthetic-trained weights (background-mix "
    "weights contain real recording material and must not be "
    "redistributed) via weights_path / "
    f"{WEIGHTS_ENV}, or inject a runner callable. Probabilities need "
    "per-song calibration (fixed thresholds do not transfer across "
    "songs); consume as top-k ranking, not a hard pitch set."
)


class SynthCnnUnavailable(RuntimeError):
    """Friendly, actionable failure: disabled / no weights / no torch."""


@dataclass
class PitchProbs:
    """Validated pitch-probability matrix.

    probs[i][j] = probability that pitches[j] sounds in window i.
    window_starts_sec[i] = start of window i (one per beat by default,
    matching the calibration protocol: onset in [t0-0.05, t0+0.35)).
    """
    probs: list[list[float]]
    window_starts_sec: list[float]
    pitches: list[int] = field(
        default_factory=lambda: list(range(PITCH_MIN, PITCH_MAX + 1)))

    def __post_init__(self) -> None:
        if len(self.probs) != len(self.window_starts_sec):
            raise ValueError(
                f"pitch_probs: {len(self.probs)} prob rows vs "
                f"{len(self.window_starts_sec)} window starts")
        if len(set(self.pitches)) != len(self.pitches) or not self.pitches:
            raise ValueError("pitch_probs: pitches must be non-empty/unique")
        cleaned: list[list[float]] = []
        for i, row in enumerate(self.probs):
            if len(row) != len(self.pitches):
                raise ValueError(
                    f"pitch_probs row {i}: {len(row)} values, "
                    f"expected {len(self.pitches)}")
            out_row = []
            for v in row:
                fv = float(v)
                if not math.isfinite(fv) or not 0.0 <= fv <= 1.0:
                    raise ValueError(
                        f"pitch_probs row {i}: probability {v!r} "
                        "outside [0, 1]")
                out_row.append(fv)
            cleaned.append(out_row)
        self.probs = cleaned
        self.window_starts_sec = [float(t) for t in self.window_starts_sec]

    @property
    def n_windows(self) -> int:
        return len(self.probs)

    def top_k(self, window: int, k: int = 5) -> list[tuple[int, float]]:
        """Top-k (pitch, prob) candidates for one window, best first.
        This ranking -- not a fixed threshold -- is the supported
        consumption mode."""
        row = self.probs[window]
        order = sorted(range(len(row)), key=lambda j: -row[j])[:k]
        return [(self.pitches[j], row[j]) for j in order]

    def pitch_set(self, window: int,
                  threshold: float) -> list[tuple[int, float]]:
        """Pitches at/above threshold. Caller must calibrate threshold
        per song (see threshold_for_target_density); 0.70 is only
        calibrated on one dense-texture song."""
        return [(p, v) for p, v in zip(self.pitches, self.probs[window])
                if v >= threshold]


def threshold_for_target_density(pp: PitchProbs,
                                 target_notes_per_window: float) -> float:
    """Per-song calibration: pick the threshold whose mean predicted
    notes/window matches a target (e.g. from the Basic Pitch draft's
    density). Zero-shot fixed thresholds flooded sparse songs
    (4.18 predicted vs 1.81 true notes/window at 0.70)."""
    if pp.n_windows == 0 or target_notes_per_window <= 0:
        return 1.0
    flat = sorted((v for row in pp.probs for v in row), reverse=True)
    keep = max(1, int(round(target_notes_per_window * pp.n_windows)))
    if keep >= len(flat):
        return 0.0
    # Threshold strictly above the first excluded value when possible.
    return min(1.0, (flat[keep - 1] + flat[keep]) / 2.0
               if flat[keep - 1] > flat[keep] else flat[keep - 1])


def windows_from_beat_grid(beat_grid: dict[str, Any],
                           duration_sec: float | None = None,
                           ) -> list[dict[str, Any]]:
    """One window per beat from a prep beat_grid dict (beat_times if
    present, else bpm + first_downbeat_sec + duration_sec)."""
    beat_times = beat_grid.get("beat_times") or []
    if beat_times:
        starts = [float(t) for t in beat_times]
    else:
        bpm = float(beat_grid.get("bpm") or 0.0)
        offset = float(beat_grid.get("first_downbeat_sec") or 0.0)
        if bpm <= 0 or not duration_sec:
            raise SynthCnnUnavailable(
                "beat_grid needs beat_times, or bpm + first_downbeat_sec "
                "with duration_sec, to place pitch-prob windows")
        beat_dur = 60.0 / bpm
        n = max(0, int((duration_sec - offset) / beat_dur) + 1)
        starts = [offset + i * beat_dur for i in range(n)]
    return [{"start_sec": t, "beat_index": i}
            for i, t in enumerate(starts)]


def resolve_weights_path(explicit: str | None = None,
                         env: dict[str, str] | None = None) -> Path | None:
    env = os.environ if env is None else env
    raw = explicit or env.get(WEIGHTS_ENV) or None
    return Path(raw).expanduser() if raw else None


# Runner contract: (stem, windows, weights_path) -> probs matrix
# (n_windows x n_pitches) or a PitchProbs. `stem` is opaque to this
# module (path or signal); `windows` are dicts from
# windows_from_beat_grid, optionally carrying caller-computed
# "features" for the default TorchScript runner.
Runner = Callable[[Any, list[dict[str, Any]], Path | None], Any]


def _torchscript_runner(stem: Any, windows: list[dict[str, Any]],
                        weights_path: Path | None) -> list[list[float]]:
    """Default runner: lazy torch (optional extra) + user-exported
    TorchScript model over caller-supplied window features. The model
    must map a float tensor (n_windows, ...) to (n_windows, 37)
    probabilities (logits outside [0,1] are sigmoided)."""
    try:
        import torch
    except ImportError as exc:
        raise SynthCnnUnavailable(
            "synthetic-CNN runner needs torch (optional extra): "
            "pip install torch  (see requirements-optional.txt). "
            + GUIDANCE) from exc
    feats = [w.get("features") for w in windows]
    if any(f is None for f in feats):
        raise SynthCnnUnavailable(
            "default TorchScript runner needs per-window 'features' "
            "(feature extraction is the model owner's contract); "
            "inject a runner callable for end-to-end inference. "
            + GUIDANCE)
    model = torch.jit.load(str(weights_path), map_location="cpu")
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(feats, dtype=torch.float32))
    rows = out.detach().cpu().tolist()
    if rows and isinstance(rows[0], (int, float)):
        rows = [rows]
    if any(v < 0.0 or v > 1.0 for row in rows for v in row):
        rows = [[1.0 / (1.0 + math.exp(-v)) for v in row] for row in rows]
    return rows


class SynthCnnEngine:
    """Optional candidate engine. Default OFF: constructing it does
    nothing, and pitch_probs refuses until enabled=True and weights
    (or an injected runner) are supplied."""

    def __init__(self, enabled: bool = False,
                 weights_path: str | None = None,
                 runner: Runner | None = None,
                 env: dict[str, str] | None = None):
        self.enabled = bool(enabled)
        self.weights_path = resolve_weights_path(weights_path, env=env)
        self.runner = runner

    def preflight(self) -> None:
        """Fail fast with guidance; never downloads anything."""
        if not self.enabled:
            raise SynthCnnUnavailable(
                "synthetic-CNN engine is disabled (default off). "
                + GUIDANCE)
        if self.runner is None:
            if self.weights_path is None:
                raise SynthCnnUnavailable(
                    "no synthetic-CNN weights configured. " + GUIDANCE)
            if not self.weights_path.exists():
                raise SynthCnnUnavailable(
                    f"synthetic-CNN weights not found: "
                    f"{self.weights_path} (supply/train your own; "
                    "nothing is downloaded). " + GUIDANCE)

    def pitch_probs(self, stem: Any, beat_grid: dict[str, Any],
                    duration_sec: float | None = None,
                    windows: Sequence[dict[str, Any]] | None = None,
                    ) -> PitchProbs:
        self.preflight()
        wins = (list(windows) if windows is not None
                else windows_from_beat_grid(beat_grid, duration_sec))
        runner = self.runner or _torchscript_runner
        raw = runner(stem, wins, self.weights_path)
        if isinstance(raw, PitchProbs):
            return raw
        return PitchProbs(
            probs=[list(row) for row in raw],
            window_starts_sec=[float(w["start_sec"]) for w in wins])
