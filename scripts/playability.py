#!/usr/bin/env python3
"""Noise2Fret five auxiliary losses, exact paper formulas in pure NumPy.

Source: Simionato & Bigo, "Playability-Aware Audio-to-Tablature Guitar
Transcription via Diffusion Models", ISMIR 2026, arXiv:2608.30854, Sec. 3.4.
Reference code: https://github.com/RiccardoVib/Noise2Fret (MIT License).
This module is a clean-room reimplementation from the paper equations;
no upstream code was copied.  Keep this attribution if merged.

The paper losses compare a *prediction* against *ground truth* during
training.  ``fretboard_solver`` is pitch-conditioned (candidate pitches are
exact), so the solver integrates reinterpreted versions (see
PlayabilityWeights there): L_pc/L_CoF against the requested pitch set,
L_pos/L_str as prev->curr continuity, L_span as an intrinsic hinge.
This module keeps the original pred-vs-target semantics for batch scoring
(e.g. verify/report tooling) and as the formula reference.

Paper weights: lambda_pos=1, lambda_pc=lambda_CoF=lambda_str=lambda_span=0.1;
M_span=6 frets (GOAT maximum); lambda_span=0 on GuitarSet (capo).
"""
from __future__ import annotations

import numpy as np

# pitch class -> circle-of-fifths step (each step = perfect fifth, 7 semis)
COF_POS = np.array([(7 * pc) % 12 for pc in range(12)], dtype=float)


def pitch_class_vector(pitches) -> np.ndarray:
    """12-dim binary pitch-class vector for an iterable of MIDI pitches."""
    v = np.zeros(12, dtype=float)
    for p in pitches:
        v[int(p) % 12] = 1.0
    return v


def string_vector(strings, num_strings: int = 6) -> np.ndarray:
    """Binary active-string vector; strings are 1-based (1 = highest)."""
    v = np.zeros(num_strings, dtype=float)
    for s in strings:
        v[int(s) - 1] = 1.0
    return v


def _jaccard_distance(a: np.ndarray, b: np.ndarray) -> float:
    union = np.sum(np.maximum(a, b))
    if union == 0:
        return 0.0
    return float(1.0 - np.sum(np.minimum(a, b)) / union)


def pc_distance(pred_pitches, target_pitches) -> float:
    """L_pc (Eq. 1): Jaccard distance between pitch-class sets."""
    return _jaccard_distance(pitch_class_vector(pred_pitches),
                             pitch_class_vector(target_pitches))


def cof_distance(pred_pitches, target_pitches) -> float:
    """L_CoF (Eqs. 2-3): circular distance of mean CoF positions."""
    def mean_pos(pitches):
        pc = pitch_class_vector(pitches)
        if pc.sum() == 0:
            return None
        return float(np.dot(pc, COF_POS) / pc.sum())

    pa, pb = mean_pos(pred_pitches), mean_pos(target_pitches)
    if pa is None or pb is None:
        return 0.0
    d = abs(pa - pb)
    return float(min(d, 12.0 - d))


def positional_distance(pred_notes, target_notes) -> float:
    """L_pos (Eq. 4): mean |fret_pred - fret_target| over strings active
    and non-open in the prediction.  Notes are (string_1based, fret)."""
    target_fret = {s: f for s, f in target_notes}
    diffs = [abs(f - target_fret[s]) for s, f in pred_notes
             if f > 0 and s in target_fret]
    return float(np.mean(diffs)) if diffs else 0.0


def string_distance(pred_notes, target_notes, num_strings: int = 6) -> float:
    """L_str: Jaccard distance between active-string sets."""
    return _jaccard_distance(
        string_vector([s for s, _ in pred_notes], num_strings),
        string_vector([s for s, _ in target_notes], num_strings))


def span_feasibility(notes, m_span: float = 6.0) -> float:
    """L_span (Eq. 5): normalised hinge of hand span beyond M_span.
    Open strings are excluded; zero for playable configurations."""
    fretted = [f for _, f in notes if f > 0]
    if len(fretted) < 2:
        return 0.0
    span = max(fretted) - min(fretted)
    return float(max(0.0, (span - m_span) / m_span))


def auxiliary_loss(pred_notes, target_notes, open_pitches,
                   weights=(0.1, 0.1, 1.0, 0.1, 0.1), m_span: float = 6.0) -> dict:
    """All five terms + paper-weighted total (Eq. 6).

    ``open_pitches`` is high-to-low open-string MIDI (string 1 first).
    weights order: (pc, CoF, pos, str, span) = paper lambdas by default.
    """
    pred_pitches = [open_pitches[s - 1] + f for s, f in pred_notes]
    target_pitches = [open_pitches[s - 1] + f for s, f in target_notes]
    terms = {
        "pc": pc_distance(pred_pitches, target_pitches),
        "cof": cof_distance(pred_pitches, target_pitches),
        "pos": positional_distance(pred_notes, target_notes),
        "str": string_distance(pred_notes, target_notes, len(open_pitches)),
        "span": span_feasibility(pred_notes, m_span),
    }
    terms["total"] = float(sum(w * terms[k] for w, k in
                               zip(weights, ("pc", "cof", "pos", "str", "span"))))
    return terms


def batch_auxiliary_loss(pred_seq, target_seq, open_pitches, **kw) -> dict:
    """Mean of each term over aligned event sequences (rests skipped)."""
    rows = [auxiliary_loss(p, t, open_pitches, **kw)
            for p, t in zip(pred_seq, target_seq) if p or t]
    if not rows:
        return {}
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
