#!/usr/bin/env python3
"""
Playability-Aware Guitar Fretboard Fingering Optimizer (Viterbi Dynamic Programming).

Given a sequence of pitch events (single notes or chords) and a guitar/bass tuning + capo,
solves for the most ergonomic string/fret assignment by minimizing:
  - Hand position shifts along the neck (weighted by time gap)
  - Finger stretches beyond 4 frets
  - Awkward string skips within chords
  - Unnecessary high frets (or deviations from an optional target neck position)
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REF_DIR = Path(__file__).resolve().parent.parent / "references"
TUNING_DATA = json.loads((REF_DIR / "tunings_and_chords.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Style priors (--style) and Noise2Fret playability terms.
#
# Motivation (survey of tab_vision ablations): a domain-matched position
# prior is worth up to +22.26pt Tab F1, while a mismatched prior regresses
# accuracy -- so style is opt-in and the neutral default reproduces the
# original solver bit-for-bit.  ``rock`` rewards adjacent-string root-5th /
# root-8ve power blocks, pentatonic-box coherence and barre-shape continuity;
# ``post-punk`` discounts high-position single-string slides and octave dyads.
#
# Noise2Fret (Simionato & Bigo, ISMIR 2026, arXiv:2608.30854; code MIT)
# defines five auxiliary *training* losses.  Four of them compare a
# prediction against ground truth, so transplanted into a pitch-conditioned
# solver they are reinterpreted (see playability.py for the exact paper
# formulas in NumPy):
#   L_pc / L_CoF : candidate pitch-class set vs requested pitch-class set
#                  (identically 0 unless note-dropping fallback fires)
#   L_pos        : mean |fret change| on strings active in both events
#   L_str        : Jaccard distance of active-string sets, prev -> curr
#   L_span       : hinge on hand span beyond M_span (paper: 6 frets)
# All weights default to 0 / neutral, so existing behaviour is unchanged.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StyleWeights:
    power_block_bonus: float = 0.0    # extra, adjacent-string 5th/8ve block
    octave_dyad_bonus: float = 0.0    # skip-one-string octave shape
    dyad_stretch_mult: float = 1.0    # stretch-penalty multiplier, power/8ve dyads
    dyad_skip_cost: float = 0.45      # skipped-string cost for 2-note events
    neck_w: float = 0.18              # hand_pos weight at/below fret 12
    high_neck_w: float = 0.9          # hand_pos slope above fret 12
    open_bonus_mult: float = 1.0
    barre_bonus_extra: float = 0.0    # on top of the built-in 0.5
    barre_coherence: float = 0.0      # transition bonus, barre -> barre nearby
    box_bonus: float = 0.0            # extra adjacent-string box-step bonus
    same_string_bonus: float = 0.35   # single-note same-string step bonus
    slide_range: int = 4              # max |fret diff| earning that bonus
    slide_shift_mult: float = 1.0     # shift-penalty multiplier, same-string singles
    cross_string_mult: float = 1.0    # multiplier on >=2-string jump penalty
    block_coherence: float = 0.0      # transition bonus, power/8ve block -> block
    open_single_penalty: float = 0.0  # unary penalty, lone open-string note
    block_open_root_penalty: float = 0.0  # power/8ve block rooted on open string
    lead_position_bonus: float = 0.0  # single fretted note inside lead zone
    lead_zone: tuple[int, int] = (4, 15)
    box_shift_mult: float = 1.0       # shift mult, single->single within 4 frets


STYLE_PRESETS: dict[str, StyleWeights] = {
    "rock": StyleWeights(
        power_block_bonus=2.0, octave_dyad_bonus=1.5, dyad_stretch_mult=0.25,
        dyad_skip_cost=0.10, neck_w=0.06, high_neck_w=0.5, open_bonus_mult=0.3,
        barre_bonus_extra=0.5, barre_coherence=0.8, box_bonus=0.6,
        block_coherence=1.2, open_single_penalty=1.0,
        block_open_root_penalty=0.9, lead_position_bonus=0.7, box_shift_mult=0.1,
    ),
    "post-punk": StyleWeights(
        power_block_bonus=0.8, octave_dyad_bonus=2.0, dyad_stretch_mult=0.3,
        dyad_skip_cost=0.05, neck_w=0.03, high_neck_w=0.25, open_bonus_mult=0.2,
        box_bonus=0.2, same_string_bonus=1.0, slide_range=7,
        slide_shift_mult=0.35, cross_string_mult=1.6,
        block_coherence=1.0, open_single_penalty=0.8,
        block_open_root_penalty=0.7, lead_position_bonus=0.5,
        lead_zone=(7, 17), box_shift_mult=0.3,
    ),
}
# Accept a few aliases at the CLI / API boundary.
STYLE_ALIASES = {"postpunk": "post-punk", "punk": "post-punk", "none": None, "": None}


def resolve_style(style: str | StyleWeights | None) -> StyleWeights:
    """Map a style name / weights object / None to StyleWeights (neutral)."""
    if style is None:
        return StyleWeights()
    if isinstance(style, StyleWeights):
        return style
    key = str(style).strip().lower().replace("_", "-")
    key = STYLE_ALIASES.get(key, key)
    if key is None:
        return StyleWeights()
    if key not in STYLE_PRESETS:
        raise ValueError(
            f"Unknown style '{style}'. Available: {sorted(STYLE_PRESETS)} (or none)")
    return STYLE_PRESETS[key]


@dataclass(frozen=True)
class PlayabilityWeights:
    """Noise2Fret terms reinterpreted as solver costs (see header note)."""
    pc_w: float = 0.0        # pitch-class Jaccard vs requested pitches
    cof_w: float = 0.0       # circle-of-fifths distance vs requested pitches
    pos_w: float = 0.0       # mean |fret change| on shared strings (transition)
    str_w: float = 0.0       # active-string Jaccard distance (transition)
    span_w: float = 0.0      # hand-span hinge weight
    span_max: float = 6.0    # M_span; paper uses GOAT maximum (6 frets)


# Paper lambdas are pos=1, others=0.1, calibrated for training-loss
# magnitudes; these are rescaled to this solver's cost units.
PLAYABILITY_PRESET = PlayabilityWeights(
    pc_w=1.0, cof_w=0.3, pos_w=0.15, str_w=0.5, span_w=2.0, span_max=6.0)


def resolve_playability(
    playability: bool | PlayabilityWeights | None,
) -> PlayabilityWeights:
    if playability is None or playability is False:
        return PlayabilityWeights()
    if playability is True:
        return PLAYABILITY_PRESET
    return playability


_COF_POS = {pc: (7 * pc) % 12 for pc in range(12)}  # pitch class -> CoF step


def _pc_jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 0.0
    return 1.0 - len(a & b) / len(a | b)


def _cof_distance(a: set[int], b: set[int]) -> float:
    if not a or not b:
        return 0.0
    pa = sum(_COF_POS[p] for p in a) / len(a)
    pb = sum(_COF_POS[p] for p in b) / len(b)
    d = abs(pa - pb)
    return min(d, 12.0 - d)


def resolve_tuning(tuning: str | list[int], capo: int = 0) -> list[int]:
    """Return list of open-string MIDI pitches from string 1 (highest) to string N (lowest),
    shifted upward by capo."""
    if isinstance(tuning, list):
        base = [int(x) for x in tuning]
    else:
        key = tuning.strip().lower().replace(" ", "_").replace("-", "_")
        if key not in TUNING_DATA["tunings"]:
            raise ValueError(f"Unknown tuning '{tuning}'. Available: {list(TUNING_DATA['tunings'].keys())}")
        base = list(TUNING_DATA["tunings"][key]["strings_high_to_low"])
    return [p + int(capo) for p in base]


def pitch_to_positions(pitch: int, open_pitches: list[int], min_fret: int = 0, max_fret: int = 22) -> list[tuple[int, int]]:
    """Return list of (string_1based, fret) pairs that produce `pitch`."""
    out: list[tuple[int, int]] = []
    for idx, open_p in enumerate(open_pitches):
        fret = pitch - open_p
        if min_fret <= fret <= max_fret:
            out.append((idx + 1, fret))
    return out


def clamp_pitch_to_range(pitch: int, open_pitches: list[int], max_fret: int = 22) -> int:
    """Fold out-of-range pitches by octaves so they fit on the instrument."""
    lo = min(open_pitches)
    hi = max(open_pitches) + max_fret
    p = int(pitch)
    while p < lo:
        p += 12
    while p > hi:
        p -= 12
    return p


@dataclass(frozen=True)
class Candidate:
    # Sorted by string descending (low string to high string) or ascending (1..N)
    notes: tuple[tuple[int, int], ...]  # tuple of (string_1based, fret)
    hand_pos: float  # effective neck position (average of non-open frets, or 1.5 if all open)
    span: int
    unary_cost: float
    barre_count: int = 0  # notes sharing the minimum fretted fret
    pitches: tuple[int, ...] = ()  # MIDI pitches realised by this candidate
    is_block: bool = False  # power-block or octave-dyad shape (style idiom)


def enumerate_event_candidates(
    pitches: list[int],
    open_pitches: list[int],
    min_fret: int = 0,
    max_fret: int = 20,
    max_span: int = 4,
    prefer_pos: float | None = None,
    prefer_open: bool = True,
    max_candidates: int = 18,
    style: str | StyleWeights | None = None,
    playability: bool | PlayabilityWeights | None = None,
) -> list[Candidate]:
    """Generate top playable string/fret assignments for a single beat's pitches."""
    sw = resolve_style(style)
    pw = resolve_playability(playability)
    num_strings = len(open_pitches)
    # Deduplicate and clamp pitches; cap to instrument string count (keep lowest bass + highest melody + inner)
    uniq = sorted({clamp_pitch_to_range(p, open_pitches, max_fret=max_fret) for p in pitches})
    if len(uniq) > num_strings:
        # Keep lowest root + top notes
        uniq = [uniq[0]] + uniq[-(num_strings - 1) :]

    # If a pitch still has no valid position in [min_fret, max_fret], relax min_fret to 0
    per_pitch_pos: list[list[tuple[int, int]]] = []
    for p in uniq:
        pos = pitch_to_positions(p, open_pitches, min_fret=min_fret, max_fret=max_fret)
        if not pos:
            pos = pitch_to_positions(p, open_pitches, min_fret=0, max_fret=24)
        if pos:
            per_pitch_pos.append(pos)

    if not per_pitch_pos:
        return []

    def build_candidates(span_limit: int) -> list[Candidate]:
        cands: list[Candidate] = []
        # Prevent combinatorial explosion when >4 notes: prune per-pitch options to max 4 closest to prefer_pos/low frets
        pruned_lists = []
        for pos_list in per_pitch_pos:
            if len(per_pitch_pos) >= 4 and len(pos_list) > 4:
                target = prefer_pos if prefer_pos is not None else 3.0
                pos_list = sorted(pos_list, key=lambda sf: abs(sf[1] - target))[:4]
            pruned_lists.append(pos_list)

        for combo in itertools.product(*pruned_lists):
            strings = [sf[0] for sf in combo]
            if len(set(strings)) != len(strings):
                continue  # two notes cannot share one string

            frets = [sf[1] for sf in combo]
            fretted = [f for f in frets if f > 0]
            span = (max(fretted) - min(fretted)) if len(fretted) >= 2 else 0
            if span > span_limit:
                continue

            hand_pos = float(sum(fretted)) / len(fretted) if fretted else 1.5
            min_f = min(fretted) if fretted else 0

            # Style shape idioms (rock/post-punk): adjacent-string root-5th /
            # root-8ve power block, and skip-one-string octave dyad.  The
            # +2-fret offset is the standard shape on fourths-tuned strings.
            combo_pitches = [open_pitches[s_ - 1] + f_ for s_, f_ in combo]
            by_low = sorted(combo, key=lambda sf: -sf[0])  # low string first
            is_power_block = (
                len(combo) in (2, 3)
                and max(strings) - min(strings) == len(combo) - 1
                and by_low[1][1] - by_low[0][1] == 2
                and (max(combo_pitches) - min(combo_pitches)) in (7, 12)
            )
            is_octave_dyad = (
                len(combo) == 2
                and abs(combo[0][0] - combo[1][0]) == 2
                and abs(combo_pitches[0] - combo_pitches[1]) == 12
                and by_low[1][1] - by_low[0][1] == 2
            )

            cost = 0.0
            # 1. Stretch penalty (higher penalty at low frets where frets are physically wider)
            if span > 0:
                stretch_weight = 1.6 if min_f <= 4 else 1.1
                if is_power_block or is_octave_dyad:
                    # The 2-fret offset is the idiom itself, not a stretch.
                    stretch_weight *= sw.dyad_stretch_mult
                cost += (span ** 1.45) * stretch_weight
                if span == 4 and min_f <= 3:
                    cost += 2.5

            # 2. Neck height / target position preference
            if prefer_pos is not None:
                cost += abs(hand_pos - prefer_pos) * 0.75
            else:
                # Mild preference for practical rhythm/lead zone (frets 0-12)
                if hand_pos > 12:
                    cost += (hand_pos - 12) * sw.high_neck_w
                else:
                    cost += hand_pos * sw.neck_w

            # 3. Open string bonus (when playing in open position)
            num_open = sum(1 for f in frets if f == 0)
            if prefer_open and hand_pos <= 5.0:
                cost -= num_open * 0.65 * sw.open_bonus_mult
            elif num_open > 0 and hand_pos > 7.5:
                # Mixing open strings with high frets is unusual unless intentional drone
                cost += num_open * 0.8
            if len(combo) == 1 and sw.lead_zone[0] <= frets[0] <= sw.lead_zone[1]:
                # Position prior: rock/post-punk lead lines live in a fretted
                # box, not collapsed into open position (tab_vision-style
                # domain-matched position prior; neutral bonus is 0).
                # Bonus grows with fret: within the lead zone the higher
                # position (shorter, brighter string) is the idiom, which
                # also counters the residual neck-height penalty.
                cost -= sw.lead_position_bonus * (0.5 + frets[0] / 24.0)
            if (is_power_block or is_octave_dyad) and by_low[0][1] == 0:
                # A block rooted on an open string cannot slide/mute as one
                # shape; fretted-root blocks are the riff idiom.
                cost += sw.block_open_root_penalty
            if len(combo) == 1 and frets[0] == 0:
                # Rock/post-punk lead lines are fretted (bend/vibrato/mute
                # control); a lone open string usually means the line was
                # collapsed into open position.  Neutral penalty is 0.
                cost += sw.open_single_penalty

            # 4. Chord ergonomics: string adjacency & natural voicing order
            barre_count = 0
            if len(combo) >= 2:
                sorted_by_str = sorted(combo, key=lambda sf: sf[0])  # string 1..6
                str_nums = [sf[0] for sf in sorted_by_str]
                str_span = max(str_nums) - min(str_nums) + 1
                skipped = str_span - len(str_nums)
                # Skipping 1 string for an octave/dyad is okay; skipping multiple is awkward
                if len(combo) == 2 and skipped == 1:
                    cost += sw.dyad_skip_cost
                else:
                    cost += skipped * 1.4

                # Power chord (root + 5th, or root + 5th + oct) standard shape bonus
                if len(combo) in (2, 3) and skipped == 0:
                    # Check if fret increases by +2 on next higher string (e.g. 6-5, 5-7)
                    f_by_low = [sf[1] for sf in reversed(sorted_by_str)]
                    if len(f_by_low) >= 2 and (f_by_low[1] - f_by_low[0]) == 2:
                        cost -= 1.2
                if is_power_block:
                    cost -= sw.power_block_bonus
                if is_octave_dyad:
                    cost -= sw.octave_dyad_bonus

                # Barre recognition: >=3 notes sharing the minimum fret across
                # >=3 strings is a standard barre shape, not a stretch.
                if fretted and len(combo) >= 3:
                    barre_count = sum(1 for f in frets if f == min(fretted) and f > 0)
                    if barre_count >= 3:
                        # 0.5 (was 1.6): corpus accuracy unchanged,
                        # isolated barre shapes 76.7% -> 100%, Verse1
                        # drone+high-position 87.3% -> 89.8%.
                        cost -= 0.5 + sw.barre_bonus_extra

                # Natural pitch-string monotonicity (higher pitch on thinner string)
                pitches_by_str = [open_pitches[s - 1] + f for s, f in sorted_by_str]
                for i in range(len(pitches_by_str) - 1):
                    if pitches_by_str[i] < pitches_by_str[i + 1]:
                        cost += 2.2  # inverted voicing across strings

            # 5. Noise2Fret unary terms (weights default 0).  L_pc / L_CoF
            # compare against the requested pitches: zero unless the
            # note-dropping fallback below realised a subset.  L_span is
            # the paper's hinge beyond M_span frets.
            if pw.pc_w or pw.cof_w:
                cand_pc = {p_ % 12 for p_ in combo_pitches}
                req_pc = {p_ % 12 for p_ in uniq}
                cost += pw.pc_w * _pc_jaccard(cand_pc, req_pc)
                cost += pw.cof_w * _cof_distance(cand_pc, req_pc)
            if pw.span_w and span > pw.span_max:
                cost += pw.span_w * (span - pw.span_max) / pw.span_max

            notes_sorted = tuple(sorted(combo, key=lambda sf: sf[0], reverse=True))
            cands.append(Candidate(notes=notes_sorted, hand_pos=hand_pos, span=span,
                                   unary_cost=cost, barre_count=barre_count,
                                   pitches=tuple(sorted(combo_pitches)),
                                   is_block=is_power_block or is_octave_dyad))

        cands.sort(key=lambda c: c.unary_cost)
        return cands[:max_candidates]

    cands = build_candidates(max_span)
    if not cands:
        cands = build_candidates(max_span + 2)
    if not cands:
        cands = build_candidates(24)
    if not cands and len(uniq) > 2:
        # Fallback: drop middle notes to outer dyad
        return enumerate_event_candidates(
            [uniq[0], uniq[-1]],
            open_pitches,
            min_fret=0,
            max_fret=24,
            max_span=6,
            prefer_pos=prefer_pos,
            prefer_open=prefer_open,
            max_candidates=max_candidates,
            style=sw,
            playability=pw,
        )
    if not cands and len(uniq) > 1:
        # Final fallback: single root/melody note (strictly smaller -> terminates)
        return enumerate_event_candidates(
            [uniq[0]],
            open_pitches,
            min_fret=0,
            max_fret=24,
            max_span=6,
            prefer_pos=prefer_pos,
            prefer_open=prefer_open,
            max_candidates=max_candidates,
            style=sw,
            playability=pw,
        )
    return cands


def transition_cost(
    prev: Candidate,
    curr: Candidate,
    dt_beats: float,
    prev_pitches: set[int],
    curr_pitches: set[int],
    style: str | StyleWeights | None = None,
    playability: bool | PlayabilityWeights | None = None,
) -> float:
    """Cost of moving hand from prev Candidate to curr Candidate over dt_beats."""
    sw = resolve_style(style)
    pw = resolve_playability(playability)
    # Time factor: fast consecutive notes penalize big neck jumps heavily; rests allow cheap shifts
    if dt_beats <= 0.26:
        speed_mult = 1.65  # 16th note
    elif dt_beats <= 0.55:
        speed_mult = 1.25  # 8th note
    elif dt_beats <= 1.1:
        speed_mult = 0.85  # quarter note
    elif dt_beats <= 2.5:
        speed_mult = 0.45  # half note / short gap
    else:
        speed_mult = 0.18  # phrase break

    cost = 0.0
    pos_diff = abs(curr.hand_pos - prev.hand_pos)
    if pos_diff > 0.1:
        # Small shifts within 2 frets are easy; >4 frets is a full position jump
        jump_penalty = pos_diff * 0.9 + (max(0.0, pos_diff - 3.5) ** 1.5) * 0.9
        if len(prev.notes) == 1 and len(curr.notes) == 1:
            pf_, cf_ = prev.notes[0][1], curr.notes[0][1]
            if prev.notes[0][0] == curr.notes[0][0] and pf_ > 0 and cf_ > 0:
                # Post-punk idiom: sliding along one string is cheap even
                # over several frets; neutral multiplier is 1.0.
                jump_penalty *= sw.slide_shift_mult
            elif pf_ > 0 and cf_ > 0 and abs(cf_ - pf_) <= 4:
                # Within one hand position (4-fret finger span) fret
                # oscillation is finger reach, not a position shift; the
                # raw hand_pos difference over-penalises box playing.
                jump_penalty *= sw.box_shift_mult
        cost += jump_penalty * speed_mult

    # String-crossing smoothness for single-note melodies
    if len(prev.notes) == 1 and len(curr.notes) == 1:
        ps, pf = prev.notes[0]
        cs, cf = curr.notes[0]
        s_diff = abs(cs - ps)
        if prev_pitches == curr_pitches:
            # Exact same repeated note: strongly keep same string & fret!
            if (ps, pf) != (cs, cf):
                cost += 4.5
        else:
            if s_diff == 0 and abs(cf - pf) <= sw.slide_range:
                cost -= sw.same_string_bonus  # smooth same-string legato / slide
            elif s_diff == 1 and abs(cf - pf) <= 3:
                # Box bonus only inside a fretted position; open-position
                # steps are already favoured by the neck/open terms.
                box = sw.box_bonus if min(pf, cf) >= 2 else 0.0
                cost -= 0.2 + box  # clean adjacent-string box movement
            elif s_diff >= 2:
                cost += (s_diff - 1) * 1.1 * speed_mult * sw.cross_string_mult
    else:
        # Chord/dyad continuity: reward keeping common tones on the exact same string/fret
        prev_set = set(prev.notes)
        curr_set = set(curr.notes)
        shared_pitches = prev_pitches & curr_pitches
        if shared_pitches:
            kept_same_sf = len(prev_set & curr_set)
            cost -= kept_same_sf * 0.6
        # Penalize huge average string-group jump in tight rhythm
        prev_avg_s = sum(s for s, _ in prev.notes) / len(prev.notes)
        curr_avg_s = sum(s for s, _ in curr.notes) / len(curr.notes)
        cost += abs(curr_avg_s - prev_avg_s) * 0.45 * speed_mult

    # Rock idiom: staying in barre shapes across a progression (the hand
    # keeps one shape family and slides it) is cheaper than re-gripping.
    if (sw.barre_coherence and prev.barre_count >= 3 and curr.barre_count >= 3
            and pos_diff <= 5.0):
        cost -= sw.barre_coherence
    # Sliding one power/octave block shape along the neck is the riff idiom;
    # without this the shift penalty alone re-collapses it to open strings.
    if sw.block_coherence and prev.is_block and curr.is_block:
        cost -= sw.block_coherence

    # Noise2Fret transition terms (weights default 0): L_str is the Jaccard
    # distance of active-string sets; L_pos the mean absolute fret change
    # on strings active (and fretted) in both events.
    if pw.str_w:
        prev_strings = {s_ for s_, _ in prev.notes}
        curr_strings = {s_ for s_, _ in curr.notes}
        cost += pw.str_w * _pc_jaccard(prev_strings, curr_strings) * speed_mult
    if pw.pos_w:
        prev_fret = {s_: f_ for s_, f_ in prev.notes if f_ > 0}
        curr_fret = {s_: f_ for s_, f_ in curr.notes if f_ > 0}
        shared = prev_fret.keys() & curr_fret.keys()
        if shared:
            cost += pw.pos_w * speed_mult * (
                sum(abs(curr_fret[s_] - prev_fret[s_]) for s_ in shared) / len(shared))

    return cost


def solve_fingering(
    events: list[dict[str, Any]],
    tuning: str | list[int] = "standard",
    capo: int = 0,
    min_fret: int = 0,
    max_fret: int = 20,
    max_span: int = 4,
    prefer_pos: float | None = None,
    prefer_open: bool = True,
    style: str | StyleWeights | None = None,
    playability: bool | PlayabilityWeights | None = None,
) -> list[list[tuple[int, int]]]:
    """
    Solve optimal string/fret assignments for a sequence of pitch events.

    Each item in `events` is a dict with:
      - "pitches": list[int]  (MIDI pitches; empty list = rest)
      - "beat_pos": float     (optional cumulative beat index for dt calculation)

    Returns a list aligned with `events`, where each entry is a list of (string_1based, fret).

    `style` ("rock" / "post-punk" / StyleWeights / None) applies a
    domain-matched fingering prior; None is the original neutral solver.
    `playability` (True / PlayabilityWeights / None) enables the Noise2Fret
    cost terms.  Both default off.
    """
    sw = resolve_style(style)
    pw = resolve_playability(playability)
    open_pitches = resolve_tuning(tuning, capo=capo)
    if not events:
        return []

    non_empty_indices: list[int] = []
    cand_lists: list[list[Candidate]] = []
    pitch_sets: list[set[int]] = []
    beat_positions: list[float] = []

    for idx, ev in enumerate(events):
        pitches = [int(p) for p in ev.get("pitches", []) if p is not None]
        if not pitches:
            continue
        cands = enumerate_event_candidates(
            pitches,
            open_pitches,
            min_fret=min_fret,
            max_fret=max_fret,
            max_span=max_span,
            prefer_pos=prefer_pos,
            prefer_open=prefer_open,
            style=sw,
            playability=pw,
        )
        if not cands:
            continue
        non_empty_indices.append(idx)
        cand_lists.append(cands)
        pitch_sets.append({clamp_pitch_to_range(p, open_pitches, max_fret=max_fret) for p in pitches})
        beat_positions.append(float(ev.get("beat_pos", idx * 0.5)))

    result: list[list[tuple[int, int]]] = [[] for _ in events]
    if not cand_lists:
        return result

    # Viterbi DP
    n = len(cand_lists)
    dp: list[list[float]] = [[c.unary_cost for c in cand_lists[0]]]
    back: list[list[int]] = [[-1] * len(cand_lists[0])]

    for t in range(1, n):
        dt = max(0.125, beat_positions[t] - beat_positions[t - 1])
        prev_cands = cand_lists[t - 1]
        curr_cands = cand_lists[t]
        prev_dp = dp[t - 1]
        curr_dp: list[float] = []
        curr_back: list[int] = []
        for j, c_curr in enumerate(curr_cands):
            best_val = float("inf")
            best_i = 0
            for i, c_prev in enumerate(prev_cands):
                val = prev_dp[i] + transition_cost(
                    c_prev, c_curr, dt, pitch_sets[t - 1], pitch_sets[t],
                    style=sw, playability=pw,
                )
                if val < best_val:
                    best_val = val
                    best_i = i
            curr_dp.append(best_val + c_curr.unary_cost)
            curr_back.append(best_i)
        dp.append(curr_dp)
        back.append(curr_back)

    # Backtrack
    best_last = min(range(len(dp[-1])), key=lambda i: dp[-1][i])
    chosen_idx = [0] * n
    chosen_idx[-1] = best_last
    for t in range(n - 1, 0, -1):
        chosen_idx[t - 1] = back[t][chosen_idx[t]]

    for t, orig_idx in enumerate(non_empty_indices):
        result[orig_idx] = list(cand_lists[t][chosen_idx[t]].notes)

    return result


def revoice_tab_json(
    score: dict[str, Any],
    track_index: int = 0,
    tuning: str | None = None,
    capo: int | None = None,
    prefer_pos: float | None = None,
    prefer_open: bool = True,
    max_fret: int = 20,
    style: str | StyleWeights | None = None,
    playability: bool | PlayabilityWeights | None = None,
) -> dict[str, Any]:
    """Re-optimize string/fret fingerings on an existing tab.json track while preserving rhythms & flags."""
    track = score["tracks"][track_index]
    old_open = resolve_tuning(track.get("tuning", "standard"), capo=int(track.get("capo", 0)))
    new_tuning = tuning or track.get("tuning", "standard")
    new_capo = int(capo if capo is not None else track.get("capo", 0))
    new_open = resolve_tuning(new_tuning, capo=new_capo)

    # Duration to quarter-note beats helper
    dur_map = {"1": 4.0, "2": 2.0, "4": 1.0, "8": 0.5, "16": 0.25, "32": 0.125}

    def beat_len(d_str: str) -> float:
        s = str(d_str).strip()
        dot = s.endswith(".")
        if dot:
            s = s[:-1]
        trip = s.endswith("t")
        if trip:
            s = s[:-1]
        val = dur_map.get(s, 0.5)
        if dot:
            val *= 1.5
        if trip:
            val *= 2.0 / 3.0
        return val

    # Collect beats in arrangement-expanded order, keeping references to the
    # actual beat dicts (pattern definitions / inline measures / measures) so
    # write-back updates the declarative structure in place. Pattern bars
    # reused by the arrangement are solved once in context and written back
    # to the shared pattern definition.
    expanded_bars: list[dict[str, Any]] = []
    patterns = track.get("patterns", {}) or {}
    if track.get("arrangement"):
        for item in track["arrangement"]:
            repeat = int(item.get("repeat", 1))
            if "pattern" in item:
                pat_bars = patterns.get(item["pattern"], [])
                for _ in range(repeat):
                    expanded_bars.extend(pat_bars)
            elif "measures" in item:
                for _ in range(repeat):
                    expanded_bars.extend(item["measures"])
    expanded_bars.extend(track.get("measures", []) or [])
    # Patterns not referenced by arrangement still get revoiced.
    referenced = {id(b) for b in expanded_bars}
    for pat_bars in patterns.values():
        for b in pat_bars:
            if id(b) not in referenced:
                expanded_bars.append(b)

    events: list[dict[str, Any]] = []
    beat_refs: list[dict[str, Any]] = []  # actual beat dicts
    cur_beat = 0.0
    for m in expanded_bars:
        for b in m.get("beats", []):
            raw_notes = b.get("n", b.get("notes", []))
            pitches = []
            for n in raw_notes:
                if isinstance(n, list) and len(n) >= 2 and isinstance(n[1], int):
                    s_, f_ = int(n[0]), int(n[1])
                    if 1 <= s_ <= len(old_open):
                        pitches.append(old_open[s_ - 1] + f_)
                elif isinstance(n, dict) and isinstance(n.get("fret"), int):
                    s_, f_ = int(n["string"]), int(n["fret"])
                    if 1 <= s_ <= len(old_open):
                        pitches.append(old_open[s_ - 1] + f_)
            events.append({"pitches": pitches, "beat_pos": cur_beat})
            beat_refs.append(b)
            cur_beat += beat_len(b.get("d", b.get("duration", "8")))

    solved = solve_fingering(
        events,
        tuning=new_tuning,
        capo=new_capo,
        prefer_pos=prefer_pos,
        prefer_open=prefer_open,
        max_fret=max_fret,
        style=style,
        playability=playability,
    )

    # Snapshot pitch->flags per unique beat BEFORE any write-back.
    # Arrangement repeat>=2 expands the same beat dict several times;
    # reading flags lazily during write-back meant the second pass saw
    # notes already rewritten in the new tuning, computed their pitch
    # with the OLD tuning, found no flag, and silently dropped pm/h/b1
    # articulations (pitch stayed correct, flags vanished).
    flags_snapshot: dict[int, dict[int, Any]] = {}
    for b in beat_refs:
        if id(b) in flags_snapshot:
            continue
        pitch_to_flags: dict[int, Any] = {}
        for n in b.get("n", b.get("notes", [])):
            if isinstance(n, list) and len(n) >= 3 and isinstance(n[1], int):
                s_, f_ = int(n[0]), int(n[1])
                if 1 <= s_ <= len(old_open):
                    pitch_to_flags[old_open[s_ - 1] + f_] = n[2]
            elif isinstance(n, dict) and isinstance(n.get("fret"), int) and n.get("flags"):
                s_, f_ = int(n["string"]), int(n["fret"])
                if 1 <= s_ <= len(old_open):
                    pitch_to_flags[old_open[s_ - 1] + f_] = n["flags"]
        flags_snapshot[id(b)] = pitch_to_flags

    track["tuning"] = new_tuning
    track["capo"] = new_capo
    for b, new_sf in zip(beat_refs, solved):
        if not new_sf:
            continue
        pitch_to_flags = flags_snapshot.get(id(b), {})
        rebuilt = []
        for s_, f_ in new_sf:
            p_ = new_open[s_ - 1] + f_
            flg = pitch_to_flags.get(p_)
            rebuilt.append([s_, f_, flg] if flg else [s_, f_])
        if "n" in b:
            b["n"] = rebuilt
        else:
            b["notes"] = rebuilt
    return score


def main() -> int:
    parser = argparse.ArgumentParser(description="Playability-aware guitar fretboard fingering optimizer (Viterbi DP)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_revoice = sub.add_parser("revoice", help="Re-optimize string/fret assignments of an existing tab.json track")
    p_revoice.add_argument("input_json", help="Input tab.json file")
    p_revoice.add_argument("-o", "--out", required=True, help="Output tab.json file")
    p_revoice.add_argument("--track", type=int, default=0, help="Track index (default: 0)")
    p_revoice.add_argument("--tuning", help="Target tuning name (e.g. standard, drop_d, eb_standard)")
    p_revoice.add_argument("--capo", type=int, help="Target capo fret")
    p_revoice.add_argument("--prefer-pos", type=float, help="Target neck fret position bias (e.g. 5 or 7)")
    p_revoice.add_argument("--no-open", action="store_true", help="Disable open-string preference")
    p_revoice.add_argument("--max-fret", type=int, default=20)
    p_revoice.add_argument(
        "--style", choices=["rock", "post-punk", "none"], default=None,
        help="Domain-matched fingering prior (default: neutral solver). "
             "Mismatched styles can regress accuracy; pick per song/section.")
    p_revoice.add_argument(
        "--playability", action="store_true",
        help="Enable Noise2Fret playability cost terms (span hinge, "
             "string-set / positional continuity).")

    p_tunings = sub.add_parser("list-tunings", help="List built-in tunings")

    args = parser.parse_args()
    if args.cmd == "list-tunings":
        for k, v in TUNING_DATA["tunings"].items():
            print(f"{k:<16} | {v['name']:<30} | {' '.join(v['labels_high_to_low'])}")
        return 0

    data = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    out_data = revoice_tab_json(
        data,
        track_index=args.track,
        tuning=args.tuning,
        capo=args.capo,
        prefer_pos=args.prefer_pos,
        prefer_open=not args.no_open,
        max_fret=args.max_fret,
        style=args.style,
        playability=args.playability,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Revoiced track {args.track} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
