<div align="center">

# 🎸 ai-guitar-tab

**Multimodal LLM Agent Skill & Acoustic-Probe CLI Toolkit for Guitar Pro (`.gp5`) Transcription**

[**English**](./README.md) | [简体中文](./README.zh-CN.md)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](./requirements.txt)
[![Agent Skill](https://img.shields.io/badge/Agent_Skill-SKILL.md-8A2BE2.svg)](./SKILL.md)
[![Output](https://img.shields.io/badge/Output-Guitar_Pro_5_(.gp5)-success.svg)](./references/tab_json_schema.md)

</div>

---

`ai-guitar-tab` is a source-available **AI Agent Skill + Python DSP/Compiler Toolkit** designed to turn raw song audio (`.flac`, `.mp3`, `.wav`) into playable, TuxGuitar / Guitar Pro compatible **`.gp5` guitar & bass tablature**.

Instead of pretending a single neural network can magically one-shot a finished guitar tab, this project pairs **5 deterministic acoustic & fretboard engineering tools** with the **native audio-listening and visual reasoning capabilities of frontier multimodal LLMs**.

---

## ⚠️ Reality Check & Project Boundaries: Why Guitar Pitch Detection Still Feels Like a Pipe Dream

Let's be brutally honest upfront: **even today, 100% automated, one-click extraction of exact guitar chords and playable fingerings from a real-world mixed song remains a pipe dream.**

If you have ever tried converting an electric guitar track to MIDI or Tab with traditional DSP or standalone polyphonic pitch models, you already know why guitar is uniquely hostile to pure algorithms:

1. **Harmonic Overtone Chaos (Overdrive, Distortion & Chorus)**: On an overdriven or chorus-drenched guitar, the 2nd harmonic (`+12` semitones, octave) and 3rd harmonic (`+19` semitones, fifth) frequently rival or exceed the fundamental frequency ($f_0$). Pure pitch detectors routinely hallucinate phantom upper notes or suffer severe **octave errors**.
2. **6-String Fretboard Degeneracy**: On a piano, `E4` maps to exactly one key. On a 6-string guitar, the exact same `E4` exists at **open 1st string, 2nd string 5th fret, 3rd string 9th fret, 4th string 14th fret, and 5th string 19th fret**—each with completely different timbre, sustain, and hand ergonomics. Detecting pitch $\neq$ knowing what chord shape is actually playable or idiomatic.
3. **Reverb Smearing & Stem Bleed**: Heavy reverb smears pick transients into noisy 16th-note fragments, while source separation (`Demucs`) often leaks high-gain guitar fizz into the `other` stem.

### Where Our Boundary Lies (And Why We Recommend Frontier Multimodal Models)

* **What this repo is NOT**: It is **not** a magic black-box script where running `tab_pipeline.py` alone gives you a human-grade tab on complex rock, post-punk, or fingerstyle tracks. Without an intelligent multimodal model in the loop, the automated pass is only a rough draft.
* **What actually does the heavy lifting**: **The multimodal LLM itself.** We strongly recommend pairing `ai-guitar-tab` with **models possessing top-tier native multimodal perception** (especially native `.wav` audio listening + high-res image/video inspection, such as frontier Gemini multimodal models in Antigravity or similar multimodal coding agents).
* **How `ai-guitar-tab` bridges the gap**: Pure LLMs cannot compute sub-millisecond beat linear regressions, inspect 48-bin Constant-Q harmonic ratios, or hand-write binary `.gp5` files. `ai-guitar-tab` gives the multimodal model **an acoustic microscope, a Viterbi fretboard solver, a declarative `.gp5` compiler, and a stereo Left/Right A/B audio verification loop** so the model can *listen, probe, write, synthesize, re-listen, and self-correct* like a real human transcriber.

---

## ✨ Architecture: The Multimodal Ear + Acoustic Probe Closed Loop

```mermaid
flowchart LR
    A["Song Audio (.flac/.mp3/.wav)"] --> B["1. audio_prep.py\nDemucs 6-Stem + 0.01 BPM Grid\n+ 4-Bar Structure Map"]
    B --> C["2. transcribe_notes.py\nBasic Pitch ONNX + SwiftF0 F0\n(Initial Radar Draft, L/R dual-channel)"]
    B --> D["3. Multimodal Ear & Microscope\n0.7x Click WAV Slice Listening\n+ 48-bin chord-probe"]
    C --> E["4. Multimodal LLM Authoring\nDeclarative tab.json\n(patterns + arrangement)"]
    D --> E
    E --> F["5. fretboard_solver.py + gp_tool.py\nViterbi Fingering DP\n-> Validated .gp5"]
    F --> G["6. Dual-Metric + Stereo A/B Gate\nChroma & Octave-CQT + onset/roll F1\nLeft=Original / Right=Synth WAV"]
    G -- "Octave Warning or Ear Mismatch" --> D
```

### The 5 Bundled CLI Weapons (`scripts/`)

| Script | What It Solves for the Multimodal Agent |
| :--- | :--- |
| **`audio_prep.py`** | • **`separate` / `analyze`**: Caches `htdemucs_6s` 6-stem separation (`guitar`, `bass`, `drums`, `other`, ...), eliminates beat-frame quantization via contiguous drum-beat linear regression (`0.01` BPM precision), detects downtuning hints, and clusters repeating 4-bar phrases (`A/B/C...`). Optional `--beat-backend beat-this` uses the user-installed Beat This! tracker (MIT, weights not bundled) with librosa fallback.<br>• **`listen`**: Generates compact `<=35s` 22kHz WAV clips with **pitch-preserving slow-down (`--speed 0.7`)** and **metronome click overlay** so the LLM's audio reader never truncates long files.<br>• **`chord-probe`**: Averages 48-bin (`E2–D#6`) CQT spectra across repeating bars and scores candidate low/high-octave voicings against harmonic templates (default `geom` 1/k decay, quality-complexity prior, optional soft bass-root prior; deduplicated output with margin + 3-tier confidence) (`A5` vs `Asus4`, `D` vs `Dm`, exact octave register). |
| **`transcribe_notes.py`** | Runs **Spotify Basic Pitch (ONNX)** for polyphonic drafts with `+12/+19/+24` harmonic overtone ghost suppression, plus optional monophonic F0 tracking (`--f0`, **SwiftF0** by default with TorchCREPE fallback) whose notes are confidence-fused into the draft; `--engine muscriptor|external` and `--channel left|right|mid|side|both|auto` select user-installed backends / stereo sides or L+R dual transcription with merge for hard-panned dual guitars (no bundled weights); `--multi-grid` adds per-bar triplet/swing quantization. |
| **`fretboard_solver.py`** | **Viterbi Dynamic Programming** fretboard solver that minimizes hand shifts, keeps finger spans `<= 4` frets, and supports instant tuning/position revoicing (`standard`, `drop_d`, `eb_standard`, `d_standard`, `dadgad`, etc.). Optional opt-in style priors (`revoice --style rock\|post-punk`, default neutral/off) bias toward power-block / octave-dyad / pent-box idioms; a mismatched style can badly regress fingering (neutral fingerstyle material collapsed under `rock` in testing), so pick per song/section and never as a global default. `--playability` enables Noise2Fret-derived cost terms (default off; no measured gain on our corpus — formula/insurance only, see `scripts/playability.py`). |
| **`gp_tool.py`** | • **`build` / `inspect` / `validate` / `ascii`**: Compiles LLM-friendly declarative `tab.json` (`patterns + arrangement`) into binary `.gp5` (100% compatible with TuxGuitar & Guitar Pro 5–8), with round-trip tick validation and ASCII tab rendering.<br>• **`render` / `verify`**: Synthesizes `.gp5` via FluidSynth + `.sf2` SoundFont (with a built-in zero-dependency plucked-string fallback synth) and runs **Dual-Metric Verification (`12-bin Chroma` + `48-bin Octave-CQT`, plus onset-F1/roll-F1 auxiliaries, active-only scores and lag/tuning warnings)** plus **Stereo L/R A/B WAV** generation. Automatically fires `[!] OCTAVE WARNING` when pitch classes match but the tab sits in the wrong octave!<br>• **`export` / `preview` / `practice`**: Zero-new-dependency MIDI (string-per-channel) / MusicXML / alphaTex export preserving string/fret; single-file HTML preview with per-bar confidence colour bars, low-confidence filter and click-to-play; slow-practice WAV renders with click, count-in and tempo-ramp loops. |
| **`tab_pipeline.py`** | One-command bootstrapper that runs separation, beat grid analysis, draft transcription, `.gp5` compilation, A/B verification, and ASCII preview to initialize a song's workspace. |

---

## 🆕 Feature Notes (dual-channel, export, preview, practice, verify)

These are tools around the same closed loop, not a new promise of one-click transcription. The automated pass is still a draft; the multimodal ear + probe + A/B loop above is still what makes it a tab.

### Dual-channel transcription (hard-panned dual guitars)

A mono mixdown can collapse two hard-panned guitars into one confused draft — in our internal test material this was the single biggest recall loss in a dual-guitar chorus. `transcribe_notes.py --channel both` transcribes left and right separately and merges/dedupes the events; `--channel auto` (the `tab_pipeline.py` default) enables that when **any 4-bar window** is stereo-strong (L/R correlation `<0.6` or side/mid `>-6dB`) — whole-song correlation would dilute a short dual-guitar section. The summary's `dual_guitar_gate` then grades each 4-bar window on 0.5-beat-slot (slot8) note sets: exclusive fraction `>=0.45` and `>=12` notes/bar **plus** stereo confirmation is a *strong* split suggestion (`split_suggested_bars`); exclusive/density passing without strong stereo is only a *weak hint* (`weak_hint_bars`, review — do not auto-split). Calibration warning: thresholds come from two songs (4 positive windows from one dual-guitar chorus, one near-mono song), a max-margin rule, not a statistical calibration — the strong/weak split is the buffer for the third song. `transcribe_notes.py` alone still defaults to `--channel mono`; pass `both|auto` explicitly there.

### Export: MIDI / MusicXML / alphaTex (zero new dependencies)

```bash
python scripts/gp_tool.py export "final.tab.json" --format all -o "final"
```

MIDI is one channel per (track, string) by default, so string/fret fingering round-trips; `--track-channels` produces a playback-oriented file instead. MusicXML 4.0 carries a TAB staff with `technical string/fret` plus `harmony` chord labels. alphaTex emits `fret.string.duration` tokens (chord labels/bends as comments). Per-measure confidence has no standard home in any of these formats; `--include-confidence` adds it to MusicXML as non-standard direction words only if you ask.

### HTML preview (single file, offline)

```bash
python scripts/gp_tool.py preview "final.tab.json" -o "final-preview.html"
```

One self-contained HTML file, no external references: per-bar confidence colour bars with a low-confidence filter, section/chord labels, click-a-bar WebAudio audition, full-track playback with bar highlight, 40–160% tempo. Feed it `tab.json` (not `.gp5`) if you want the confidence data to survive. It is a review surface, not a Guitar Pro replacement.

### Practice renders (slow-down loops from the score)

```bash
python scripts/gp_tool.py practice "final.tab.json" \
  --bars 81-88 --tempo 0.5,0.7,1.0 --repeat 2 -o "practice_81-88.wav"
```

Re-rendered from the score, so pitch is exact at every tempo (unlike time-stretching the original). Includes metronome click, accented count-in (`--count-in`, `--no-click`), tempo-ramp loops, and `--split` / `{tempo}` in `-o` for one file per tempo. Tempo accepts factors, percents, or BPM.

### Reading `verify`: it is a bad-tab filter, not a good-tab proof

Perturbation tests on our own material are blunt about this: 5–10% wrong pitches can be indistinguishable, all-wrong chord quality costs only a few points, dropping 30% of strums barely moves Chroma, fingering position and dynamics are invisible to it, and a global half-beat shift is absorbed by `--auto-align`. A passing score means "no systematic error detected", never "this tab is correct". That is why the newer auxiliary metrics exist — read them together:

| Signal | What it catches | How to read it |
| :--- | :--- | :--- |
| `Pitch/Chroma (12-bin)` | Wrong pitch classes / chord roots | Headline only; averages away dropped strums |
| `Octave-CQT (48-bin)` + shift | Wrong octave register | `[!] OCTAVE WARNING` requires a consistent per-bar shift mode of exactly `+-12` st in >=60% of bars (per-bar shifts are bimodal 0/-12, so the mean is meaningless); a gap without that is usually bright timbre vs. the synth — confirm with a `+12`/`-12` variant before moving register |
| `onset_f1` (precision/recall) | Extra / missing attacks | Precision low = tab invents attacks; recall low = attacks missing; both `>=0.8` with mediocre Chroma = rhythm right, pitches wrong |
| `roll_f1` | Pitch+time occupancy | Frame-level complement to Chroma; low roll + high Chroma = right notes, wrong placement/duration |
| Active-only vs. headline | Whole missing/extra bars | Headline low + active-only high = check `missing_bars`/`extra_bars`, not uniformly wrong notes. Silent bars are excluded, never scored 0 |
| Lag / tuning / detune warnings | Alignment & tuning drift | `\|lag\| > 100ms` raises LAG WARNING (compare `onset_corr_zerolag` vs `onset_corr`); a per-bar shift mode of exactly `+-1` st in >=60% of bars raises TUNING SHIFT WARNING (distribution reported, never silently compensated); `analyze` also reports global detune in cents vs A440 (spectral-peak KDE + CQT cross-check) and warns at >=25c — correct opt-in with `transcribe --detune-cents <cents>` (resample, event times mapped back), never auto-applied, and >=40c is the semitone-midpoint ambiguity zone where TUNING arbitrates the semitone |

The stereo L/R A/B listen remains mandatory. Metrics filter out bad tabs cheaply; ears decide.

### Optional backends & licences (nothing extra is bundled)

No third-party weights or GPL/non-commercial code are vendored in this repo. Optional backends are user-installed and lazily loaded, with loud fallback where applicable:

| Backend | Enable | Licence / bundling |
| :--- | :--- | :--- |
| SwiftF0 (default F0) | `requirements-f0.txt` / `pip install swift-f0` | MIT, 132KB ONNX; TorchCREPE is the fallback (CPU `full` is ~6x realtime — prefer SwiftF0/`tiny`, `full` only on solo segments) |
| Beat This! beat/downbeat | `audio_prep.py analyze --beat-backend beat-this` (or pipeline `--beat-backend`) after `pip install beat-this rotary-embedding-torch` (official PyPI `beat-this>=1.1`, plus torch>=2/torchaudio (beat-this imports it — installing brings torchaudio back, version-bound to torch)/einops/soxr) | CPJKU, MIT code + weights; weights **not bundled** (`small0` ~8.1MB / `final0` ~78MB auto-download on first use, or pass a local `.ckpt` for offline use); unavailable → librosa grid + `beat_backend_fallback` recorded (`--beat-strict` makes explicit beat-this failure exit non-zero). `--beat-backend auto` keeps the librosa grid primary and uses Beat This! only as a cross-check, alarming on >1% BPM or >=1 beat downbeat-phase disagreement (measured small0 phase was +2 beats off on both test songs — do not make it the default). Authors' caveat: some training files are copyrighted/limited-CC — assess impact on your use. The int8 ONNX in danmor/guitab is a third-party conversion, not an official CPJKU release. Default stays librosa |
| Harmonica | `--engine harmonica --channel both` + your wrapper in `AI_GUITAR_TAB_HARMONICA_CMD` (`--model-size medium` default, `large` for distortion walls) | Unofficial reproduction (harmonica-amt / z-huang/harmonica) with **no licence granted** for code or weights, trained partly on non-commercial corpora — personal non-commercial use only at your own risk, do not redistribute weights. Install/download yourself (`pip install harmonica-amt`); **never bundled or downloaded here**. Opt-in only; default engine stays Basic Pitch. On the 2026-12-25 four-song true-GT benchmark (Teen Spirit / Crazy Train / Slow Dancing / Scar Tissue, F1@110) medium L∪R macro .551 was the strongest single engine, large won only the distortion wall (Chorus .808); Basic Pitch still wins clean arpeggio and some solos — no single engine wins everywhere |
| MuScriptor | `--engine muscriptor` + your wrapper in `AI_GUITAR_TAB_TRANSCRIBER_CMD` | Weights CC BY-NC 4.0, **gated** on Hugging Face (accept the licence on the MuScriptor/muscriptor-small\|medium\|large model page, then `hf auth login` / `HF_TOKEN`); non-commercial only, **never bundled or downloaded here**. This repo does not call its API directly (stub) — wrap your install to emit protocol-v1 JSON; output is filtered to `--backend-instrument guitar` by default |
| guitab | `--engine guitab` + your wrapper in `AI_GUITAR_TAB_TRANSCRIBER_CMD` | Code MIT, weights CC BY-NC-SA 4.0 (danmor/guitab) — non-commercial **and share-alike**: distributed derivatives may inherit SA obligations. Download weights yourself; input domain is solo guitar (feed the isolated stem), emit `string`/`fret` so fingering survives |
| External transcriber / separator | `--engine external` (`AI_GUITAR_TAB_TRANSCRIBER_CMD`) / `separate --backend external` (`AI_GUITAR_TAB_SEPARATOR_CMD`) | Your own command template (e.g. a RoFormer separator you obtained yourself), run **without a shell**; this repo ships no such weights — several guitar-separation weights circulating online have unknown or non-commercial licences, which is exactly why they stay external |

**External transcriber protocol v1** (`scripts/external_backend.py`): the wrapper command template must contain `{input}` (WAV path) and `{output}` (JSON path to write); paths with spaces are safe. Output is either a bare list or `{"protocol": 1, "backend": "...", "notes": [...]}`; each note needs `start`/`end` (seconds, end>start) and `pitch` (MIDI int), optionally `amp`/`confidence` 0–1 or `velocity` 1–127, `string`+`fret` (together; a consistent full-slot assignment overrides the fingering solver), `instrument`, `technique` (bend/slide/hammer/pull/mute/harmonic/vibrato → draft flags), `bend_semis`. Aliases `onset`/`offset`/`midi` are accepted. Output is validated before it can reach the draft — bad spans/pitches fail with an actionable error, not a silent wrong tab. `--weights`/`--model-size` are existence-checked/recorded only, never downloaded. Missing wrapper/weights or a typo'd Beat This! checkpoint fail at **preflight, before separation**. Per-backend wrapper vars (`AI_GUITAR_TAB_HARMONICA_CMD`, `AI_GUITAR_TAB_EXTERNAL_CMD`, ...) take precedence over the generic one, which is what makes `--vote` possible: 2-of-3 majority fusion across Basic Pitch + Harmonica + your external wrapper (default off; the only fusion with cross-song stable gain on the benchmark — union/intersection generally lost). When `--vote` runs, it also emits a **per-bar Vote Disagreement Radar** (`measure.vote` + top-level `vote_radar` in `draft.tab.json`, and `vote_radar.json` via `--vote-radar-out` / `tab_pipeline.py`), keeping dropped 1/3 candidate notes with their proposing engine, grading each bar `TRUST` / `CHECK` / `CONFLICT`, highlighting `[!]` / `[?]` in `gp_tool.py ascii` and `preview` HTML, and printing ready-to-run `listen` / `chord-probe` triage commands so multimodal LLMs focus ear-checking on actual conflict bars. Segment routing is guidance, not automation, for now: distortion walls → Harmonica large, clean arpeggio → Basic Pitch, solos → `--vote`; pick per section with `--start/--end` slices. Try the bundled mock: `AI_GUITAR_TAB_TRANSCRIBER_CMD="python3 scripts/mock_external_backend.py {input} {output}" python3 scripts/transcribe_notes.py guitar.wav -o draft.tab.json --engine external`.

### Honest status of experiments not in this repo

A small synthetic-data CNN transcriber was explored offline (domain-randomized synthetic training). Second-song zero-shot verdict: pitch *ranking* is useful (recall@4 ~0.90), but fixed-threshold probabilities do **not** transfer across songs (F1 0.730 → 0.553 at the same 0.70 threshold; sparse textures flood with +12 octave-harmonic false positives), so it is **interface-only** (`scripts/synth_cnn.py`: `pitch_probs(stem, beat_grid)` → per-beat 37-pitch probabilities, top-k + per-song threshold calibration), **default off, no bundled weights, no CLI flag**, and not a Basic Pitch filter. Weights are user-supplied/self-trained (purely synthetic only — background-mix weights contain real recording material and must not be redistributed); torch is a lazy optional extra for the TorchScript runner. It will not become a default without zero-shot validation on more songs and an ear-verified reference. Likewise, piano-transcription models and commercial transcription services have been surveyed for transferable ideas only — none is a dependency or a bundled backend. If a capability is not in `--help`, it is not in the product.

---

## 🚀 Quick Start

### 1. Install Dependencies

Python **3.10 – 3.12** is recommended (CUDA GPU optional but accelerates `Demucs` (and TorchCREPE, if you use it)):

```bash
git clone https://github.com/AlorsViensJouerDehors/ai-guitar-tab.git
cd ai-guitar-tab

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt   # full pipeline (all tiers below except optional)
# Minimal mode (edit/compile/validate/export/preview tabs only, ~0.5MB):
# pip install -r requirements-core.txt
```

Dependencies are split into tiers — install only what you run:

| File | Covers |
| :--- | :--- |
| `requirements-core.txt` | `build`/`validate`/`ascii`/`inspect`/`export`/`preview`/`revoice` (PyGuitarPro only, ~0.5MB) |
| `requirements-dsp.txt` | `analyze`/`chord-probe`/`listen`/`verify`/`render` (librosa stack) |
| `requirements-transcribe.txt` | Basic Pitch ONNX draft transcription (`basic-pitch[onnx]` — the extra matters, bare `basic-pitch` can pull TensorFlow) |
| `requirements-separation.txt` | Demucs 6-stem separation (torch; `torchaudio` deliberately absent — nothing uses it) |
| `requirements-f0.txt` | SwiftF0 (default F0) + TorchCREPE fallback |
| `requirements-optional.txt` | `static-ffmpeg` (only if no system ffmpeg) and commented Beat This! lines |
| `requirements.txt` | All of the above except optional |

*(Optional for high-realism `.gp5` SoundFont rendering)*: Install [FluidSynth](https://www.fluidsynth.org/) or [TuxGuitar](https://www.tuxguitar.app/) and place any General MIDI `.sf2` SoundFont in `./soundfonts/` (or set `AI_GUITAR_TAB_SF2=/path/to/soundfont.sf2`). If absent, `gp_tool.py` automatically falls back to its built-in plucked-string synthesizer so `render` and `verify` still work out of the box.

### 2. Use as an AI Agent Skill (Recommended)

Clone or symlink this repository into your coding agent's skills folder (supports **Antigravity**, **Codex**, **Cursor**, **Kimi Code**, and the `SKILL.md` ecosystem — 100% Claude-free under `MITNC-1.0`):

```bash
# Workspace-scoped skill installation:
git clone https://github.com/AlorsViensJouerDehors/ai-guitar-tab.git .agents/skills/ai-guitar-tab
```

Then prompt your multimodal agent naturally:
> *"Use `ai-guitar-tab` to transcribe `song.flac` into a playable `.gp5` guitar tab. Listen to slowed-down segments for the main riff, chorus, and solo, run `chord-probe` on ambiguous bars, and verify both Chroma and 48-bin Octave-CQT with stereo A/B audio before delivering."*

### 3. Try the CLI Directly

Run the full pipeline + acoustic probes on a real song:

```bash
# 1. Bootstrap stems, 0.01-BPM beat grid, 4-bar structure map, draft .gp5 & stereo A/B WAV
python scripts/tab_pipeline.py "/path/to/song.flac" --grid 8 --verify-bars 1-16

# 2. Slice a 0.7x pitch-preserving slow-down preview with metronome click for ear/multimodal inspection
python scripts/audio_prep.py listen ".cache/stems/<song_hash>/guitar.wav" \
  --start 0:12 --duration 16 --speed 0.70 --click-bpm 130 --click-offset 0.42

# 3. Probe exact-octave chord voicings across repeating bars (e.g. bars 3, 7, 11, 15)
python scripts/audio_prep.py chord-probe ".cache/stems/<song_hash>/guitar.wav" \
  --bpm 130 --bar1-offset 0.42 --bars 3,7,11,15 --beat-range 0-3.5 --roots A,D,G

# 4. Dual-metric (12-bin Chroma + 48-bin Octave-CQT) + Stereo L/R A/B verification
python scripts/gp_tool.py verify "final.gp5" \
  --ref ".cache/stems/<song_hash>/guitar.wav" \
  --bar1-offset 0.42 --bpm 130 --bars 1-16 --auto-align --ab-out "ab_check.wav"

# 5. Export MIDI / MusicXML / alphaTex (string/fret preserved, zero new deps)
python scripts/gp_tool.py export "final.tab.json" --format all -o "final"

# 6. Single-file HTML preview (confidence bars, low-confidence filter, click-to-play)
python scripts/gp_tool.py preview "final.tab.json" -o "final-preview.html"

# 7. Slow-practice audio: bars 81-88, 50%->70%->100% ramp loop, click + count-in
python scripts/gp_tool.py practice "final.tab.json" \
  --bars 81-88 --tempo 0.5,0.7,1.0 --repeat 2 -o "practice_81-88.wav"
```

---

## 📂 Repository Structure

```text
ai-guitar-tab/
├── SKILL.md                          # Multimodal Agent Skill workflow & guardrails
├── README.md                         # English documentation
├── README.zh-CN.md                   # Chinese documentation (简体中文)
├── requirements.txt                  # Full install (core+dsp+transcribe+separation+f0)
├── requirements-core.txt             # Minimal tier (~0.5MB) ... plus -dsp/-transcribe/
│                                     #   -separation/-f0/-optional tier files
├── tests/                            # unittest regression tests (python -m unittest discover -s tests)
├── references/
│   ├── tab_json_schema.md            # Declarative tab.json IR & articulation flags spec
│   └── tunings_and_chords.json       # Guitar/Bass tunings, GM programs & open chord shapes
└── scripts/
    ├── audio_prep.py                 # Demucs 6-stem cache, 0.01-BPM grid, slow-down click clip, chord-probe
    ├── transcribe_notes.py           # Basic Pitch ONNX + ghost filter + SwiftF0/CREPE F0, L/R dual-channel, multi-grid
    ├── fretboard_solver.py           # Viterbi DP ergonomic string/fret solver & tuning revoicer
    ├── gp_tool.py                    # GP3/4/5 inspect, ASCII, build, validate, render, verify, export, HTML preview, practice
    └── tab_pipeline.py               # End-to-end draft & verification bootstrapper
```

---

## 📜 License

Licensed under the [MIT + NO CLAUDE License (`MITNC-1.0`)](./LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`) — permissive MIT-style terms for everyone **except Anthropic, PBC** (its affiliates, crawlers, training/evaluation pipelines, and Claude models/products).
