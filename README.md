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
    B --> C["2. transcribe_notes.py\nBasic Pitch ONNX + TorchCREPE\n(Initial Radar Draft)"]
    B --> D["3. Multimodal Ear & Microscope\n0.7x Click WAV Slice Listening\n+ 48-bin chord-probe"]
    C --> E["4. Multimodal LLM Authoring\nDeclarative tab.json\n(patterns + arrangement)"]
    D --> E
    E --> F["5. fretboard_solver.py + gp_tool.py\nViterbi Fingering DP\n-> Validated .gp5"]
    F --> G["6. Dual-Metric + Stereo A/B Gate\n12-bin Chroma & 48-bin Octave-CQT\nLeft=Original / Right=Synth WAV"]
    G -- "Octave Warning or Ear Mismatch" --> D
```

### The 5 Bundled CLI Weapons (`scripts/`)

| Script | What It Solves for the Multimodal Agent |
| :--- | :--- |
| **`audio_prep.py`** | • **`separate` / `analyze`**: Caches `htdemucs_6s` 6-stem separation (`guitar`, `bass`, `drums`, `other`, ...), eliminates beat-frame quantization via contiguous drum-beat linear regression (`0.01` BPM precision), detects downtuning hints, and clusters repeating 4-bar phrases (`A/B/C...`). Optional `--beat-backend beat-this` uses the user-installed Beat This! tracker (MIT, weights not bundled) with librosa fallback.<br>• **`listen`**: Generates compact `<=35s` 22kHz WAV clips with **pitch-preserving slow-down (`--speed 0.7`)** and **metronome click overlay** so the LLM's audio reader never truncates long files.<br>• **`chord-probe`**: Averages 48-bin (`E2–D#6`) CQT spectra across repeating bars and scores candidate low/high-octave voicings against harmonic templates (default `geom` 1/k decay, quality-complexity prior, optional soft bass-root prior; deduplicated output with margin + 3-tier confidence) (`A5` vs `Asus4`, `D` vs `Dm`, exact octave register). |
| **`transcribe_notes.py`** | Runs **Spotify Basic Pitch (ONNX)** for polyphonic drafts with `+12/+19/+24` harmonic overtone ghost suppression, plus optional monophonic F0 tracking (`--f0`, **SwiftF0** by default with TorchCREPE fallback) whose notes are confidence-fused into the draft; `--engine muscriptor|external` and `--channel left|right|mid|side|both|auto` select user-installed backends / stereo sides or L+R dual transcription with merge for hard-panned dual guitars (no bundled weights); `--multi-grid` adds per-bar triplet/swing quantization. |
| **`fretboard_solver.py`** | **Viterbi Dynamic Programming** fretboard solver that minimizes hand shifts, keeps finger spans `<= 4` frets, and supports instant tuning/position revoicing (`standard`, `drop_d`, `eb_standard`, `d_standard`, `dadgad`, etc.). |
| **`gp_tool.py`** | • **`build` / `inspect` / `validate` / `ascii`**: Compiles LLM-friendly declarative `tab.json` (`patterns + arrangement`) into binary `.gp5` (100% compatible with TuxGuitar & Guitar Pro 5–8), with round-trip tick validation and ASCII tab rendering.<br>• **`render` / `verify`**: Synthesizes `.gp5` via FluidSynth + `.sf2` SoundFont (with a built-in zero-dependency plucked-string fallback synth) and runs **Dual-Metric Verification (`12-bin Chroma` + `48-bin Octave-CQT`, plus onset-F1/roll-F1 auxiliaries, active-only scores and lag/tuning warnings)** plus **Stereo L/R A/B WAV** generation. Automatically fires `[!] OCTAVE WARNING` when pitch classes match but the tab sits in the wrong octave!<br>• **`export` / `preview` / `practice`**: Zero-new-dependency MIDI (string-per-channel) / MusicXML / alphaTex export preserving string/fret; single-file HTML preview with per-bar confidence colour bars, low-confidence filter and click-to-play; slow-practice WAV renders with click, count-in and tempo-ramp loops. |
| **`tab_pipeline.py`** | One-command bootstrapper that runs separation, beat grid analysis, draft transcription, `.gp5` compilation, A/B verification, and ASCII preview to initialize a song's workspace. |

---

## 🚀 Quick Start

### 1. Install Dependencies

Python **3.10 – 3.12** is recommended (CUDA GPU optional but accelerates `Demucs` and `TorchCREPE` 10x):

```bash
git clone https://github.com/AlorsViensJouerDehors/ai-guitar-tab.git
cd ai-guitar-tab

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt   # full pipeline
# Minimal mode (edit/compile/validate tabs only, ~0.5MB):
# pip install -r requirements-core.txt
```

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
```

---

## 📂 Repository Structure

```text
ai-guitar-tab/
├── SKILL.md                          # Multimodal Agent Skill workflow & guardrails
├── README.md                         # English documentation
├── README.zh-CN.md                   # Chinese documentation (简体中文)
├── requirements.txt                  # Python dependencies
├── references/
│   ├── tab_json_schema.md            # Declarative tab.json IR & articulation flags spec
│   └── tunings_and_chords.json       # Guitar/Bass tunings, GM programs & open chord shapes
└── scripts/
    ├── audio_prep.py                 # Demucs 6-stem cache, 0.01-BPM grid, slow-down click clip, chord-probe
    ├── transcribe_notes.py           # Basic Pitch ONNX + harmonic ghost filter + TorchCREPE solo tracker
    ├── fretboard_solver.py           # Viterbi DP ergonomic string/fret solver & tuning revoicer
    ├── gp_tool.py                    # GP3/4/5 inspect, ASCII, build, validate, synth render & dual-metric A/B verify
    └── tab_pipeline.py               # End-to-end draft & verification bootstrapper
```

---

## 📜 License

Licensed under the [MIT + NO CLAUDE License (`MITNC-1.0`)](./LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`) — permissive MIT-style terms for everyone **except Anthropic, PBC** (its affiliates, crawlers, training/evaluation pipelines, and Claude models/products).
