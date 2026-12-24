---
name: ai-guitar-tab
description: >-
  Multimodal AI / LLM Agent Skill & Python CLI toolkit for transcribing songs into playable Guitar Pro 5 (.gp5) tabs.
  Provides 6-stem Demucs separation, 0.01-BPM drum linear-fit beat grids, pitch-preserving slow-down click previews,
  48-bin exact-octave harmonic chord probing, Basic Pitch ONNX + TorchCREPE pitch radar, Viterbi fretboard fingering
  optimization, declarative tab.json -> .gp5 compilation, and dual-metric (12-bin Chroma + 48-bin Octave-CQT) stereo
  A/B verification. Use whenever the user asks to transcribe guitar/bass tabs, generate .gp5 / Guitar Pro files,
  simplify or revoice tabs, verify tab accuracy, 扒谱, 扒吉他谱, 做 Guitar Pro 谱, 生成 .gp5, 改谱, or 转写吉他/贝斯音轨.
---

# AI Guitar Tab (`ai-guitar-tab`)

An **acoustic-probe + multimodal-ear closed-loop workflow** that equips a strong multimodal LLM Agent (capable of natively listening to `.wav` clips and inspecting fretboard images/video frames) to transcribe songs into playable, TuxGuitar / Guitar Pro 5 compatible `.gp5` tablature.

> **Core Rule & Honest Boundary**: Pure DSP / ML pitch detectors (`Basic Pitch`, `TorchCREPE`) are only an **initial data radar**—never deliver raw unverified automated output as a finished guitar tab! Distorted harmonics, chorus modulation, reverb smearing, and 6-string fretboard degeneracy cause frequent octave errors and unplayable fingerings in raw automated output. A genuinely playable tab **requires** completing the closed loop:
> **1. Draft Radar → 2. Segment Slow-Down Listening + `chord-probe` → 3. Declarative `patterns + arrangement` Authoring → 4. Dual-Metric (`12-bin Chroma` + `48-bin Octave-CQT`) & Stereo L/R A/B Listening Verification.**

---

## Toolkit Layout (Relative to `<SKILL_DIR>`)

* **References**:
  * `<SKILL_DIR>/references/tab_json_schema.md` — Declarative `tab.json` intermediate representation (IR), `patterns + arrangement` structure, and articulation flags (`pm`, `lr`, `h`, `p`, `s`, `v`, bends, harmonics, strums).
  * `<SKILL_DIR>/references/tunings_and_chords.json` — Common guitar/bass tunings, General MIDI instruments, and standard open chord shapes.
* **5 CLI Scripts** (`<SKILL_DIR>/scripts/`):
  1. `audio_prep.py`
     * `separate <song>` — Isolates `guitar`, `bass`, `drums`, `other`, `vocals`, `piano` stems via Demucs (`htdemucs_6s`) on CUDA / MPS / CPU with automatic disk caching under `.cache/stems/` (cache key includes `--shifts`/`--overlap`/`--segment`/backend; segment defaults to the model-native length).
     * `analyze <song>` — Fits contiguous active drum beats via linear regression to eliminate hop-frame quantization (`0.01` BPM precision), finds `first_downbeat_sec` & `guitar_start_sec`, detects key & lowest guitar pitch (downtuning hint), and clusters repeating 4-bar song sections (`Grp: A/B/C...`). Optional `--beat-backend beat-this|auto` uses the user-installed Beat This! tracker (CPJKU, MIT code+weights, not bundled; `pip install beat-this rotary-embedding-torch`, `--beat-checkpoint small0|final0`) on the full mix for beats/downbeats, falling back to the librosa grid with `beat_backend_fallback` recorded when unavailable; default stays librosa.
     * `listen <audio> --start 0:15 --duration 16 --speed 0.7 --click-bpm 130 --click-offset 3.73` — Renders a compact `<=35s` 22kHz WAV clip guaranteed to load cleanly into multimodal `read_file` without truncation, supporting **pitch-preserving slow-down**, **metronome click overlay**, and **`other.wav` bleed blending**.
     * `chord-probe <guitar.wav> --bpm 130 --bar1-offset 3.73 --bars 3,7,11,15 --beat-range 0-3.4 --roots A,D,G` — **Exact-Octave Chord Microscope**: averages 48-bin (`E2–D#6`) CQT spectra across repeating bars and scores **guitar voicings** (CAGED open, E/A barre, power chord, drop-2) against harmonic templates (`--harmonic-profile geom|clean|distorted`, default `geom`; `--bank full|core` with an extended-quality complexity prior `--quality-lambda 0.1`; optional `--bass-audio` soft root prior `--bass-weight 0.2`; `--beat-times` dynamic slicing). Output is deduplicated by (root, quality) with a top1–top2 **margin** and 3-tier confidence: `margin<1` = undecidable (do not trust top1), `1–4` = candidate set, `>=4` + raw score `>=55` = trustworthy to resolve `A5` vs `Asus4`, `D` vs `Dm`, and octave register ambiguity.
  2. `transcribe_notes.py`
     * Extracts polyphonic note events via **Spotify Basic Pitch (ONNX Runtime)**, suppresses `+12/+19/+24` semitone harmonic overtone ghosts, quantizes to legal GP5 durations, solves playable neck positions via `fretboard_solver.py`, and outputs `draft.tab.json`.
     * Add `--f0` for monophonic lead/solo tracking (**SwiftF0** by default — MIT, 132KB ONNX, optional `pip install swift-f0`, lazily loaded with TorchCREPE fallback; `--f0-engine auto|swiftf0|crepe`, `--crepe` is a legacy alias); its notes are **confidence-fused** into the draft (multi-engine agreement adopted, single-engine events need confidence >= 0.35). `--engine muscriptor|external` selects user-installed backends (no bundled weights/GPL code); `--channel left|right|mid|side` transcribes one side, `--channel both` transcribes L and R separately and merges/dedupes (hard-panned dual guitars — mono mix collapses them), `--channel auto` picks `both` when stereo separation is strong. `--multi-grid` enables per-bar 8th/16th/triplet/swing grid choice for triplet/swing bars.
  3. `fretboard_solver.py`
     * **Viterbi Dynamic Programming Fretboard Optimizer**: minimizes hand shifts, enforces `<=4`-fret finger spans, respects tuning/capo, and supports `revoice` across tunings (`standard`, `drop_d`, `eb_standard`, `d_standard`, etc.) or target neck positions (`--prefer-pos 5`).
  4. `gp_tool.py`
     * `inspect <file.gp3/.gp4/.gp5> [--export-json out.tab.json]` — Parses existing GP tabs and exports editable `tab.json`.
     * `ascii <file.gp5|tab.json> --track 0 --bars 1-16` — Renders clean 6-string / 4-string ASCII tablature.
     * `build <tab.json> -o <out.gp5>` — Compiles `tab.json` into 100% TuxGuitar / GP5 compatible `.gp5` with strict tick completeness validation and safe non-CP1252 character transliteration.
     * `validate <file.gp5>` — Round-trip parses `.gp5` and checks bar durations & string/fret bounds.
     * `render <file.gp5|tab.json> -o <out.wav>` — Synthesizes audio via FluidSynth + `.sf2` SoundFont (auto-discovered, with a zero-dependency built-in plucked-string fallback synthesizer).
     * `verify <file.gp5|tab.json> --ref <guitar.wav> --bar1-offset <sec> --bpm <exact_bpm> --bars 1-16 --auto-align --ab-out <ab.wav>` — **Dual-Metric Quantitative & Stereo A/B Verification**:
       * Reports **`Pitch/Chroma (12-bin)`**, **`Octave-CQT (48-bin)`** (with spectral centroid shift in semitones), **`Onset Corr`**, plus auxiliary **`onset_f1`** (peak precision/recall — catches dropped/extra strums chroma misses), **`roll_f1`** (CQT piano-roll F1), **active-only** scores with missing/extra bar lists, and `onset_corr_zerolag`. Verify is a bad-tab filter, not a good-tab proof: passing ≈ no systematic error, 5–10% pitch errors can still pass. Automatically raises **`[!] OCTAVE WARNING`** when pitch classes match but the tab is `+1` or `-1` octave off! Silent bars are **excluded** from scoring (labelled `silent_excluded`, never 0%); missing/extra-note bars score 0 and are labelled; totals are reference-energy weighted; pitch shift is reported, never compensated (`>=0.8 st` raises TUNING SHIFT WARNING); `|auto-align lag|>100ms` raises LAG WARNING (auto-align otherwise absorbs a global rhythm shift). `--beat-times prep.json` enables piecewise-linear dynamic alignment; synth gets light reverb before scoring to reduce false positives.
       * Exports a stereo A/B WAV (**Left Ear = Original Guitar**, **Right Ear = Rendered Tab**) for direct multimodal listening.
     * `export <file.gp5|tab.json> --format midi|musicxml|alphatex|all -o <out>` — Zero-new-dependency interchange export preserving string/fret: MIDI is one channel per (track, string) so fingering round-trips (`--track-channels` for playback files; 16-string scores use the GM drums channel with a warning), MusicXML 4.0 carries a TAB staff with `technical string/fret` plus `harmony` chord labels (`--include-confidence` adds non-standard confidence words), alphaTex emits `fret.string.duration` tokens (chord labels/bends as comments). Per-measure confidence has no standard home in any format.
     * `preview <file.gp5|tab.json> -o <out.html>` — Single self-contained HTML preview (offline, no external refs): per-bar confidence colour bars with low-confidence threshold filter, section/chord labels, click-a-bar WebAudio Karplus-Strong audition (optionally all tracks), full-track playback with bar highlight, 40–160% tempo slider. Prefer `tab.json` input so confidence survives.
     * `practice <file.gp5|tab.json> --bars 81-88 --tempo 0.5,0.7,1.0 [--repeat 2] [--split] -o <out.wav>` — Slow-practice audio re-rendered from the score (pitch exact) with metronome click derived from the bar windows, accented count-in (`--count-in`, `--no-click`), and speed-ramp loops; tempo list accepts factors, percents or BPM, `{tempo}` in `-o` splits one file per tempo.
  5. `tab_pipeline.py`
     * Chains steps 1–5 in one command to bootstrap a song's workspace (`prep.json`, `draft_guitar.tab.json`, `draft_guitar.gp5`, `verify_ab_guitar.wav`, and ASCII preview). `--channel auto` is the default: strong stereo separation in the guitar stem triggers L+R dual transcription with merge; the summary's `dual_guitar_gate` suggests bars to split into two guitar tracks (exclusive_frac>=0.45 and >=12 notes/bar).

---

## Standard Multimodal Agent Workflow

### Step 1: Bootstrap Song Skeleton & Draft Radar
```bash
python "<SKILL_DIR>/scripts/tab_pipeline.py" "<song.flac>" --bass --verify-bars 1-16 --ascii-bars 1-8
```
* For straight 8th-note punk / post-punk / indie strumming with heavy chorus or reverb, add `--grid 8` so reverb tails aren't chopped into noisy 16th notes.
* Inspect 4 critical signals in the output:
  1. **Half/Double-Time BPM**: Compare `bpm`, `half_bpm`, `double_bpm`, and `candidate_bpms`; re-run with `--bpm <val>` if needed.
  2. **`guitar_start_sec` & `other_bleed_warning`**: Verify Bar 1 aligns with actual guitar entry; if `other_bleed_warning` is true (high-gain/chorus guitar leaked into `other.wav`), pass `--mix-other-gain 0.4` during listening and transcription.
  3. **`lowest_guitar_note` & `tuning_hint`**: Check whether the song requires `drop_d`, `eb_standard`, or `d_standard`.
  4. **4-Bar Phrase Map (`Grp: A/B/C...`)**: Identify repeating riff blocks so you author clean reusable `patterns` instead of duplicating bars by hand.

### Step 2: Slow-Down Multimodal Listening + `chord-probe` (Never Load Full-Song WAVs Directly!)
* **Never feed a full 3–5 minute `.flac`/`.wav` directly into multimodal audio context** (long audio gets truncated or loses fine detail).
* Slice each distinct phrase (`Intro`, `Verse`, `Chorus`, `Bridge`, `Solo`, `Outro`) into a `<=25s` slowed-down clip with click track, then **listen to the clip directly** via your multimodal file-reading tool:
```bash
python "<SKILL_DIR>/scripts/audio_prep.py" listen "<guitar.wav>" \
  --start 0:03.5 --duration 16 --speed 0.70 --click-bpm 130 --click-offset 3.7326
```
* Whenever chord quality (`A5` vs `Asus4`, `D` vs `Dm`, `maj7` vs `7`) or octave register is ambiguous, run `chord-probe` across repeating occurrences of that bar:
```bash
python "<SKILL_DIR>/scripts/audio_prep.py" chord-probe "<guitar.wav>" \
  --bpm 130 --bar1-offset 3.7326 --bars 3,7,11,15 --beat-range 0-3.4 --roots A,D,G
```

### Step 3: Author Clean `tab.json` (`patterns + arrangement`) & Compile `.gp5`
* Read `<SKILL_DIR>/references/tab_json_schema.md` and structure the verified riffs under `patterns` and `arrangement` with clear `section` markers.
* Match **voicing timbre** to genre (e.g., closed 6th/5th/4th-string voicings for post-punk/rock drive vs. open high B/e strings for acoustic/jangle pop). Use `fretboard_solver.py revoice` to optimize positions or generate alternate tuning editions.
* Compile and validate `.gp5`:
```bash
python "<SKILL_DIR>/scripts/gp_tool.py" build "<final.tab.json>" -o "<Artist - Song.gp5>"
```

### Step 4: Dual-Metric (`Chroma` + `48-bin Octave-CQT`) & Stereo A/B Listening Gate
Verify every key section (`Intro`, `Chorus`, `Solo`, `Outro`) using `--bar1-offset`:
```bash
python "<SKILL_DIR>/scripts/gp_tool.py" verify "<Artist - Song.gp5>" \
  --ref "<guitar.wav>" --bar1-offset <first_downbeat_sec> --bpm <exact_bpm> \
  --bars 1-16 --track 0 --auto-align --ab-out "<final_ab_intro.wav>"
```
* **Acceptance Gate**:
  * `Pitch/Chroma (12-bin)` should typically reach `80%–95%+` on core riffs;
  * `Octave-CQT (48-bin)` must be checked simultaneously (typically `75%–88%+` with **zero `OCTAVE WARNING`**). High Chroma + low Octave-CQT means the notes are in the wrong octave—shift register before delivering!
* **Listen to `<final_ab_intro.wav>`** (Left = Original Guitar, Right = Synthesized Tab) to confirm pitch, octave, rhythm groove, and articulations lock in tightly.

---

## Using Live / Cover Videos to Verify Left-Hand Positions

When inspecting local cover video frames or screenshots to verify left-hand fingerings:
1. **Tight Crop + 6-String Perspective Guide Lines**: Camera angles easily shift finger perception by 1 string; crop tightly around the fretting hand and trace the 6 strings from nut to bridge.
2. **Cross-Check Frets Against Audio 48-bin Pitch**: Never blindly copy fret numbers from a cover video into Standard E tuning! Compare visible fret positions against the original audio's true root MIDI pitch—if the audio root is `G2 (MIDI 43)` while the player frets the 5th fret on string 6, the player is tuned down a whole step (**D Standard**), not Standard E!
