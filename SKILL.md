---
name: ai-guitar-tab
description: >-
  Multimodal AI / LLM Agent Skill & Python CLI toolkit for transcribing songs into playable Guitar Pro 5 (.gp5) tabs.
  Provides 6-stem Demucs separation, 0.01-BPM drum linear-fit beat grids, pitch-preserving slow-down click previews,
  48-bin exact-octave harmonic chord probing, Basic Pitch ONNX + SwiftF0/CREPE pitch radar with L/R dual-channel merge,
  Viterbi fretboard fingering optimization, declarative tab.json -> .gp5 compilation, dual-metric (12-bin Chroma +
  48-bin Octave-CQT, onset/roll F1) stereo A/B verification, and MIDI/MusicXML/alphaTex export, single-file HTML
  preview, and slow-practice renders. Use whenever the user asks to transcribe guitar/bass tabs, generate .gp5 / Guitar Pro files,
  simplify or revoice tabs, verify tab accuracy, 扒谱, 扒吉他谱, 做 Guitar Pro 谱, 生成 .gp5, 改谱, or 转写吉他/贝斯音轨.
---

# AI Guitar Tab (`ai-guitar-tab`)

An **acoustic-probe + multimodal-ear closed-loop workflow** that equips a strong multimodal LLM Agent (capable of natively listening to `.wav` clips and inspecting fretboard images/video frames) to transcribe songs into playable, TuxGuitar / Guitar Pro 5 compatible `.gp5` tablature.

> **Core Rule & Honest Boundary**: Pure DSP / ML pitch detectors (`Basic Pitch`, `SwiftF0`/`TorchCREPE`) are only an **initial data radar**—never deliver raw unverified automated output as a finished guitar tab! Distorted harmonics, chorus modulation, reverb smearing, and 6-string fretboard degeneracy cause frequent octave errors and unplayable fingerings in raw automated output. A genuinely playable tab **requires** completing the closed loop:
> **1. Draft Radar → 2. Segment Slow-Down Listening + `chord-probe` → 3. Declarative `patterns + arrangement` Authoring → 4. Dual-Metric (`12-bin Chroma` + `48-bin Octave-CQT` + onset/roll F1) & Stereo L/R A/B Listening Verification.** Verify is a bad-tab filter, not a good-tab proof (5–10% pitch errors can pass; fingering/dynamics invisible) — never skip the A/B listen because scores look high. A synthetic-data CNN candidate engine is **interface-only** (`scripts/synth_cnn.py`, default off, no weights/CLI flag in this repo; ranking useful, fixed thresholds do not transfer across songs — per-song calibration required, background-mix weights must not be redistributed); do not promise it as a transcription path.

---

## Toolkit Layout (Relative to `<SKILL_DIR>`)

* **References**:
  * `<SKILL_DIR>/references/tab_json_schema.md` — Declarative `tab.json` intermediate representation (IR), `patterns + arrangement` structure, and articulation flags (`pm`, `lr`, `h`, `p`, `s`, `v`, bends, harmonics, strums).
  * `<SKILL_DIR>/references/tunings_and_chords.json` — Common guitar/bass tunings, General MIDI instruments, and standard open chord shapes.
* **5 CLI Scripts** (`<SKILL_DIR>/scripts/`):
  1. `audio_prep.py`
     * `separate <song>` — Isolates stems with automatic disk caching under `.cache/stems/` (cache key includes `--shifts`/`--overlap`/`--segment`/`--backend`). **CLI default `--backend auto`** selects the two-stage GPU cascade **`roformer-cascade`** (Pass 1 `vocals_mel_band_roformer.ckpt` [MIT] → Pass 2 `BS-Roformer-SW.ckpt` [unknown license; weights never bundled, user-downloaded via `python-audio-separator`], VRAM cleaned between passes) when CUDA + `audio-separator` are available, and falls back loudly to **`demucs` (`htdemucs_6s`)** on CPU or when `audio-separator` is absent. **Default stems are `guitar,other,bass,drums`** — the same set `analyze`/pipeline caches, so re-running `separate` on a pipeline-processed song is a cache hit, not a silent full re-separation; pass `--stems all` for all 6 (adds `vocals`, `piano`). A request that is a subset of cached stems always hits.
     * `analyze <song>` — Fits contiguous active drum beats via linear regression to eliminate hop-frame quantization (`0.01` BPM precision), finds `first_downbeat_sec` & `guitar_start_sec`, detects key, lowest guitar pitch (downtuning hint) & global detune in cents vs A440 (`detune` in prep.json, spectral-peak KDE on the guitar stem + CQT cross-check + bass cents; `[!] DETUNE WARNING` at >=25c, midpoint-ambiguity warning at >=40c, never auto-corrected), and clusters repeating 4-bar song sections (`Grp: A/B/C...`). Optional `--beat-backend beat-this` uses the user-installed Beat This! tracker (CPJKU, MIT code+weights, not bundled; `pip install beat-this rotary-embedding-torch` — pulls torchaudio back, version-bound to torch; `--beat-checkpoint small0|final0`) on the full mix for beats/downbeats, falling back to the librosa grid with `beat_backend_fallback` recorded when unavailable; `--beat-backend auto` keeps the librosa grid primary and runs Beat This! only as a cross-check (`beat_cross_check` in the grid; alarm on >1% BPM or >=1 beat downbeat-phase disagreement — measured small0 phase was systematically +2 beats, so never treat auto as a backend switch); default stays librosa.
     * `listen <audio> --start 0:15 --duration 16 --speed 0.7 --click-bpm 130 --click-offset 3.73` — Renders a compact `<=35s` 22kHz WAV clip guaranteed to load cleanly into multimodal `read_file` without truncation, supporting **pitch-preserving slow-down**, **metronome click overlay**, and **`other.wav` bleed blending**.
     * `chord-probe <guitar.wav> --bpm 130 --bar1-offset 3.73 --bars 3,7,11,15 --beat-range 0-3.4 --roots A,D,G` — **Exact-Octave Chord Microscope**: averages 48-bin (`E2–D#6`) CQT spectra across repeating bars and scores **guitar voicings** (CAGED open, E/A barre, power chord, drop-2) against harmonic templates (`--harmonic-profile geom|clean|distorted`, default `geom`; `--bank full|core` with an extended-quality complexity prior `--quality-lambda 0.1`; optional `--bass-audio` soft root prior `--bass-weight 0.2`; `--beat-times` dynamic slicing). Output is deduplicated by (root, quality) with a top1–top2 **margin** and 3-tier confidence: `margin<1` = undecidable (do not trust top1), `1–4` = candidate set, `>=4` + raw score `>=55` = trustworthy to resolve `A5` vs `Asus4`, `D` vs `Dm`, and octave register ambiguity.
  2. `transcribe_notes.py`
     * Extracts polyphonic note events via **Spotify Basic Pitch (ONNX Runtime)**, suppresses `+12/+19/+24` semitone harmonic overtone ghosts, quantizes to legal GP5 durations, solves playable neck positions via `fretboard_solver.py`, and outputs `draft.tab.json`.
     * Add `--f0` for monophonic lead/solo tracking (**SwiftF0** by default — MIT, 132KB ONNX, optional `pip install swift-f0`, lazily loaded with TorchCREPE fallback; `--f0-engine auto|swiftf0|crepe`, `--crepe` is a legacy alias); its notes are **confidence-fused** into the draft (multi-engine agreement adopted, single-engine events need confidence >= 0.35). `--engine harmonica|muscriptor|guitab|external` selects user-installed backends (no bundled weights/GPL code; harmonica medium+`--channel both` was strongest on the 2026-12-25 true-GT benchmark, large for distortion walls, default stays Basic Pitch; `--vote` = 2-of-3 Basic Pitch+Harmonica+external fusion, default off). When `--vote` is active, it also emits a **per-bar Vote Disagreement Radar** (`measure.vote` + top-level `vote_radar` in `draft.tab.json`, plus optional `--vote-radar-out vote_radar.json`): every bar is graded `TRUST` (3/3 unanimous), `CHECK` (moderate 2/3 or minor dispute), or `CONFLICT` (heavy 1/3 disagreement, keeping each dropped disputed note with its proposing engine) with ready-to-run `listen` / `chord-probe` triage commands; `--channel left|right|mid|side` transcribes one side, `--channel both` transcribes L and R separately and merges/dedupes (hard-panned dual guitars — mono mix collapses them), `--channel auto` picks `both` when stereo separation is strong. `--multi-grid` enables per-bar 8th/16th/triplet/swing grid choice for triplet/swing bars. Pass `--detune-cents <cents>` (the analyze `[Detune]` reading; pipeline passes it through) to resample-correct a detuned source before transcription — event times are mapped back to the original timeline, and a prep.json detune warning is repeated on stderr if you don't; near +-50c the reading is modulo 100c, so correction direction can flip a semitone and verify's TUNING warning is the arbiter. Bass-tuning drafts carry a `bass_guardrail` summary (warnings only, never edits notes): >6 notes/bar or top pitch >60 suggests guitar bleed/octave errors — check before adopting the bass draft.
  3. `fretboard_solver.py`
     * **Viterbi Dynamic Programming Fretboard Optimizer**: minimizes hand shifts, enforces `<=4`-fret finger spans, respects tuning/capo, and supports `revoice` across tunings (`standard`, `drop_d`, `eb_standard`, `d_standard`, etc.) or target neck positions (`--prefer-pos 5`). `revoice --style rock|post-punk` is an **opt-in** style prior (power-block/octave-dyad/pent-box idioms; default neutral = unchanged solver). Matched style helped on an independent corpus (88.4%→96.1% rock, but weights were tuned on that same corpus — do not extrapolate the number); **mismatched style regresses hard** (neutral fingerstyle arpeggios 100%→16.7% under `rock`; drone/high-voicing indie material also regressed). Choose per song/section with the user, never enable globally, and A/B against neutral. `--playability` (Noise2Fret-derived terms) defaults off with no measured corpus gain — do not claim it improves fingering.
  4. `gp_tool.py`
     * `inspect <file.gp3/.gp4/.gp5> [--export-json out.tab.json]` — Parses existing GP tabs and exports editable `tab.json`.
     * `ascii <file.gp5|tab.json> --track 0 --bars 1-16` — Renders clean 6-string / 4-string ASCII tablature (when fed a `--vote` `tab.json`, marks `CONFLICT` bars `[!]` and `CHECK` bars `[?]` and prints a per-bar disagreement summary with dropped 1/3 candidate notes).
     * `build <tab.json> -o <out.gp5>` — Compiles `tab.json` into 100% TuxGuitar / GP5 compatible `.gp5` with strict tick completeness validation and safe non-CP1252 character transliteration.
     * `validate <file.gp5>` — Round-trip parses `.gp5` and checks bar durations & string/fret bounds.
     * `render <file.gp5|tab.json> -o <out.wav>` — Synthesizes audio via FluidSynth + `.sf2` SoundFont (auto-discovered, with a zero-dependency built-in plucked-string fallback synthesizer).
     * `verify <file.gp5|tab.json> --ref <guitar.wav> --bar1-offset <sec> --bpm <exact_bpm> --bars 1-16 --auto-align --ab-out <ab.wav>` — **Dual-Metric Quantitative & Stereo A/B Verification**:
       * Reports **`Pitch/Chroma (12-bin)`**, **`Octave-CQT (48-bin)`** (with spectral centroid shift in semitones), **`Onset Corr`**, plus auxiliary **`onset_f1`** (peak precision/recall — catches dropped/extra strums chroma misses), **`roll_f1`** (CQT piano-roll F1), **active-only** scores with missing/extra bar lists, and `onset_corr_zerolag`. Verify is a bad-tab filter, not a good-tab proof: passing ≈ no systematic error, 5–10% pitch errors can still pass. Raises **`[!] OCTAVE WARNING`** only when pitch classes match, OctCQT lags by >=14pt **and** the per-bar pitch-shift mode is exactly `+-12` st in >=60% of bars (per-bar shifts are bimodal 0/-12 — never judge by the mean shift); a chroma/OctCQT gap without that consistency is reported as an `[i] Octave-CQT gap note` — bright/strong-harmonic timbres vs the pluck synth produce that gap with the register correct, so confirm with a `+12`/`-12` variant verify before shifting register. Silent bars are **excluded** from scoring (labelled `silent_excluded`, never 0%); missing/extra-note bars score 0 and are labelled; totals are reference-energy weighted; pitch shift distribution/mode is reported, never compensated (mode exactly `+-1` st in >=60% of bars raises TUNING SHIFT WARNING); the reference's own detune is reported as `ref_detune` (>=25c warns: chroma/OctCQT are depressed against the ET synth even with every note right — the cents-level front-end counterpart of TUNING); `|auto-align lag|>100ms` raises LAG WARNING (auto-align otherwise absorbs a global rhythm shift). `--beat-times prep.json` enables piecewise-linear dynamic alignment; synth gets light reverb before scoring to reduce false positives.
       * Exports a stereo A/B WAV (**Left Ear = Original Guitar**, **Right Ear = Rendered Tab**) for direct multimodal listening.
     * `export <file.gp5|tab.json> --format midi|musicxml|alphatex|all -o <out>` — Zero-new-dependency interchange export preserving string/fret: MIDI is one channel per (track, string) so fingering round-trips (`--track-channels` for playback files; 16-string scores use the GM drums channel with a warning), MusicXML 4.0 carries a TAB staff with `technical string/fret` plus `harmony` chord labels (`--include-confidence` adds non-standard confidence words), alphaTex emits `fret.string.duration` tokens (chord labels/bends as comments). Per-measure confidence has no standard home in any format.
     * `preview <file.gp5|tab.json> -o <out.html>` — Single self-contained HTML preview (offline, no external refs): per-bar confidence colour bars with low-confidence threshold filter, `--vote` `CONFLICT`/`CHECK`/`TRUST` badges + disagreement filter + dropped-note inspector, section/chord labels, click-a-bar WebAudio Karplus-Strong audition (optionally all tracks), full-track playback with bar highlight, 40–160% tempo slider. Prefer `tab.json` input so confidence and vote radar metadata survive.
     * `practice <file.gp5|tab.json> --bars 81-88 --tempo 0.5,0.7,1.0 [--repeat 2] [--split] -o <out.wav>` — Slow-practice audio re-rendered from the score (pitch exact) with metronome click derived from the bar windows, accented count-in (`--count-in`, `--no-click`), and speed-ramp loops; tempo list accepts factors, percents or BPM, `{tempo}` in `-o` splits one file per tempo.
  5. `tab_pipeline.py`
     * Chains steps 1–5 in one command to bootstrap a song's workspace (`prep.json`, `draft_guitar.tab.json`, `draft_guitar.gp5`, `verify_ab_guitar.wav`, and ASCII preview). `--channel auto` is the default: any stereo-strong 4-bar window (corr<0.6 or side/mid>-6dB) in the guitar stem triggers L+R dual transcription with merge; the summary's `dual_guitar_gate` grades windows on 0.5-beat-slot sets — exclusive_frac>=0.45 and >=12 notes/bar plus stereo confirmation = strong split suggestion, exclusive-only = weak hint (review, never auto-split). Thresholds are calibrated on two songs only; treat weak hints cautiously.

---

## Standard Multimodal Agent Workflow

### Step 1: Bootstrap Song Skeleton & Draft Radar
```bash
python "<SKILL_DIR>/scripts/tab_pipeline.py" "<song.flac>" --bass --verify-bars 1-16 --ascii-bars 1-8
```
* For straight 8th-note punk / post-punk / indie strumming with heavy chorus or reverb, add `--grid 8` so reverb tails aren't chopped into noisy 16th notes. For triplet/swing sections add `--multi-grid` (per-bar grid choice; default off, default output unchanged).
* `--channel auto` is the pipeline default: any stereo-strong 4-bar window triggers L+R dual transcription with merge (hard-panned dual guitars collapse in mono; whole-song correlation dilutes short sections). Check `dual_guitar_gate` in the summary — `split_suggested_bars` (strong) vs `weak_hint_bars` (exclusive-only, do not auto-split); both are a decision for you/the user, not an automatic two-track split. Standalone `transcribe_notes.py` defaults to `--channel mono`; pass `both|auto` explicitly.
* Beat grid default is librosa. `--beat-backend beat-this` (user-installed Beat This!, MIT, weights not bundled, pulls torchaudio) is explicit opt-in; `--beat-backend auto` = librosa primary + Beat This! cross-check only. If it falls back or `beat_cross_check.warning` fires, report that instead of silently trusting the grid — a >=1 beat phase disagreement means bar numbering may be shifted, confirm kick-on-beat-1 manually.
* Inspect 4 critical signals in the output:
  1. **Half/Double-Time BPM**: Compare `bpm`, `half_bpm`, `double_bpm`, and `candidate_bpms`; re-run with `--bpm <val>` if needed.
  2. **`guitar_start_sec` & `other_bleed_warning`**: Verify Bar 1 aligns with actual guitar entry; if `other_bleed_warning` is true (high-gain/chorus guitar leaked into `other.wav`), pass `--mix-other-gain 0.4` during listening and transcription.
  3. **`lowest_guitar_note` & `tuning_hint`**: Check whether the song requires `drop_d`, `eb_standard`, or `d_standard`.
  4. **4-Bar Phrase Map (`Grp: A/B/C...`)**: Identify repeating riff blocks so you author clean reusable `patterns` instead of duplicating bars by hand.

### Step 2: Slow-Down Multimodal Listening + `chord-probe` (Never Load Full-Song WAVs Directly!)
* **Never feed a full 3–5 minute `.flac`/`.wav` directly into multimodal audio context** (long audio gets truncated or loses fine detail).
* **Vote-Radar Triage Rule (when `--vote` was run)**: Do **not** blindly slice the entire song from bar 1 to the end! Read `vote_radar.json` (and the `[!]` / `[?]` markers in `gp_tool.py ascii draft_guitar.tab.json`) first:
  * **`TRUST` bars (3/3 unanimous, green)**: batch-verify structure and voicing once per repeating group.
  * **`CONFLICT` bars (heavy 1/3 disagreement, red `[!]`)**: spend ~80% of your slow-down `listen` + `chord-probe` budget directly on these windows using the pipeline's pre-built `triage_commands`, comparing the dropped 1/3 candidate pitches against what you hear.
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
* Read the probe's **margin tiers**, not just top1: `margin<1` = undecidable (listen / widen `--bars` / add `--bass-audio` soft root prior; do not write top1 into the tab), `1–4` = candidate set to disambiguate by ear, `>=4` with raw score `>=55` = trustworthy. Defaults are `--harmonic-profile geom`, `--bank full` with quality-complexity prior; `--bank core` is the stricter candidate set when extended qualities keep stealing score.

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
* **Acceptance Gate** (a filter, not a proof — see metric interpretation below):
  * `Pitch/Chroma (12-bin)` should typically reach `80%–95%+` on core riffs, but 5–10% wrong pitches can still pass; high scores never replace the A/B listen.
  * `Octave-CQT (48-bin)` must be checked simultaneously (typically `75%–88%+` with **zero `OCTAVE WARNING`**). High Chroma + low Octave-CQT **with per-bar shift mode exactly `+-12` st in >=60% of bars** means wrong octave—shift register before delivering. The same gap without that consistency (bimodal 0/-12 shifts, mean in between) is usually timbre (bright guitar vs synth), not register: run the `+12` variant and keep whichever scores higher.
  * Check `onset_f1` precision/recall for extra/missing attacks Chroma averages away, `roll_f1` for pitch+time occupancy, active-only vs headline for whole missing/extra bars, and any LAG (`|lag|>100ms`) / TUNING (`>=0.8` st) warnings before accepting.
* **Listen to `<final_ab_intro.wav>`** (Left = Original Guitar, Right = Synthesized Tab) to confirm pitch, octave, rhythm groove, and articulations lock in tightly.

### Step 5: Deliverables Beyond `.gp5` (on request)
```bash
python "<SKILL_DIR>/scripts/gp_tool.py" export "<final.tab.json>" --format all -o "<final>"
python "<SKILL_DIR>/scripts/gp_tool.py" preview "<final.tab.json>" -o "<final-preview.html>"
python "<SKILL_DIR>/scripts/gp_tool.py" practice "<final.tab.json>" --bars 81-88 --tempo 0.5,0.7,1.0 --repeat 2 -o "<practice.wav>"
```
* `export`: MIDI string-per-channel (fingering round-trips; `--track-channels` for playback), MusicXML TAB + harmony, alphaTex. Confidence has no standard home in any format (`--include-confidence` = non-standard MusicXML words, only on request).
* `preview`: single offline HTML, confidence colour bars + low-confidence filter + click-to-play; feed `tab.json` so confidence survives. A review surface, not a GP replacement.
* `practice`: score re-render at ramped tempos with click/count-in; pitch exact, unlike stretching the original audio.

## Optional Backends & Licences (nothing bundled)

No third-party weights or GPL/non-commercial code are vendored. SwiftF0 (MIT) is the default F0 with TorchCREPE fallback; Beat This! (CPJKU, MIT code+weights, not bundled, `small0` ~8MB first-use download) is opt-in via `--beat-backend`; Harmonica (harmonica-amt) has no licence granted for code/weights and NC training corpora — personal non-commercial opt-in only, user-downloaded, `--engine harmonica --model-size medium|large`; MuScriptor weights are CC BY-NC 4.0 gated (accept licence on HF model page + `hf auth login`) and user-installed only — `--engine muscriptor` is a stub that runs the user's wrapper, never its API directly (flag the licence before commercial use); guitab weights are CC BY-NC-SA (share-alike warning, solo-guitar input, `--engine guitab`); `--engine external` / `separate --backend external` run the user's own command templates (`AI_GUITAR_TAB_TRANSCRIBER_CMD` / `AI_GUITAR_TAB_SEPARATOR_CMD`, no shell, protocol-v1 validated notes JSON with string/fret/instrument/technique preserved; mock at `scripts/mock_external_backend.py`; missing wrapper/weights/checkpoint typo fail at preflight before separation; pipeline passes `--beat-backend/--beat-checkpoint/--beat-device/--beat-strict` through) — several circulating guitar-separation weights have unknown/non-commercial licences, which is why they stay external. Synthetic-CNN is interface-only/default-off (see above), not a transcription backend.

---

## Cache, Cost & Metric Interpretation (read before re-running things)

* **Cache location is project-relative, not cwd.** Stems (`.cache/stems/`), prep reports (`.cache/prep/`), and pipeline outputs (`.cache/tabs/`) live under the skill/project directory (or the agent workspace for `.agents/skills/...` installs), wherever you run the command from. Override with `AI_GUITAR_TAB_WORKSPACE=<dir>` (whole workspace) or `AI_GUITAR_TAB_CACHE=<dir>` (cache root only). If you have a legacy `.cache/` in an old working directory, point `AI_GUITAR_TAB_CACHE` at it instead of re-separating.
* **What hits cache:** stem separation (key = audio path/size/mtime + model/backend/`--shifts`/`--overlap`/`--segment`; requesting a subset of cached stems hits, `--stems all` on a 4-stem cache does not) and the `analyze` prep report (beat grid/key/phrases, keyed by audio+stem fingerprints and analysis params; `prep_cached: true` in the JSON; `--no-prep-cache` forces recompute). Transcription/verify are not cached.
* **Expected CPU cost** (4-core, order of magnitude): Demucs separation ~1.5x realtime (3-min song ≈ 4–5 min; cache hit <1s), `analyze` ~19s uncached / instant cached, Basic Pitch ~0.1x realtime (ORT `intra_op=2` pinned by default, ~2x faster than ORT defaults; `AI_GUITAR_TAB_ORT_THREADS=0` disables), `chord-probe` loads only the target bars (seconds even on a full song), `verify` ~7s per 16 bars. **CREPE `full` is ~6x realtime on CPU (~20x `tiny`)** — `--crepe-model` accepts only `tiny|full`; default F0 is SwiftF0, use CREPE `tiny` for scans and `full` only on solo segments.
* **Install size tiers:** `requirements-core.txt` alone (~0.5MB, PyGuitarPro) covers build/validate/ascii/inspect/export/preview/revoice; add `-dsp` for analyze/probe/verify, `-transcribe` for Basic Pitch (`basic-pitch[onnx]`), `-separation` for Demucs (torch, no torchaudio), `-f0` for SwiftF0/TorchCREPE; `requirements.txt` = all of those; `requirements-optional.txt` = static-ffmpeg (only if no system ffmpeg) and Beat This!.
* **Reading verify metrics:** `onset_f1` is peak-picking precision/recall on onset envelopes — it catches dropped/extra strums that chroma averages away. Precision low = tab has extra attacks; recall low = missing attacks; both high (>=0.8) with mediocre chroma = rhythm right, pitches wrong. `roll_f1` is frame-level CQT piano-roll F1 (pitch+time occupancy). **Active-only** scores exclude missing/extra bars, so compare them against the headline numbers: headline low + active-only high = whole bars missing/extra (check `missing_bars`/`extra_bars`), not uniformly wrong notes. `onset_corr_zerolag` vs `onset_corr` exposes rhythm shift absorbed by auto-align.
* **Bass drafts:** octave outliers are folded toward the median register automatically (`folded_from` marks changed notes, `[bass] folded N/...` on stderr), but bass draft octave/register still needs ear/probe confirmation before delivery.
* **Phrase map:** grouping uses chroma **plus** drums-presence/energy, so a drums-enter section splits from a same-chords intro. If the whole map is still one group, the song really is one loop — use the `Gtr/Oth/Drm dB` columns to segment manually.

## Using Live / Cover Videos to Verify Left-Hand Positions

When inspecting local cover video frames or screenshots to verify left-hand fingerings:
1. **Tight Crop + 6-String Perspective Guide Lines**: Camera angles easily shift finger perception by 1 string; crop tightly around the fretting hand and trace the 6 strings from nut to bridge.
2. **Cross-Check Frets Against Audio 48-bin Pitch**: Never blindly copy fret numbers from a cover video into Standard E tuning! Compare visible fret positions against the original audio's true root MIDI pitch—if the audio root is `G2 (MIDI 43)` while the player frets the 5th fret on string 6, the player is tuned down a whole step (**D Standard**), not Standard E!
