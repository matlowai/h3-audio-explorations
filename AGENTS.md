# Agent Guide — `matlowai/h3-audio-explorations`

This repository is the canonical working home for MiniMax-H3 audio research: quality restoration, low-step turbo audio recovery, fine-tuning, steering controls, audio characteristic separation (noise / room / BGM / dialogue / SFX), reference-audio exact-match vs. timbre-influence control, electroacoustic distortion benchmarking, and cross-model audio grafting.

---

## Core Research Discipline & Invariants

1. **Hold the goal, not the shortcut.** Before launching any costly run (>1 GPU-hour, training run, large benchmark sweep), state the objective in the operator's words, verify the inputs from disk (not memory), and flag any uncovered requirement first.
2. **Never substitute lazy proxies.** Always test on real MiniMax-H3 weights (`bf16`, `int8_convrot`, `w4a8`, `nvfp4`, `ref2va`, `fl2va`) at native `32 kHz` stereo unless testing a specific lower-cost diagnostic (e.g. `32×32` dark-frame audio-only voice lab, which must be labeled explicitly as `32×32`).
3. **Zero unverified claims.** Every number must carry its exact `N`, seed count, clip/stratum list, codec/sample-rate, and metric name. Separate **Measured Facts** from **Untested Hypotheses** explicitly.
4. **Heavy media stays on `/mnt/weights`.** This repo (`/mnt/work/AI/h3-audio-explorations`) holds **code, docs, notes, and compact JSON/CSV telemetry ONLY**. Never commit `.wav`, `.flac`, `.mp4`, `.safetensors`, `.pt`, or `.png` dumps here — write heavy artifacts to `/mnt/weights/ai/h3_audio_explorations/` and log compact pointers in `results/HEAVY_MEDIA_MANIFEST.json`.
5. **Hardware hygiene (Blackforge):**
   - Always set `CUDA_DEVICE_ORDER=PCI_BUS_ID` and serialize heavy jobs per GPU (max 1 heavy job per RTX PRO 6000 96 GiB card).
   - Never touch live production ComfyUI ports (`:8188`, `:8189`, `:8753`) or unapproved storage mounts.
   - Cap CPU BLAS threads (`OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8`) and keep `MemAvailable >= 14 GiB`.
   - No `git worktree` without explicit operator approval.
6. **Bounded autonomy:** Reversible local experiments, scripts, and docs are fair game; always ask Dylan before pushing public repos, opening PRs, deleting datasets/snapshots, or uploading externally.

---

## Mandatory MiniMax-H3 Audio Measurement Rules

These rules exist because earlier audio runs (including the Dec 2, 2026 peer audit in `notes/2026-12_oracle_and_mech_interp/H3_ANTIGRAVITY_REVIEW_2026-12-02.md`) uncovered severe measurement traps:

1. **Always score pre-AAC lossless `32 kHz` stereo (`.flac` or float32 `.wav`)** normalized to **`-23 LUFS`** (ITU-R BS.1770-4 / EBU R128) for model comparisons. Only score AAC MP4 when doing a strictly codec-matched comparison against an existing MP4-only baseline (and label it explicitly).
2. **Gate 1 + Gate 2 before trusting any new audio metric:**
   - **Gate 1 (Synthetic sensitivity):** Every metric must pass synthetic perturbation tests (known clipping, THD, IMD, pitch wobble, comb filter, mono collapse, bandpass rolloff, clicks, noise floor, loudness shift) before being used on real generations.
   - **Gate 2 (Real paired calibration + ears):** Validate against paired multi-seed renders (`N >= 20` across strata) AND human listening checks. *"Listen first, then find the number that agrees — a metric never checked against ears is a hypothesis, not an instrument."*
3. **Never omit the Broadband Non-Harmonic SFX Gate:** Harmonic-only improvements can destroy broadband SFX (e.g., `BaseTail46` helped guitar/dialogue slightly while collapsing `action_blade_rain` `AB_PQ 6.68 → 5.17`, `PraatHNR -0.02 → -7.85 dB`). Every quality/steering/fine-tuning eval MUST include at least four strata:
   - **Speech / Dialogue** (clean + ambient)
   - **Singing / Sustained Pitch** (exposes F0 wobble, vibrato smear, harmonic distortion)
   - **Polyphonic Music / Acoustic Instrument** (exposes IMD, comb-ringing, midrange scoop, stereo collapse)
   - **Broadband / Transient SFX** (rain, steel clashes, glass shatter — exposes over-harmonic smoothing & transient blunting)
4. **Always pair audio metrics with video drift & A/V sync:** Whenever an audio intervention touches shared H3 weights/activations, report video preservation (`Vid PSNR/SSIM`, `DINO` drift, `Laplacian` sharpness) and `Sync0` / onset lag alongside audio metrics.
5. **Respect MiniMax-H3's native masked-inpaint contract (`Exp 84`):** Never mutate continuous `noise_mask` mid-sampling via `DifferentialDiffusion` / `denoise_mask_function` (causes golden-rune artifacts because `MiniMaxH3.denoise_mask_conds` bakes `t_tok` once). Use strictly binary `0.0 / 1.0` `NestedTensor` masks with clean handoff (`H3StripNoiseMask` + `DisableNoise`).
6. **Always protect audio tokens under sparse / quantized attention:** Disabling audio protection (`SLA prot_aud=F`, `Sol sinks=OFF`, `kvfp4s` without `exact_av_rows`) consistently collapses stereo (`StCorrM`) and spikes harshness/comb-ringing.
7. **Always check `audio_meter_v2.py` vs deprecated `audio_quality_meter.py` (v1):** Never use v1 (`code/meters/legacy/audio_quality_meter_v1_deprecated.py`) for new conclusions; it is kept strictly for historical forensics.

---

## Standard Comparison Listening / Video Rule (Dylan, `2026-12-04`)

For 3-way A/V showcase comparisons:
- **Panel 1 (LEFT, Amber):** Fast raw turbo baseline
- **Panel 2 (CENTER, Green):** Candidate method
- **Panel 3 (RIGHT, Gold):** Gold `Base-H3 25-Step` reference
- **100% untouched full brightness** (no dimming inactive panels), loudness-matched `-16 LUFS` for playback reels, `<9.5 MB` for Discord sharing, and lossless FLAC/WAV preserved on `/mnt/weights`.
