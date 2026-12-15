# `h3-audio-explorations` — Active Research TODO & Execution Tracker

> Live prioritized backlog derived from [`research/graph/EXPERIMENT_SCORECARD.md`](research/graph/EXPERIMENT_SCORECARD.md) and [`research/graph/GRAPH_REPORT.md`](research/graph/GRAPH_REPORT.md). Heavy media (`.wav`, `.flac`, `.mp4`, `.safetensors`) always write to `/mnt/weights/ai/h3-audio-explorations/`; only compact JSON/CSV summaries, scripts, and reports commit here.

---

## Sprint Block A — Stage-0 Ceilings, Codec Floor & Ref2VA Baseline (`~2 hr`, High Leverage)

- [x] **`H17` (`AQ_ROI 8.64`, `Lev 7.80` #1)** — Zero-DiT H3 `DAC + BigVGAN` Audio-VAE Electroacoustic Ceiling Bench (`S1–S10`, `FP32` vs `BF16`). **DONE (`2026-12-14`, [`results/2026-12_stage0_vae_and_parity/H17_H64A_REPORT.md`](results/2026-12_stage0_vae_and_parity/H17_H64A_REPORT.md)):** Flat `±0.54 dB` `50 Hz–4 kHz` (`42.4 dB` SINAD), then rolls off `-7.1 dB @ 8 kHz`, `-11.5 dB @ 12 kHz`, `-22.5 dB @ 14 kHz`; `40 Hz` sidebands jump `-46.2 → -21.4 dB` at `4 kHz`; broadband stereo phase breaks (`anti-phase StCorr = -0.264`); `FP32` beats `BF16` by `+5.0 dB` SINAD & `+27.8 dB` L→R silence isolation.
- [x] **`H64a` (`AQ_ROI 8.18`, `Lev 5.88`)** — `+50 ms` / `+100 ms` Pre-Roll & Reflect-Pad Edge-Step Audit. **DONE (Zero-DiT, [`H17_H64A_REPORT.md`](results/2026-12_stage0_vae_and_parity/H17_H64A_REPORT.md)):** `preroll_zero_2f_50ms` cuts silence edge step `+1.89 → +0.24 dB`, while `latent_reflect_4f_100ms` flattens `-30 dBFS` room-tone `0–20 ms` dip `-2.63 → -0.01 dB` (verify on live DiT latents next!).
- [ ] **`H3.5` (`CTRL_ROI 8.14`)** — `15 min` `32×32` Jacobian Ref2VA Emotion-vs-Identity Leak Measurement (hold identity fixed, vary ref emotion `neutral → contempt → exhaustion → rage`, measure `driftmeter.breath_events` & F0/ECAPA).
- [ ] **`H3.3` (`CTRL_ROI 8.54` #1)** — `30 min` `32×32` Voiced-Only, Time-Shuffled & Mono-Prototype `ref_audio` Conditioning (strip noise/room/cadence before `audio_patch_proj` at zero training cost).

---

## Sprint Block B — Stage-0 Sampler Parity & `+0.0 s` Permanent Turbo Quality Floor (`~3–4 hr`)

- [ ] **`H43` (`AQ_ROI 8.76` #1, `Lev 3.56`)** — 4-Way Dual-Clock Sampler Parity Audit (Official `musubi-tuner` reference vs. current ComfyUI `ModelSamplingAV` audio carry vs. `LegacySampling` v0.30 derivative scaling vs. `ShiftClockSampler` / local `ComfyUI-MiniMaxH3DualClockSampler`). *Mandatory before training any repair adapter!*
- [ ] **`H35` (`AQ_ROI 8.18`, `Lev 7.00`)** — Step-by-Step `x0_pred_audio(s)` Artifact-Onset Filmstrip across Base 25st, `Pika 6st`, `AnyFlow 2.0 4st`, `pi-H3 2st`, and `LightX2V 4st` (pinpoint exact `σ_a` birth of F0 wobble, comb-ring, shimmer, and mono collapse).
- [ ] **`H65` (`AQ_ROI 8.74` #2)** — **Reverse `DeTangle` Audio-Excised Turbo LoRA (`vid=1.0, aud=α`, `+0.0 s`, zero hooks):** Closed-form A-side surgery on `Pika 6st` / `AnyFlow2 4st` / `LightX2V 4st` across `B34–B49` (+ optional Base `row 2` audio AdaLN) exported as drop-in `.safetensors`.
- [ ] **`H13` (`AQ_ROI 8.52` #4) + `H1.3`** — Shortest-Path Teacher-Error Audio Sigma Schedule (`Distill Locally`) per stratum + `Dual-Shift Tail` / `M_audio` unclamp / `Exp 38` 5-step graft audio scoring (`+0.0 s`).
- [ ] **`H59` (`AQ_ROI 8.12`, `C 6`)** — `50 × 56` `Audio_L ↔ Audio_R` Cross-Channel Stereo Head Atlas + Exact-LSE `m_LR` & Asymmetric Mid/Side `M_audio` Unclamp (cures BOTH Pika mono collapse & sparse-attention stereo ripping).

---

## Sprint Block C — Sub-Second Cached Finishing, Best-of-`N` & Zero-Regression Specialists

- [ ] **`H26+H38` (`AQ_ROI 8.48` #5)** — First 8-Arm Audio Repair Baseline Bakeoff (`Arms A–H`, using locally installed `ComfyUI-H3-AudioRefine` + `xyzDist` downscale + `Alex240z` Multi-Take) & Best-of-`N` Auto-Judged Audio (`audio_meter_v3` + Audio `cProjCos`).
- [ ] **`H61` + `H60` (#1 Graph Bridge Hub `betw = 0.1254`)** — 3-Tier Exact-LSE Residual-Cached Audio Substep Engine (`B00–04/25–34` + 4 sync heads live ROI-KV; `B05–24/35–44` cached audio-side `(O_v, L_v)` `<200 MB` BF16; `B45–49` pure audio-only → `<0.3 s/step`) + Two-Phase Clean-Video Finish.
- [ ] **`H62` (`AQ_ROI 8.14`)** — Per-`40 Hz`-Frame Harmonicity/Spectral-Flatness Gated Repair Blending (test on `action_blade_rain` + new `dialogue_in_rain` mixed stress stratum).
- [ ] **`H49+H50` (`AQ_ROI 8.16`) + `H1.1` / `H12+H16`** — Deliberate Synthetic DSP Corruption Counterfactuals (`shimmer` psychoacoustic clean-signal cap) → `<500 KB` repair Dials & 2D `(σ_v, σ_a)` `MosaicAudio` Specialist `H3MiniAudioGuide`s.
- [ ] **`H30` + `H51`** — Modality-Split `LiteCa` + `Swift` Audio Cache Veto & `StripeAttn` Asymmetric Acoustic Attention Precision.

---

## Sprint Block D — Direct Steering, Disentanglement, Multi-Stem & Orthogonal Audio Fine-Tuning

- [ ] **`H25` (`CTRL_ROI 8.18`)** — 5-Arm Cross-Lab Sync-Head Validation (`MatlowAI ∩ fblissjr`, isolating bidirectional hub `B23.H50`).
- [ ] **`H2.3` + `H63`** — Audio `cProjCos` Counterfactual Verifier + Closed-Loop `cProjCos → ClauseVolume` Softmax Auto-Balancer (cures ignored `<Audio 1>` refs & BGM bleed).
- [ ] **`H15+H46` (`CTRL_ROI 8.42`) + `H45`** — 10-Factor DSP Acoustic Factorization Lab (`WORLD`/RIR/M-S/HRTF/Noise) + `MSRCodec` 4-stream probes → orthogonal `<500 KB` zero-hook acoustic dials & 4-slot disentangled RefMods.
- [ ] **`H37` + `H44+H58`** — Unified Exact-LSE Attention Partition Engine + 4-Axis Decoupled Sampler (`Integration σ`, `Cond σ`, `Fractional Update Mask`, `Binary Context Mask`).
- [ ] **`H41+H42` (`CTRL_ROI 8.02`)** — Reproduce `AcademiaSD` Audio-Only LoRA Video Collapse and beat diverse video anchors via post-hoc `DeTangle` excision (`H41`) & online video-orthogonal gradients (`H42`).
- [ ] **`H11+H39` + `H20` + `H14+H24`** — `Soundwich` + Cached Multi-Take native stems, `AV-FlowEdit` surgical edits, and Closed-Loop Latent-Probe Acoustic Dials.
- [ ] **`H64b` *(Conditional — ONLY if `H17` reveals an irreducible BigVGAN tonal/click ceiling)*** — Frozen-Encoder Stereo-Aware BigVGAN Decoder Upgrade (100% compatible with all existing H3 DiT checkpoints).
