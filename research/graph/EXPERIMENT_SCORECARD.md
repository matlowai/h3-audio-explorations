# MiniMax-H3 Audio Experiments — Multi-Criteria 1–10 ROI Scorecard

> **Epistemic Note:** All 1–10 ratings below are **calibrated engineering triage priors** (not measured experimental outcomes), generated reproducibly by [`score_experiments.py`](score_experiments.py) from local telemetry (`E01–E15`), locally installed node inventory, and our 73-node knowledge graph ([`GRAPH_REPORT.md`](GRAPH_REPORT.md)).

## Scoring Rubric (1–10, Higher = Better)

| Code | Axis | Definition |
| :--- | :--- | :--- |
| **`Q`** | **Audio Quality Gain** | Expected perceptual & electroacoustic improvement (`F0Jit`, `HNR`, `CombPk`, `StCorrM`, `BW95`, `THD/IMD`, zero SFX regression). |
| **`C`** | **Control & Separation** | Direct acoustic steering, timbre-vs-exact-match, noise/room/BGM separation, sync, or multi-stem control. |
| **`S`** | **Speed / Zero-Cost Elegance** | `10` = `+0.0 s` / zero hooks / faster; `8` = `<1–2 s`; `5` = `+3–8 s`; `1` = very heavy overhead. |
| **`E`** | **Ease / Low Effort** | `10` = `<30 min` script, 0 training, code on disk; `7` = half-day / `<1 GPU-hr`; `4` = 2–3 days / `3–4 GPU-hr`; `2` = multi-week. |
| **`P`** | **Confidence (Prob. Works)** | `9–10` = directly backed by verified local H3 data/code; `7–8` = strong paper/cross-model proof; `5–6` = exploratory/off-manifold risk. |
| **`U`** | **Downstream Unlock** | Stage-0 bug elimination, graph betweenness centrality, or architectural reuse across other tracks. |

**Formulas:**
- **`AQ_ROI` (Audio Quality Bang-for-Effort):** `0.34*Q + 0.14*S + 0.24*E + 0.16*P + 0.12*U`
- **`Leverage` (Asymmetric Bang / Effort Cost):** `((0.55*Q + 0.25*U + 0.20*S) * (P/10)) / (11 - E)`
- **`CTRL_ROI` (Control & Timbre Bang-for-Effort):** `0.34*C + 0.14*Q + 0.14*S + 0.20*E + 0.18*P`

---

## 1. Top 15 — Audio Quality Bang-for-Effort (`AQ_ROI`)

| Rank | ID | Experiment | `Q` | `C` | `S` | `E` | `P` | `U` | **`AQ_ROI`** | **Lev** | Latency | Effort |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | **`H43`** | 4-Way Dual-Clock Sampler Parity Audit (Official vs Carry vs Legacy vs ShiftClock) | 8 | 2 | 10 | 9 | 8 | 10 | **8.76** | `3.56` | +0.0 s | 1-2 hr / <0.5 GPU-hr |
| 2 | **`H65`** | Reverse DeTangle Audio-Excised Turbo LoRA (vid=1.0, aud=alpha, .safetensors) | 9 | 4 | 10 | 8 | 8 | 9 | **8.74** | `2.45` | +0.0 s | 1-2 hr / 30m GPU |
| 3 | **`H17`** | Zero-DiT Audio-VAE Electroacoustic Ceiling (S1-S10 + MOSS-Eval + zimtohrli) | 6 | 2 | 10 | 10 | 10 | 10 | **8.64** | `7.80` | +0.0 s | 30 min / ~1-2 GiB VRAM |
| 4 | **`H13`** | Shortest-Path Teacher-Error Audio Sigma Schedule (Distill Locally) | 8 | 3 | 10 | 9 | 8 | 8 | **8.52** | `3.36` | +0.0 s | 1-2 hr / 45m GPU |
| 5 | **`H26_38`** | 8-Arm Repair Bakeoff & Cached Multi-Take Best-of-N Auto-Judged Audio | 9 | 5 | 7 | 8 | 9 | 9 | **8.48** | `2.58` | +2-6 s | 0.5-1 day / 1 GPU-hr |
| 6 | **`H60`** | Two-Phase Audio-Anchor -> Clean-Video High-Res Finish Schedule | 9 | 4 | 8 | 7 | 9 | 8 | **8.26** | `1.92` | +1-3 s (w/ cache) | 0.5 day / 30m GPU |
| 7 | **`H35`** | Step-by-Step x0_pred Audio Artifact-Onset Map (Brioch + Shimmer) | 5 | 2 | 10 | 10 | 10 | 9 | **8.18** | `7.00` | 0 (offline) | 30 min / 15m GPU |
| 8 | **`H64a`** | +50 ms Pre-Roll Audio Edge-Step Trim & 40 Hz Latent De-Click | 7 | 1 | 10 | 10 | 8 | 6 | **8.18** | `5.88` | +0.0 s (+0.02% tok) | 15 min / 0 training |
| 9 | **`H49_50`** | Deliberate Synthetic DSP Corruption Counterfactuals + Shimmer Removal Cap | 8 | 6 | 10 | 7 | 8 | 9 | **8.16** | `1.73` | +0.0 s (Dial) | 1 day / 1 GPU-hr |
| 10 | **`H62`** | Per-40Hz-Frame Harmonicity/Flatness-Gated Repair Blending | 8 | 5 | 9 | 8 | 8 | 8 | **8.14** | `2.19` | +0.05 s | 3 hr / 30m GPU |
| 11 | **`H1.1`** | H3MiniAudioGuide (~2-4 MiB Bottleneck-64 Residual, B36/42/48) | 9 | 3 | 10 | 6 | 8 | 8 | **8.14** | `1.43` | +0.05 s | 1 day / 1.5 GPU-hr |
| 12 | **`H59`** | L<->R Cross-Channel Stereo Head Atlas & Asymmetric Mid/Side Unclamp | 8 | 6 | 10 | 8 | 7 | 8 | **8.12** | `1.96` | +0.0 s | 2-3 hr / 45m GPU |
| 13 | **`H1.3`** | Audio Dual-Shift Tail + M_audio Unclamp + 5-Step Quality Graft Scoring | 7 | 3 | 10 | 9 | 8 | 7 | **8.06** | `3.04` | +0.0 s | 1 hr / 45m GPU |
| 14 | **`H25`** | 5-Arm Cross-Lab Sync-Head Validation (MatlowAI cap fblissjr, B23.H50 Hub) | 6 | 8 | 10 | 8 | 9 | 9 | **7.88** | `2.27` | +0.0 s | 2-3 hr / 1 GPU-hr |
| 15 | **`H3.3`** | Voiced-Only, Time-Shuffled & Mono-Prototype ref_audio Conditioning | 6 | 9 | 10 | 9 | 8 | 8 | **7.84** | `2.92` | +0.0 s (faster) | 1 hr / 30m GPU |

---

## 2. Top 10 — Asymmetric Lottery Tickets (Highest Value ÷ Effort Cost)

Experiments you can finish in **15 minutes to 2 hours** that immediately eliminate hidden traps or deliver `+0.0 s` permanent gains:

| Rank | ID | Experiment | `Q` | `E` | `P` | `U` | **Leverage** | Why Do This Immediately |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | **`H17`** | Zero-DiT Audio-VAE Electroacoustic Ceiling (S1-S10 + MOSS-Eval + zimtohrli) | 6 | 10 | 10 | 10 | **7.80** | Runs right now on ~2 GiB VRAM; separates irreducible DAC/BigVGAN limits from DiT. |
| 2 | **`H35`** | Step-by-Step x0_pred Audio Artifact-Onset Map (Brioch + Shimmer) | 5 | 10 | 10 | 9 | **7.00** | Shows exact sigma birth of F0 wobble, comb-ring, shimmer & mono collapse across distills. |
| 3 | **`H3.5`** | Jacobian Ref2VA Emotion-vs-Identity Leak Measurement (32x32) | 4 | 10 | 10 | 8 | **6.20** | 15-min 32x32 experiment quantifying exact prosody leak in stock ref2va today. |
| 4 | **`H64a`** | +50 ms Pre-Roll Audio Edge-Step Trim & 40 Hz Latent De-Click | 7 | 10 | 8 | 6 | **5.88** | Directly tests erasing measured +10 to +17 dB t=20ms edge step & 40Hz click lattice. |
| 5 | **`H43`** | 4-Way Dual-Clock Sampler Parity Audit (Official vs Carry vs Legacy vs ShiftClock) | 8 | 9 | 8 | 10 | **3.56** | Local DualClockSampler already installed; could eliminate ODE bugs before any training. |
| 6 | **`H13`** | Shortest-Path Teacher-Error Audio Sigma Schedule (Distill Locally) | 8 | 9 | 8 | 8 | **3.36** | Reallocates NFE into [0.45->0.05] formant/transient zone per stratum at zero extra time. |
| 7 | **`H1.3`** | Audio Dual-Shift Tail + M_audio Unclamp + 5-Step Quality Graft Scoring | 7 | 9 | 8 | 7 | **3.04** | Zero-training sweep directly ports verified Exp 71/4B/38 video wins to audio stream. |
| 8 | **`H3.3`** | Voiced-Only, Time-Shuffled & Mono-Prototype ref_audio Conditioning | 6 | 9 | 8 | 8 | **2.92** | Zero-training tensor transform before audio_patch_proj stripping room/noise/cadence. |
| 9 | **`H26_38`** | 8-Arm Repair Bakeoff & Cached Multi-Take Best-of-N Auto-Judged Audio | 9 | 8 | 9 | 9 | **2.58** | H3FrozenVideoCache already installed locally; Best-of-4 shared-video cuts outlier failure fast. |
| 10 | **`H65`** | Reverse DeTangle Audio-Excised Turbo LoRA (vid=1.0, aud=alpha, .safetensors) | 9 | 8 | 8 | 9 | **2.45** | Bakes verified Aug-9 0.5-beats-0.8 & Exp-10 53.6x silencing into drop-in Turbo LoRA. |

---

## 3. Top 10 — Audio Control, Timbre & Separation Bang-for-Effort (`CTRL_ROI`)

| Rank | ID | Experiment | `C` | `Q` | `S` | `E` | `P` | **`CTRL_ROI`** | Rationale |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | **`H3.3`** | Voiced-Only, Time-Shuffled & Mono-Prototype ref_audio Conditioning | 9 | 6 | 10 | 9 | 8 | **8.54** | Zero-training tensor transform before audio_patch_proj stripping room/noise/cadence. |
| 2 | **`H15_46`** | 10-Factor DSP Factorization Lab + MSRCodec Probes -> <500KB Dials & 4-Slot RefMods | 10 | 7 | 10 | 6 | 8 | **8.42** | Cleanest supervision for noise/room/BGM/timbre/prosody separation; zero-hook sliders. |
| 3 | **`H25`** | 5-Arm Cross-Lab Sync-Head Validation (MatlowAI cap fblissjr, B23.H50 Hub) | 8 | 6 | 10 | 8 | 9 | **8.18** | p<1e-9 independent overlap on 4 A<-V heads + B23.H50; unlocks surgical lip-sync & mute. |
| 4 | **`H3.5`** | Jacobian Ref2VA Emotion-vs-Identity Leak Measurement (32x32) | 7 | 4 | 10 | 10 | 10 | **8.14** | 15-min 32x32 experiment quantifying exact prosody leak in stock ref2va today. |
| 5 | **`H41_42`** | AcademiaSD Audio-LoRA Video-Collapse Cure (DeTangle Excision & Orthogonal Gradients) | 9 | 8 | 10 | 5 | 8 | **8.02** | Unlocks training studio voice/foley/music H3 LoRAs with zero video collapse or anchors. |
| 6 | **`H31_32`** | AudioRefRouter Depth-Split Release + ClauseVolume Continuous Prompt Sliders | 9 | 6 | 9 | 7 | 8 | **8.00** | Existing fblissjr H3 reference code; continuous m_dialogue/m_music/m_ref + melody drop. |
| 7 | **`H44_58`** | 4-Axis Decoupled Sampler (Integration/Cond Sigma + Fractional/Binary Mask) | 8 | 7 | 10 | 6 | 9 | **7.92** | Fixes Exp 84 runes & long-form boundary gibberish via xmarre + SigmaFix contract. |
| 8 | **`H2.3`** | Audio-Stream cProjCos Counterfactual Judge & Audio Reverse Q-Former | 8 | 6 | 8 | 8 | 9 | **7.90** | Exp A hit 10/10 on video; enables automated Best-of-N judging & clause attribution. |
| 9 | **`H37`** | Unified Exact-LSE Attention Partition Engine (H3 Core Infrastructure) | 9 | 7 | 9 | 4 | 9 | **7.72** | Replaces conflicting monkeypatches; single foundation for H61/H26/H11/H31/H32/H59/H63. |
| 10 | **`H63`** | Closed-Loop Audio cProjCos -> ClauseVolume Softmax Auto-Balancer | 9 | 7 | 8 | 6 | 7 | **7.62** | Fixes ignored <Audio 1> refs, BGM drown-out, and dialogue balance in one zero-train pass. |

---

## 4. Complete Scored Ledger (All 38 Distinct Experiments)

| ID | Bucket | `Q` | `C` | `S` | `E` | `P` | `U` | `AQ_ROI` | `CTRL_ROI` | `TOTAL` | `Lev` | Experiment |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`H15_46`** | Separation & Timbre | 7 | 10 | 10 | 6 | 8 | 10 | 7.70 | 8.42 | **8.17** | 1.34 | 10-Factor DSP Factorization Lab + MSRCodec Probes -> <500KB Dials & 4-Slot RefMods |
| **`H3.3`** | Ref Timbre Control | 6 | 9 | 10 | 9 | 8 | 8 | 7.84 | 8.54 | **8.15** | 2.92 | Voiced-Only, Time-Shuffled & Mono-Prototype ref_audio Conditioning |
| **`H25`** | Sync & Control | 6 | 8 | 10 | 8 | 9 | 9 | 7.88 | 8.18 | **8.02** | 2.27 | 5-Arm Cross-Lab Sync-Head Validation (MatlowAI cap fblissjr, B23.H50 Hub) |
| **`H65`** | Zero-Cost Quality | 9 | 4 | 10 | 8 | 8 | 9 | 8.74 | 7.06 | **7.95** | 2.45 | Reverse DeTangle Audio-Excised Turbo LoRA (vid=1.0, aud=alpha, .safetensors) |
| **`H41_42`** | Audio Fine-Tuning | 8 | 9 | 10 | 5 | 8 | 9 | 7.68 | 8.02 | **7.95** | 1.15 | AcademiaSD Audio-LoRA Video-Collapse Cure (DeTangle Excision & Orthogonal Gradients) |
| **`H44_58`** | Long-Form / Infill | 7 | 8 | 10 | 6 | 9 | 9 | 7.74 | 7.92 | **7.87** | 1.46 | 4-Axis Decoupled Sampler (Integration/Cond Sigma + Fractional/Binary Mask) |
| **`H26_38`** | Fast Refinement | 9 | 5 | 7 | 8 | 9 | 9 | 8.48 | 7.16 | **7.84** | 2.58 | 8-Arm Repair Bakeoff & Cached Multi-Take Best-of-N Auto-Judged Audio |
| **`H49_50`** | Learned Repair | 8 | 6 | 10 | 7 | 8 | 9 | 8.16 | 7.40 | **7.84** | 1.73 | Deliberate Synthetic DSP Corruption Counterfactuals + Shimmer Removal Cap |
| **`H59`** | Zero-Cost Quality | 8 | 6 | 10 | 8 | 7 | 8 | 8.12 | 7.42 | **7.80** | 1.96 | L<->R Cross-Channel Stereo Head Atlas & Asymmetric Mid/Side Unclamp |
| **`H3.5`** | Ref Control Gate | 4 | 7 | 10 | 10 | 10 | 8 | 7.72 | 8.14 | **7.79** | 6.20 | Jacobian Ref2VA Emotion-vs-Identity Leak Measurement (32x32) |
| **`H2.3`** | Control & Judge | 6 | 8 | 8 | 8 | 9 | 9 | 7.60 | 7.90 | **7.74** | 2.15 | Audio-Stream cProjCos Counterfactual Judge & Audio Reverse Q-Former |
| **`H43`** | Stage-0 Gate | 8 | 2 | 10 | 9 | 8 | 10 | 8.76 | 6.44 | **7.66** | 3.56 | 4-Way Dual-Clock Sampler Parity Audit (Official vs Carry vs Legacy vs ShiftClock) |
| **`H17`** | Stage-0 Gate | 6 | 2 | 10 | 10 | 10 | 10 | 8.64 | 6.72 | **7.64** | 7.80 | Zero-DiT Audio-VAE Electroacoustic Ceiling (S1-S10 + MOSS-Eval + zimtohrli) |
| **`H13`** | Zero-Cost Quality | 8 | 3 | 10 | 9 | 8 | 8 | 8.52 | 6.78 | **7.63** | 3.36 | Shortest-Path Teacher-Error Audio Sigma Schedule (Distill Locally) |
| **`H62`** | Zero-Regression Gate | 8 | 5 | 9 | 8 | 8 | 8 | 8.14 | 7.12 | **7.63** | 2.19 | Per-40Hz-Frame Harmonicity/Flatness-Gated Repair Blending |
| **`H31_32`** | Ref & Clause Control | 6 | 9 | 9 | 7 | 8 | 8 | 7.22 | 8.00 | **7.61** | 1.42 | AudioRefRouter Depth-Split Release + ClauseVolume Continuous Prompt Sliders |
| **`H37`** | Core Architecture | 7 | 9 | 9 | 4 | 9 | 10 | 7.24 | 7.72 | **7.60** | 1.05 | Unified Exact-LSE Attention Partition Engine (H3 Core Infrastructure) |
| **`H61`** | Fast Engine Hub | 9 | 6 | 9 | 5 | 7 | 10 | 7.84 | 6.82 | **7.51** | 1.08 | 3-Tier Exact-LSE Residual-Cached Audio Substep Engine (<0.3s/step, <500MB) |
| **`H60`** | Fast Refinement | 9 | 4 | 8 | 7 | 9 | 8 | 8.26 | 6.76 | **7.51** | 1.92 | Two-Phase Audio-Anchor -> Clean-Video High-Res Finish Schedule |
| **`H12_16`** | Learned Repair | 10 | 6 | 9 | 4 | 7 | 9 | 7.82 | 6.76 | **7.46** | 0.96 | 2D (sigma_v, sigma_a) MosaicAudio Specialist MiniAudioGuides (6 Specialists) |
| **`H63`** | Control & Quality | 7 | 9 | 8 | 6 | 7 | 8 | 7.02 | 7.62 | **7.38** | 1.04 | Closed-Loop Audio cProjCos -> ClauseVolume Softmax Auto-Balancer |
| **`H35`** | Diagnostic | 5 | 2 | 10 | 10 | 10 | 9 | 8.18 | 6.58 | **7.29** | 7.00 | Step-by-Step x0_pred Audio Artifact-Onset Map (Brioch + Shimmer) |
| **`H1.3`** | Zero-Cost Quality | 7 | 3 | 10 | 9 | 8 | 7 | 8.06 | 6.64 | **7.28** | 3.04 | Audio Dual-Shift Tail + M_audio Unclamp + 5-Step Quality Graft Scoring |
| **`H1.1`** | Learned Repair | 9 | 3 | 10 | 6 | 8 | 8 | 8.14 | 6.32 | **7.28** | 1.43 | H3MiniAudioGuide (~2-4 MiB Bottleneck-64 Residual, B36/42/48) |
| **`H1.5_55`** | Surgical Edit | 8 | 7 | 7 | 6 | 8 | 7 | 7.26 | 7.12 | **7.19** | 1.21 | Binary 0/1 Surgical Audio Infill + SpectraMend Confidence-Weighted TF Blend |
| **`H11_39`** | Multi-Stem DAW | 7 | 10 | 6 | 4 | 8 | 9 | 6.54 | 7.46 | **7.11** | 0.83 | Native Multi-Stem Generation (Soundwich + Multi-Take + AVCache Residuals) |
| **`H64a`** | Codec / Zero-Cost | 7 | 1 | 10 | 10 | 8 | 6 | 8.18 | 6.16 | **7.04** | 5.88 | +50 ms Pre-Roll Audio Edge-Step Trim & 40 Hz Latent De-Click |
| **`H14_24`** | Closed-Loop Control | 7 | 9 | 8 | 4 | 7 | 8 | 6.54 | 7.22 | **6.98** | 0.75 | Closed-Loop Latent-Probe Acoustic Dials (H14) & Probe-to-LoRA Compilation (H24) |
| **`H20`** | Surgical Edit | 7 | 9 | 7 | 5 | 7 | 7 | 6.52 | 7.28 | **6.94** | 0.82 | AV-FlowEdit / EchoEdit Spectrally Selective Difference-Flow Editing |
| **`H27`** | Fast Refinement | 7 | 3 | 8 | 8 | 8 | 7 | 7.54 | 6.16 | **6.80** | 1.92 | Selective Visual-Token Compression (xyzDist 0.5x vs Pixel-DS vs Mouth/Hand ROI) |
| **`H51`** | Speed + Quality | 7 | 2 | 10 | 6 | 9 | 8 | 7.62 | 5.88 | **6.75** | 1.41 | Asymmetric Acoustic-Pathway Attention Precision (StripeAttn / Sol3 / keboqi) |
| **`H29`** | Zero-Cost Quality | 6 | 4 | 10 | 8 | 6 | 7 | 7.16 | 6.28 | **6.72** | 1.41 | Decoupled Audio Conditioning Sigma vs Solver Sigma (ImageSigmaFix) |
| **`H30`** | Speed + Quality | 7 | 2 | 9 | 7 | 9 | 7 | 7.60 | 5.94 | **6.71** | 1.67 | Modality-Split LiteCa + Swift Audio Cache Veto & Exp-D Block Refresh |
| **`H28_36`** | Fast Refinement | 7 | 4 | 9 | 6 | 6 | 7 | 6.88 | 5.88 | **6.43** | 0.89 | Audio Decoder Jacobian Atlas (H36) + Spectral Hybrid Sampling (H28) |
| **`H64b`** | Codec Upgrade | 8 | 3 | 10 | 3 | 7 | 9 | 7.04 | 5.40 | **6.39** | 0.76 | Frozen-Encoder Stereo-Aware BigVGAN Decoder Upgrade (Gated on H17) |
| **`H18_47`** | Multi-Speaker Ref | 5 | 9 | 8 | 4 | 7 | 7 | 5.74 | 6.94 | **6.38** | 0.61 | Per-Character Identity Routing (NAVA) & Query-Selective Ref (Point-and-Play) |
| **`H19_56`** | Long-Term R&D | 6 | 10 | 7 | 2 | 6 | 8 | 5.42 | 6.70 | **6.22** | 0.45 | SepGen Estimated-Clean Stem Branch (H19) & PhysWave 4D Trajectory Audio (H56) |
| **`H52`** | Learned Repair | 7 | 3 | 9 | 4 | 6 | 5 | 6.16 | 5.14 | **5.66** | 0.59 | External Restoration Teacher (SonicMaster) Gated Distillation |

---

## 5. Optimal 3-Day Highest-ROI Sprint Plan (Maximizing Audio Quality First)

1. **Sprint Block A (~2 hours, zero training, runs mostly even while GPU 1 is busy):** `H17` (Audio-VAE Ceiling, ~2 GiB VRAM) + `H64a` (`+50 ms` pre-roll edge-step trim) + `H3.5` (`15 min` `32×32` ref2va emotion leak) + `H3.3` (`30 min` `32×32` voiced-only/shuffled `ref_audio`).
2. **Sprint Block B (~3 hours once 1 GPU is free, `+0.0 s` permanent Turbo floor):** `H43` (4-way Dual-Clock parity) → `H35` (`15 min` step-by-step `x0_pred` onset filmstrip) → **`H65` (Reverse `DeTangle` Audio-Excised Turbo LoRA `vid=1.0, aud=α`)** + **`H13` (Shortest-Path Audio Schedule)** + **`H59` (`L↔R` Stereo Head Atlas & Side Unclamp)**.
3. **Sprint Block C (Day 2–3, sub-second high-res finish & zero SFX regression):** `H26+H38` (8-Arm Bakeoff using already-installed `ComfyUI-H3-AudioRefine`) → **`H61` + `H60`** (3-tier `<0.3 s/step` Exact-LSE residual cache + Two-Phase Clean Finish) + **`H62`** (Per-`40 Hz`-frame harmonicity gate so rain/SFX never degrades) → **`H1.1`/`H12+H16`** (2D Specialist `H3MiniAudioGuide`s trained with `H49+H50` synthetic corruption pairs).
