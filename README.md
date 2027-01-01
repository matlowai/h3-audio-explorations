# `h3-audio-explorations`

**Canonical research repository exploring MiniMax-H3 as an internally controllable audio production engine ("H3 Acoustic Director") — spanning low-step turbo audio recovery, exact-LSE attention partitioning, multi-stem generation, direct steering controls, DSP acoustic factorization, reference-audio exact-match vs. timbre-only control, fine-tuning, and electroacoustic distortion benchmarking.**

> **Storage policy:** This repository holds **code, lab notes, literature synthesis, forward hypotheses, benchmark specifications, and compact JSON/CSV telemetry only** (`<4 MiB`). All heavy `.wav`, `.flac`, `.mp4`, `.safetensors`, and model checkpoints live on `/mnt/weights` (indexed in [`results/HEAVY_MEDIA_MANIFEST.json`](results/HEAVY_MEDIA_MANIFEST.json)).

---

## Research Pillars

1. **Low-Step Turbo Audio Quality & Cached Multi-Rate (`hypotheses/01_turbo_audio_quality.md`, `05`, `06`)**
   - Closing the gap between 2–6 step turbo audio (`pi-H3 1.5`, `AnyFlow 2.0`, `Pika Flex`, `LightX2V`) and 25-step Base H3 without paying `+40–90 s` full-sequence overhead or harming broadband SFX.
   - Priority leads: 2D `(σ_v, σ_a)` Specialist `H3MiniAudioGuide`s (`UniAVC` + `MosaicAudio`), `AVCache` / `H3FrozenVideoCache` / `MiniMax-H3-Swift` audio-veto caching, `Alex240z` Multi-Take + Frozen Cache (`8-Arm Repair Bakeoff`), shortest-path teacher-error audio schedules (`Distill Locally`), `<500 KB` `DeTangle` redirector, and `AV-FlowEdit` / binary `0/1` surgical audio edits.
2. **Unified Exact-LSE Attention Partition Engine & Direct Steering (`research/synthesis/UNIFIED_ATTENTION_AND_DAW_ARCHITECTURE.md`, `hypotheses/02`, `05`, `06`)**
   - Unifying `Alex240z` exact LSE split-attention merging + `fblissjr` `ClauseVolume` / `AudioRefRouter` / `SoundCues` + `Soundwich` native H3 multi-stem carriers + our cross-validated Universal Sync Heads (**`4/6` forward `A←V` & `2/5` reverse `V←A` independent overlap with Fred Bliss, including shared bidirectional hub `B23.H50`** — see [`research/synthesis/SYNC_HEAD_CROSS_VALIDATION.md`](research/synthesis/SYNC_HEAD_CROSS_VALIDATION.md)).
   - Porting `Exp 43/44` 2D-depth audio basins + **Closed-Loop Latent-Probe Acoustic Dials** (`H14`/`H24`), Audio `cProjCos` counterfactual reranking, and Best-of-`N` shared-video auto-judging (`H38`).
3. **DSP Acoustic Factorization, Separation & Reference-Audio Timbre Control (`research/synthesis/ACOUSTIC_FACTORIZATION_LAB.md`, `hypotheses/03`)**
   - Separating **background noise, room reverb, non-diegetic BGM, foley/SFX, and dialogue** via 10 controlled single-factor DSP pairs (`Where Does Timbre Hide?` blueprint) compiled into orthogonal `<500 KB` `DeTangle` zero-hook dials — plus `Soundwich` / `SepGen` native multi-stem generation.
   - Decoupling **reference-audio exact match** (using exact-waveform bypass when verbatim audio preservation is requested!) vs. **voice timbre influence only** (without bleeding noise, room, or cadence) via `AudioRefRouter` depth-split + dynamic release, voiced-only/shuffled `ref_audio` latents, `NAVA` per-character binding, `ControlFoley` timbre-without-timing, `voice-api` rolling latent voice memory, and `H3.5` Jacobian emotion probing.
4. **Audio Fine-Tuning & Cross-Model Grafting (`hypotheses/04_finetuning_and_cross_model.md`)**
   - Audio-only LoRA + post-hoc `DeTangle` video-null-space excision (benchmarked against Fred's LTX audio-only IC-LoRA paradigm), ATOS repair-to-distill, and minimal-block (`B00–04 + B25–34`) `V→A` cross-model foley/ADR grafting.
5. **Electroacoustic, Loudspeaker & PRISM-Stratified Benchmarks (`benchmarks/`)**
   - Expanding `audio_meter_v2.py` with **PRISM-Bench** stratification, **Fraunhofer ODAQ**, **SMPTE / 32k-CCIF / IEC 60268-5 32-tone Multitone IMD**, **THD / Rub & Buzz / GedLee $G_m$**, **Farina ESS + CSD + Group Delay + MTF/STI**, **40 Hz stride sidebands**, **ITU-R BS.1770-4 / EBU R128 `LUFS`/`4× dBTP`/`PSR`**, **Zwicker Roughness/Sharpness + PEAQ**, **UTMOS/NISQA/DNSMOS/ViSQOL/SI-SDR/MR-STFT/Demucs**, and a **Zero-DiT H3 Audio-VAE Ceiling Bench** (`H17`).

---

## Saving

Since December 31, 2026 the scripts in `code/` save with the signed **MAI Video Out** and **MAI Audio Out** nodes from [ComfyUI-MAINodes](https://github.com/matlowai/ComfyUI-MAINodes) v1.2.24 or later, which mark
each file as AI-generated ([why](https://github.com/matlowai/ComfyUI-MAINodes/blob/main/docs/CALIFORNIA_AI_DISCLOSURE.md)). Runs before that date used ComfyUI's own save nodes and are not signed. Only the save nodes changed; the FLAC is encoded the same way.

## Repository Map

```text
h3-audio-explorations/
├── README.md                                  # This overview
├── TODO.md                                    # Prioritized active research TODO & Sprint A/B/C/D execution tracker
├── AGENTS.md                                  # Research & measurement invariants (pre-AAC FLAC, -23 LUFS, SFX gate, /mnt/weights hygiene)
├── THANKS.md                                  # Full external attributions, community repos & IEC/AES/ITU/Klippel standards
├── research/
│   ├── SOURCE_INDEX.md                        # Master index of external papers, H3 community repos, factorization codecs & indexes
│   ├── graph/
│   │   ├── knowledge_graph.json               # Machine-readable typed graph (73 nodes, 140 directed edges)
│   │   ├── analyze_graph.py                   # Graph validator, betweenness/coverage analyzer & report generator
│   │   ├── GRAPH_REPORT.md                    # Computed bridge hubs, failure-mode coverage, conflicts & provenance
│   │   ├── score_experiments.py               # Multi-criteria 1-10 ROI scorer across all 38 distinct experiments
│   │   ├── experiment_scores.json             # Machine-readable 1-10 scores & AQ_ROI / CTRL_ROI / Leverage rankings
│   │   └── EXPERIMENT_SCORECARD.md            # Ranked Audio Quality, Control & Asymmetric Leverage tables + 3-day sprint plan
│   └── synthesis/
│       ├── UNIFIED_ATTENTION_AND_DAW_ARCHITECTURE.md  # Exact-LSE Partition Engine (H37) + H3 Acoustic Director blueprint
│       ├── SYNC_HEAD_CROSS_VALIDATION.md      # MatlowAI <-> Fred Bliss (fblissjr) 50x56 sync-head overlap & 5-arm protocol
│       ├── ACOUSTIC_FACTORIZATION_LAB.md      # 10-factor DSP contrastive lab (WORLD/RIR/M-S/HRTF/Noise) for clean DeTangle dials
│       ├── FOUR_AXIS_SAMPLER_AND_CORRUPTION_TRAINING.md  # Dual-Clock Parity (H43), 4-Axis Sampler (H44), AcademiaSD DeTangle (H41-42), Asymmetric Precision (H51) & Corruption Training (H49)
│       └── QUALITY_GRAPH_AND_EMERGENT_SYNTHESIS.md  # 3-pass causal anatomy, 5 structural paradoxes, emergent H59-H66 & Pareto ROI ladder
├── docs/
│   ├── EXPERIMENT_CATALOG.md                  # Chronological catalog of all 7 local eras (2026-08-06 -> 2026-12-14)
│   ├── ARCHITECTURE_AND_MECHANISMS.md         # MiniMax-H3 audio VAE (32kHz DAC+BigVGAN, 40Hz) & 50-block DiT internal map
│   ├── KNOWN_TRAPS_AND_AUDITS.md              # 17 hard-won traps & falsified dead ends (read before launching runs!)
│   └── EXTERNAL_REPOS_INTEGRATION.md          # Tiered integration ledger & 4-step intake rubric
├── hypotheses/
│   ├── README.md                              # Unified index & Stage-0-first execution order (H1.1–H4.3 + H11–H66)
│   ├── 01_turbo_audio_quality.md              # H1.1–H1.5: Low-step turbo quality & cached multi-rate
│   ├── 02_audio_steering_and_control.md       # H2.1–H2.4: Basin dials, sync-head gain, cProjCos & hidden prefix
│   ├── 03_attribute_separation_and_ref_timbre.md  # H3.1–H3.5: Noise/room/BGM separation & exact-match vs timbre-only ref audio
│   ├── 04_finetuning_and_cross_model.md       # H4.1–H4.3: Audio-only fine-tuning, DeTangle excision & B00–04/B25–34 V->A engine
│   ├── 05_multistem_editing_and_closed_loop.md    # H11–H24: Soundwich+AVCache, UniAVC 2D, MosaicAudio, Closed-Loop Probes, FlowEdit
│   ├── 06_attention_partition_and_community_synergies.md  # H25–H40: Unified LSE Engine, Multi-Take+Cache, ClauseVolume, SoundCues, Swift Veto
│   ├── 07_interference_clocks_and_factorization_codecs.md # H41–H58: AcademiaSD DeTangle, ShiftClock Parity, 4-Axis Sampler, MSRCodec, Point-and-Play, Shimmer, StripeAttn, Issue #95
│   └── 08_emergent_graph_syntheses.md         # H59–H66: L<->R Stereo Atlas, 3-Tier Residual Cache (<0.3s), Frame-Gated Repair, Reverse DeTangle LoRA, Auto-Mix, Pre-Roll & Quality Stack
├── benchmarks/
│   ├── README.md                              # Gate 1 (synthetic) -> Gate 2 (real paired + ears) governance
│   ├── AUDIO_ENGINEERING_METRICS_ROADMAP.md   # Loudspeaker, broadcast, psychoacoustic, PRISM-Bench & neural MOS specs
│   ├── SYNTHETIC_VAE_AND_DIT_TEST_BENCH.md    # Direct stimulus bench (S1–S10: SMPTE/CCIF/Multitone/ESS/Impulse) on Audio VAE & DiT
│   └── BENCHMARK_TRAJECTORIES.md              # 6 benchmark tracks + First 8-Arm Audio Repair Baseline Bakeoff (Arms A–H)
├── code/                                      # 25 consolidated Python scripts & ComfyUI nodes (meters, comfy_nodes, mech_interp, runners)
├── notes/                                     # 16 archived primary lab reports & skills (2026-08 through 2026-12-14)
└── results/                                   # 19 compact JSON/CSV telemetry files + PROVENANCE_INDEX.json + HEAVY_MEDIA_MANIFEST.json
```

---

## Headline Verified Findings Already on Record

- **Calibrated `N=20` Native 720p Oracle (`2026-12-03`):** `Spark 20%` is a free `1.82×` Base-H3 speedup (statistically indistinguishable from Dense on all 5 metrics); `H3PostVideoAudioPass` cuts `pi-H3 2st` F0 wobble `-5.4 to -6.6c (p≤0.0003)` and un-collapses Pika's comb-ring (`-0.74, p=0.004`) and mono collapse (`-0.096, p=0.0001`).
- **Universal 50×56 A↔V Sync Heads (`2026-12-04`):** Cross-scene consensus `r=0.926` (`A←V`: `b18.h02, b28.h27, b32.h31, b36.h54, b23.h50, b11.h51`) and `r=0.880` (`V←A`: `b27.h01, b24.h29, b19.h33, b32.h16, b22.h22`).
- **Bimodal `V→A` Causality (`2026-12-14` `Exp D`):** Video tokens drive audio bimodally at **`B00–04 (0.315)`** and **`B25–34 (0.210/0.180)`**, dropping to **`0.014` in `B45–49`**.
- **Modality-Selective Turbo Collapse (`2026-12-10` `Exp 6`):** 8 H3 Turbo LoRAs collapse `B28–49` to `99.8%` Rank-1 and lock onto AdaLN in strict order **`video (0.45–0.54) > text (0.33–0.42) > audio (0.21–0.29)`**.
- **32×32 Real-Time Audio Lab (`2026-08-09` & `09-06`):** `0.70 s` (4-step turbo, `7.4×` RT) / `2.49 s` (25-step base, `2.1×` RT) for `5.17 s` stereo; #1 lowest high-WER failure rate (`4` rows `>0.25`) and #1 self-consistency (`0.957` ECAPA) in Village Zero TTS Bakeoff.
- **Audio Protection Invariant:** Disabling audio protection under sparse/quantized attention (`SLA prot_aud=F`, `Sol sinks=OFF`, `kvfp4s` without `exact_av_rows`) consistently collapses stereo and spikes harshness/comb-ringing.
