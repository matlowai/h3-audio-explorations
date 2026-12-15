# `h3-audio-explorations`

**Canonical research repository for MiniMax-H3 audio quality, low-step turbo audio recovery, steering controls, audio attribute separation, reference-audio timbre vs. exact-match control, fine-tuning, and electroacoustic distortion benchmarking.**

> **Storage policy:** This repository holds **code, lab notes, forward hypotheses, benchmark specifications, and compact JSON/CSV telemetry only** (`<4 MiB`). All heavy `.wav`, `.flac`, `.mp4`, `.safetensors`, and model checkpoints live on `/mnt/weights` (indexed in [`results/HEAVY_MEDIA_MANIFEST.json`](results/HEAVY_MEDIA_MANIFEST.json)).

---

## Research Pillars

1. **Low-Step Turbo Audio Quality (`hypotheses/01_turbo_audio_quality.md`)**
   - Closing the gap between 2–6 step turbo audio (`pi-H3 1.5`, `AnyFlow 2.0`, `Pika Flex`, `LightX2V`) and 25-step Base H3 without paying `+40–90 s` full-sequence overhead or harming broadband SFX.
   - Priority leads: `H3MiniAudioGuide` (`~2–4 MiB`, `+0.05 s`), Modality-Split LiteCa / `H3FrozenVideoCache` interleaved multi-rate sub-steps, Audio `Dual-Shift Tail` + `M_audio` unclamp, `<500 KB` zero-hook `DeTangle` audio redirector, and binary `0/1` reverse-time surgical audio infill.
2. **Direct Audio Steering & Sync Controls (`hypotheses/02_audio_steering_and_control.md`)**
   - Porting `Exp 43/44` LTX-2.5 2D-depth audio basin steering (`3.52 dB` locked-seed acoustic dial) to MiniMax-H3's 50-block audio residual stream (`<500 KB` zero-hook Kohya dials), Universal Sync-Head (`A←V`/`V←A`) coupling sliders + Audio-RoPE micro-offsets, audio-stream `cProjCos` counterfactual reranking, and hidden upstream acoustic prefix conditioning.
3. **Audio Attribute Separation & Reference-Audio Timbre Control (`hypotheses/03_attribute_separation_and_ref_timbre.md`)**
   - Separating **background noise, room reverb, non-diegetic BGM, foley/SFX, and dialogue** directly inside H3's latent/hidden subspaces — not solely via prompt wording.
   - Decoupling **reference-audio exact acoustic clone** vs. **voice timbre influence only** (without bleeding reference cadence, room tone, or background noise) via block/head routing, voiced-frame pooling/shuffling, `32`-ch VAE / `B30` subspace projection, and Jacobian emotion-vs-identity probing.
4. **Audio Fine-Tuning & Cross-Model Grafting (`hypotheses/04_finetuning_and_cross_model.md`)**
   - Audio-only LoRA / post-hoc `DeTangle` video-null-space excision (`Xc = video`, `Xt = audio`), ATOS-style test-time-repair distillation, and minimal-block (`B00–04 + B25–34`) `V→A` cross-model foley/ADR grafting.
5. **Electroacoustic & Production Benchmark Trajectories (`benchmarks/`)**
   - Expanding beyond `audio_meter_v2.py` (`audiobox_aesthetics`, Praat HNR/F0, comb, stereo, clicks) into formal **loudspeaker & production audio engineering benches**: **IMD** (SMPTE 60 Hz + 7 kHz, 32 kHz-adapted CCIF 11 + 12 kHz, IEC 60268-5 / Klippel 32-tone Multitone), **THD / THD+N / high-order Rub & Buzz / GedLee $G_m$**, **Farina Exponential Sine Sweep (ESS)** & **CSD waterfall**, **40 Hz DAC/BigVGAN stride aliasing sidebands ($f_0 \pm 40n\text{ Hz}$)**, **ITU-R BS.1770-4 / EBU R128** LUFS & True Peak / ISP, **Zwicker Roughness & Sharpness**, **PEAQ (ITU-R BS.1387)**, **UTMOS/NISQA/DNSMOS/ViSQOL/FAD/CLAP**, and **stem-bleed / speaker-timbre disentanglement**.

---

## Repository Map

```text
h3-audio-explorations/
├── README.md                                  # This overview
├── AGENTS.md                                  # Research & measurement invariants (pre-AAC FLAC, -23 LUFS, SFX gate, /mnt/weights hygiene)
├── THANKS.md                                  # Attributions, open-source prior art & IEC/AES/ITU/Klippel standards
├── docs/
│   ├── EXPERIMENT_CATALOG.md                  # Chronological catalog of all 7 eras (2026-08-06 -> 2026-12-14) with verified tables
│   ├── ARCHITECTURE_AND_MECHANISMS.md         # MiniMax-H3 audio VAE (32kHz DAC+BigVGAN, 40Hz) & 50-block DiT internal map
│   ├── KNOWN_TRAPS_AND_AUDITS.md              # 17 hard-won traps & falsified dead ends (read before launching runs!)
│   └── EXTERNAL_REPOS_INTEGRATION.md          # Intake ledger & rubric for folding in external audio repos
├── hypotheses/
│   ├── README.md                              # Ranked priority scorecard & falsification protocol
│   ├── 01_turbo_audio_quality.md              # Low-step turbo quality recovery hypotheses (H1.1–H1.5)
│   ├── 02_audio_steering_and_control.md       # Basin dials, sync-head gain, cProjCos & hidden prefix (H2.1–H2.4)
│   ├── 03_attribute_separation_and_ref_timbre.md  # Noise/room/BGM separation & exact-match vs timbre-only ref audio (H3.1–H3.5)
│   └── 04_finetuning_and_cross_model.md       # Audio-only fine-tuning, DeTangle excision & B00–04/B25–34 V->A engine (H4.1–H4.3)
├── benchmarks/
│   ├── README.md                              # Gate 1 (synthetic) -> Gate 2 (real paired + ears) governance
│   ├── AUDIO_ENGINEERING_METRICS_ROADMAP.md   # Loudspeaker, broadcast, psychoacoustic & neural MOS metric specifications
│   ├── SYNTHETIC_VAE_AND_DIT_TEST_BENCH.md    # Direct stimulus test bench (SMPTE/CCIF/Multitone/ESS/Impulse) through H3 Audio VAE & DiT
│   └── BENCHMARK_TRAJECTORIES.md              # 6 structured benchmark tracks with strata, controls & pass/fail gates
├── code/
│   ├── README.md                              # Exact script/node guide & runtime environments
│   ├── meters/                                # audio_meter_v2.py, h3_av_metrics.py, driftmeter/, foley_onset_baseline.py, legacy/
│   ├── comfy_nodes/                           # h3_av_lab.py, h3_interleaved_sync.py, h3_mech_interventions.py
│   ├── mech_interp/                           # Sync-head atlas, interventions, FP4 K/V probe, Wave 2/8B X-rays
│   └── runners/                               # N=20 oracle, multi-rate, interleaved, v3 MFSR/clicks, spectral LoRAs
├── notes/                                     # Archived primary lab reports & skills (2026-08 through 2026-12-14)
└── results/                                   # Compact JSON/CSV telemetry (~2.8 MiB) + PROVENANCE_INDEX.json + HEAVY_MEDIA_MANIFEST.json
```

---

## Headline Verified Findings Already on Record

- **Calibrated `N=20` Native 720p Oracle (`2026-12-03`):** `Spark 20%` is a free `1.82×` Base-H3 speedup (statistically indistinguishable from Dense on all 5 metrics); `H3PostVideoAudioPass` cuts `pi-H3 2st` F0 wobble `-5.4 to -6.6c (p≤0.0003)` and un-collapses Pika's comb-ring (`-0.74, p=0.004`) and mono collapse (`-0.096, p=0.0001`).
- **Universal 50×56 A↔V Sync Heads (`2026-12-04`):** Cross-scene consensus `r=0.926` (`A←V`: `b18.h02, b28.h27, b32.h31, b36.h54, b23.h50, b11.h51`) and `r=0.880` (`V←A`: `b27.h01, b24.h29, b19.h33, b32.h16, b22.h22`).
- **Bimodal `V→A` Causality (`2026-12-14` `Exp D`):** Video tokens drive audio bimodally at **`B00–04 (0.315)`** and **`B25–34 (0.210/0.180)`**, dropping to **`0.014` in `B45–49`**.
- **Modality-Selective Turbo Collapse (`2026-12-10` `Exp 6`):** 8 H3 Turbo LoRAs collapse `B28–49` to `99.8%` Rank-1 and lock onto AdaLN in strict order **`video (0.45–0.54) > text (0.33–0.42) > audio (0.21–0.29)`**.
- **32×32 Real-Time Audio Lab (`2026-08-09` & `09-06`):** `0.70 s` (4-step turbo, `7.4×` RT) / `2.49 s` (25-step base, `2.1×` RT) for `5.17 s` stereo; #1 lowest high-WER failure rate (`4` rows `>0.25`) and #1 self-consistency (`0.957` ECAPA) in Village Zero TTS Bakeoff.
- **Audio Protection Invariant:** Disabling audio protection under sparse/quantized attention (`SLA prot_aud=F`, `Sol sinks=OFF`, `kvfp4s` without `exact_av_rows`) consistently collapses stereo and spikes harshness/comb-ringing.
