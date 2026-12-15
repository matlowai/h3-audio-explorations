# Benchmarks & Electroacoustic Metering (`benchmarks/`)

> **Guiding Doctrine (from `h3-voice-lab` & the Dec 2, 2026 Audit):** *"A metric that has never been checked against ears and synthetic perturbations is a hypothesis, not an instrument."*

This folder defines how we expand beyond `code/meters/audio_meter_v2.py` into a rigorous **audio-engineering, loudspeaker-distortion, psychoacoustic, and disentanglement benchmark suite** for MiniMax-H3.

---

## Three-Gate Calibration Standard

Every new metric or benchmark trajectory added to `h3-audio-explorations` must pass three gates before driving research decisions:

1. **Gate 1 — Synthetic Perturbation Verification (Unit Tests):**
   - Inject calibrated ground-truth distortions (exact THD%, SMPTE/CCIF IMD, 40 Hz AM/FM modulation, pink noise SNR, RT60 convolution reverb, comb delay, mono collapse, LPF rolloff, soft/hard clipping, sample clicks, phase inversion, pitch jitter) into clean `32 kHz` stereo stems and confirm the metric responds monotonically with zero false-positive cross-talk.
2. **Gate 2 — Paired Real-Model + Ear Calibration (`N ≥ 20`):**
   - Score paired multi-seed renders (`Base 25st` vs `Pika 6st` vs `AnyFlow2 4st` vs `pi-H3 2st`) on **pre-AAC lossless `32 kHz` FLAC/WAV normalized to `-23 LUFS`**, check Spearman/Wilcoxon separation, and **audit outliers by ear** (`mpv` A/B or blind listening pack).
3. **Gate 3 — Multi-Stratum Preservation & Video-Drift Gate:**
   - Every candidate must report **all 4 acoustic strata** (Dialogue, Singing, Polyphonic Music, Broadband/Transient SFX) + **video preservation** (`Vid PSNR/SSIM`, `DINO` drift, `Sync0`). Never report only the best stratum.

---

## Folder Index

- [`AUDIO_ENGINEERING_METRICS_ROADMAP.md`](AUDIO_ENGINEERING_METRICS_ROADMAP.md) — Complete specification of **6 audio-engineering metric families** (IMD, THD/Rub-&-Buzz/GedLee, Farina ESS/CSD/MTF, ITU-R BS.1770/EBU R128/True-Peak/PSR, Stereo/Phase/Crosstalk, Zwicker Psychoacoustics/PEAQ, and Neural MOS/Disentanglement), adapted for MiniMax-H3's **`32 kHz` (`16 kHz` Nyquist) / `40 Hz` latent stride**.
- [`SYNTHETIC_VAE_AND_DIT_TEST_BENCH.md`](SYNTHETIC_VAE_AND_DIT_TEST_BENCH.md) — The **Electroacoustic Codec Ceiling & DiT Bench**: running standard loudspeaker/amplifier test stimuli (SMPTE, 32k-CCIF, 32-tone Multitone, Farina ESS, Dirac impulses, L/R crosstalk) directly through H3's `DAC + BigVGAN` Audio VAE (zero-DiT ceiling) and through H3 DiT passes.
- [`BENCHMARK_TRAJECTORIES.md`](BENCHMARK_TRAJECTORIES.md) — **6 concrete benchmark trajectories** spanning Turbo Quality, Electroacoustic Distortion, Attribute Separation, Reference-Audio Exact-Match vs. Timbre-Influence, Bidirectional A/V Sync, and Continuous Steering Monotonicity.
