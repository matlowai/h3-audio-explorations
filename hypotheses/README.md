# Forward Hypotheses & Exploration Ledger (`hypotheses/`)

All active, **untested** research hypotheses organized across six modular tracks (`H1.1`–`H4.3` from our internal synthesis + `H11`–`H40` integrating 2026 external papers and H3 community repos cataloged in [`../research/SOURCE_INDEX.md`](../research/SOURCE_INDEX.md)).

Every hypothesis states its **grounding**, **exact mechanism**, **rough cost**, and **falsifier** (mandatory 4-stratum PRISM/SFX gate + video-drift check).

---

## Folder Index

| File | Scope | Hypotheses Covered |
| :--- | :--- | :--- |
| [`01_turbo_audio_quality.md`](01_turbo_audio_quality.md) | Low-step turbo audio quality & speed recovery | `H1.1`–`H1.5` (`H3MiniAudioGuide`, Cached Multi-Rate + Modality-Split LiteCa, Dual-Shift/`M_audio`, `<500 KB` `DeTangle` Redirector, Binary `0/1` Infill) |
| [`02_audio_steering_and_control.md`](02_audio_steering_and_control.md) | Direct continuous acoustic dials, sync heads & `cProjCos` | `H2.1`–`H2.4` (2D-Depth H3 Audio Basins, Sync-Head Gain + Audio-RoPE Offset, Audio `cProjCos` + Reverse Q-Former, Hidden Prefix) |
| [`03_attribute_separation_and_ref_timbre.md`](03_attribute_separation_and_ref_timbre.md) | Noise/room/BGM/SFX separation & Exact-Match vs. Timbre-Only ref audio | `H3.1`–`H3.5` (Subspace separation, Block/Head ref routing, Voiced-only/shuffled `ref_audio`, Whitened-SVD timbre projection, Jacobian emotion test) |
| [`04_finetuning_and_cross_model.md`](04_finetuning_and_cross_model.md) | Audio-only fine-tuning, distillation & cross-model `V→A` | `H4.1`–`H4.3` (Audio LoRA + `DeTangle` video excision, ATOS / Audio Secant LoRA, Minimal-Block `B00–04 + B25–34` `V→A` engine) |
| [`05_multistem_editing_and_closed_loop.md`](05_multistem_editing_and_closed_loop.md) | 2026 literature synthesis: Multi-stem, 2D `(σ_v, σ_a)`, Specialist Guides, Closed-Loop Dials & FlowEdit | `H11`–`H24` (`Soundwich`+`AVCache`, `UniAVC` 2D Guide, Shortest-Path Schedules, Closed-Loop Latent Probes, DSP Factorization Lab, `MosaicAudio` Specialists, VAE Ceiling, `NAVA` Per-Character Routing, `SepGen` Stems, `AV-FlowEdit`/`EchoEdit`, `EchoCache`, Latent QA Probe, Jacobian Atlas, Probe-to-LoRA) |
| [`06_attention_partition_and_community_synergies.md`](06_attention_partition_and_community_synergies.md) | Exact-LSE Attention Partition Engine & H3 community repo synergies | `H25`–`H40` (Fred vs MatlowAI Sync-Head Cross-Val, Multi-Take + `AudioRefine` Cache, Selective Visual Compression, `SpectralHybridSampler` + Decoder Jacobian, `SigmaFix`, `Swift` Audio Veto, `AudioRefRouter` Release, `ClauseVolume`, `SoundCues` Motion Clock, Rolling Voice Memory, `Brioch` Step-by-Step Artifact Map, `H37` Unified Engine, Best-of-`N` Auto-Judge, Multi-Take Stems) |

---

## Recommended Execution Order (Fastest Signal & Strongest Baselines First)

1. **`H17` — Zero-DiT H3 Audio-VAE Electroacoustic Ceiling (`<30 min` GPU):** Run `S1–S10` (THD, SMPTE, 32k-CCIF, 32-tone Multitone, Farina ESS, Dirac, L/R crosstalk) through `DAC + BigVGAN` (`FP32` vs `BF16`) to separate codec limits from DiT/Turbo limits (`benchmarks/SYNTHETIC_VAE_AND_DIT_TEST_BENCH.md`).
2. **`H35` + `H1.3` + `H25` — Step-by-Step Artifact-Onset Map, Zero-Training Schedule/Unclamp & Fred↔MatlowAI Sync-Head Cross-Validation (~1 GPU-hr):** Pinpoint exact sigma where turbo audio breaks, test zero-cost `Dual-Shift`/`M_audio`, and verify the 4 shared `A←V` (`B18.H02, B23.H50, B28.H27, B36.H54`) & 2–3 `V←A` (`B22.H22, B32.H16, B23.H50`) heads (`research/synthesis/SYNC_HEAD_CROSS_VALIDATION.md`).
3. **First 8-Arm Audio Repair Baseline Bakeoff (`H26`, `H27`, `H1.2`, `benchmarks/BENCHMARK_TRAJECTORIES.md`):** Locked seed/video comparison across Raw Turbo (`A`), `PostVideoAudioPass` (`B`), `AudioRefine` uncached/cached (`C`/`D`), `xyzDist` half/quarter-res + pixel/ROI controls (`E`/`F`), `Alex240z` 4-take (`G`), and Multi-Take + Frozen Cache (`H`).
4. **`H15` + `H3.5` + `H3.3` — DSP Acoustic Factorization Lab & Reference-Timbre Disentanglement (`32×32`, ~1.5 GPU-hr):** Close the Jacobian emotion-vs-identity question (`H3.5`), test voiced-only/shuffled `ref_audio` (`H3.3`), and run the 10-factor DSP contrastive sweep (`research/synthesis/ACOUSTIC_FACTORIZATION_LAB.md`) to build orthogonal `<500 KB` `DeTangle` acoustic dials (`H2.1`/`H3.1`/`H3.4`).
5. **`H37` + `H11` — Unified Exact-LSE Attention Partition Engine & `Soundwich` H3 Mining:** Merge `Alex240z` LSE split-attention + `fblissjr` `ClauseVolume`/`AudioRefRouter` + `Soundwich` multi-stem carriers + `AVCache`/`Exp D` block-selective refresh.
6. **`H13` + `H12` + `H16` + `H4.1` — Shortest-Path Audio Schedules & Specialist 2D `(σ_v, σ_a)` `H3MiniAudioGuide`s:** Optimize audio sigma paths from teacher error, then train `MosaicAudio`-style specialist guides + `DeTangle` video-null-space audio LoRAs.

---

## Promotion Protocol

1. **Triage pure-audio hypotheses at `32×32`** (`0.7 s` turbo / `2.5 s` base per 5s clip), then verify on **native 720p `1280×704`** for A/V sync & video drift.
2. **Pass the PRISM-inspired 4-Stratum Gate (`N ≥ 20`)**: Dialogue, Singing, Music, Broadband/Transient SFX (stratified visible vs. off-screen vs. mixed) — never average away an SFX regression.
3. **Always pair objective meters with human listening checks** (`mpv` A/B or blind pack) and exact `N` / seed / `p`-values.
