# Forward Hypotheses & Exploration Ledger (`hypotheses/`)

All active, **untested** research hypotheses organized across eight modular tracks (`H1.1`–`H4.3` from our internal synthesis + `H11`–`H58` integrating 2026 papers, H3 community repos, sampler/interference findings, and factorized codec teachers cataloged in [`../research/SOURCE_INDEX.md`](../research/SOURCE_INDEX.md) + `H59`–`H66` emergent graph syntheses from [`../research/graph/GRAPH_REPORT.md`](../research/graph/GRAPH_REPORT.md)).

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
| [`07_interference_clocks_and_factorization_codecs.md`](07_interference_clocks_and_factorization_codecs.md) | Sampler clock parity, `AcademiaSD` interference, 4-axis masking, `MSRCodec`/`Point-and-Play`/`Plug-and-Steer` & corruption counterfactuals | `H41`–`H58` (`DeTangle` Audio LoRA Excision & Orthogonal Gradients, Dual-Clock Sampler Parity, 4-Axis Sampler Contract, Disentangled Acoustic RefMods, `MSRCodec` Probes, `Point-and-Play` Query Ref, `T8` Acoustic Bridge, Synthetic Corruption Training + `Shimmer` Bounded Dials, `StripeAttn` Asymmetric Precision, `SonicMaster` Teacher, `Plug-and-Steer` Matrix, M/S Stereo Atlas, `SpectraMend` TF Infill, `PhysWave` 4D, Issue `#95` Leakage Gate) |
| [`08_emergent_graph_syntheses.md`](08_emergent_graph_syntheses.md) | Emergent graph paradox breakthroughs & compounding audio quality stack (`research/synthesis/QUALITY_GRAPH_AND_EMERGENT_SYNTHESIS.md`) | `H59`–`H66` (`L↔R` Stereo Head Atlas & Side Unclamp, Two-Phase Anchor→Finish, 3-Tier Exact-LSE Residual Cache `<0.3 s/step`, Per-`40 Hz`-Frame Harmonicity Gate, Closed-Loop `cProjCos→ClauseVolume`, `+50 ms` Pre-Roll Edge Trim & `40 Hz` De-Click + `H64b` BigVGAN, Reverse `DeTangle` Audio-Excised Turbo LoRA `+0.0 s`, Compounding Quality Stack) |

---

## Recommended Execution Order (Stage-0 Parity & Ceilings Before Any Training!)

0. **`H43` + `H17` + `H64a` — Stage-0 Dual-Clock Sampler Parity, Zero-DiT Audio-VAE Ceiling & `+50 ms` Edge-Step Trim (`<1 GPU-hr` total):**
   - **`H43`:** Compare Official reference vs. ComfyUI audio-carry vs. `LegacySampling` vs. `ShiftClockSampler` step-by-step latents so we **eliminate avoidable numerical integration bugs before training anything**!
   - **`H17` + `H64a`:** Run `S1–S10` (THD, SMPTE, 32k-CCIF, 32-tone Multitone, Farina ESS, Dirac, L/R crosstalk + `MOSS-Audio-Tokenizer-Eval` & `zimtohrli`) straight through H3 `DAC + BigVGAN` Audio VAE (`FP32` vs `BF16`) and test `+2` pre-roll frame trim against the `t ≈ 20 ms` edge step.
1. **`H35` + `H13` + `H65` + `H59` + `H25` — Artifact-Onset Map & `+0.0 s` Zero-Hook Quality Floor (~2 GPU-hr):** Pinpoint exact `σ_a` artifact onset (`H35`), derive shortest-path schedules (`H13`), compile Reverse `DeTangle` Audio-Excised Turbo LoRAs (`video=1.0, audio=α`, `H65`), map `L↔R` Stereo Heads + Side unclamp (`H59`), and cross-validate the 4 shared `A←V` & `B23.H50` hub heads (`H25`).
2. **First 8-Arm Audio Repair Bakeoff + `H61`/`H60` 3-Tier Residual Cache Prototype (`H26`, `H27`, `H1.2`, `H61`, `H60`):** Benchmark Raw Turbo (`A`) through Cached Multi-Take (`H`), then validate the 3-tier `<0.3 s/step` / `<500 MB` Exact-LSE residual cache (`H61`) unlocking Two-Phase Clean-Video Finish (`H60`) and latent-pruned Best-of-`N` (`H26+H38`).
3. **`H15` + `H46` + `H49` + `H3.5` + `H3.3` + `H63` — DSP Factorization Lab, `MSRCodec` Probes, Synthetic Corruption Pairs & Ref Disentanglement (`32×32`, ~2 GPU-hr):** Close `H3.5` (Jacobian emotion-vs-identity), test voiced-only/shuffled `ref_audio` (`H3.3`) + `H57` leakage gate + `H63` `cProjCos → ClauseVolume` auto-balancer, and compile bounded `<500 KB` `DeTangle` dials (`H50`) & 4-slot RefMods (`H45`).
4. **`H37` + `H44` + `H11` — Unified Exact-LSE Attention Partition Engine & 4-Axis Sampler (`Soundwich` + `Alex240z` + `fblissjr` + `xmarre` + `StripeAttn` `H51`):** Single composable engine with independent `(σ_solve, σ_cond, M_update, M_context)` and asymmetric audio attention precision.
5. **`H41`/`H42` + `H12`/`H16` + `H62` + `H66` — `AcademiaSD` Interference Cure & Per-Frame Gated 2D Specialist Guides:** Beat video anchors via post-hoc `DeTangle` (`H41`) + online video-orthogonal gradients (`H42`), train `MosaicAudio` 2D `(σ_v, σ_a)` specialist guides (`H12`/`H16`) protected by per-`40 Hz`-frame harmonicity gating (`H62`), and run cumulative leave-one-out verification (`H66`).

---

## Promotion Protocol

1. **Triage pure-audio hypotheses at `32×32`** (`0.7 s` turbo / `2.5 s` base per 5s clip), then verify on **native 720p `1280×704`** for A/V sync & video drift.
2. **Pass the PRISM-inspired 4-Stratum Gate (`N ≥ 20`)**: Dialogue, Singing, Music, Broadband/Transient SFX (stratified visible vs. off-screen vs. mixed) — never average away an SFX regression.
3. **Always pair objective meters with human listening checks** (`mpv` A/B or blind pack) and exact `N` / seed / `p`-values.
