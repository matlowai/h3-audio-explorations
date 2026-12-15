# Four-Axis H3 Sampler, Asymmetric Attention Precision & Deliberate Acoustic Corruption Training

Synthesizes the deepest cross-cutting engineering lessons from our second external mining pass (`AcademiaSD`, `ShiftClockSampler`, `LegacySampling`, `Flow-Aligned-Regenerate`, `StripeAttn`/`Sol³`, `MSRCodec`, `Point-and-Play`, `DAIEN-TTS`, `Plug-and-Steer`, `Shimmer`, `SonicMaster`, `SpectraMend`, `MOSS-Audio-Tokenizer-Eval`, `zimtohrli`).

---

## 1. Stage-0 Gate: Sampler Parity Before Training Any Repair Adapter (`H43`)

Two independent community findings warn that **part of "Turbo audio degradation" may be sampler integration error rather than pure distillation loss**:
- **[cicalooo/ComfyUI-ShiftClockSampler](https://github.com/cicalooo/ComfyUI-ShiftClockSampler):** Explicitly integrates video and audio on their respective rectified-flow schedules (`Euler` + multistep + native bypass) rather than relying on ComfyUI's audio-carry compatibility wrapper.
- **[starsFriday/ComfyUI-MiniMax-H3-LegacySampling](https://github.com/starsFriday/ComfyUI-MiniMax-H3-LegacySampling):** Reports an audible regression upgrading ComfyUI `v0.30.0 → v0.31.0` (all else equal) where restoring legacy audio schedule conversion improved 4-step Turbo audio *(author-reported; not yet verified on current ComfyUI)*.

### Mandatory 4-Way Parity Probe (`H43`, Run Before Training `H3MiniAudioGuide`!)
Record exact step-by-step audio latents `z_a(s)` and decoded `32 kHz` lossless FLACs on matched seeds/prompts across:
1. **Official MiniMax-H3 reference inference implementation** (`musubi-tuner` / official math reference),
2. **Current ComfyUI native `ModelSamplingAV` audio carry**,
3. **Legacy derivative scaling (`ComfyUI-MiniMax-H3-LegacySampling` formula)**,
4. **Explicit independent dual-clock integration (`ComfyUI-ShiftClockSampler`)**.

Score with `audio_meter_v2` + `H35` step-by-step `x0_pred` onset plots + `T2` synthetic bench. Never train an adapter to compensate for an avoidable numerical ODE bug!

---

## 2. The Four-Axis Decoupled H3 Sampler Contract (`H44`)

Combining our `Exp 84` binary-mask discovery (`denoise_mask_function` paints golden runes), `Alex240z/H3-ImageSigmaFix` (conditioning vs. solver sigma), `MATLOWAI K=3` TrueClock, and **[xmarre/MiniMax-H3-Flow-Aligned-Regenerate](https://github.com/xmarre/MiniMax-H3-Flow-Aligned-Regenerate)** (separating a `16`-tick / `400 ms` fractional numerical overlap mask from the binary semantic mask passed into H3's timestep/AdaLN conditioning), our next-generation H3 sampler must represent **four distinct per-modality quantities independently**:

| Axis | Name | Type | Physical Meaning |
|---:|---|---|---|
| **1** | **Integration Sigma (`σ_solve`)** | Per-modality float `(σ_v, σ_a)` | Actual step size by which the ODE/SDE solver advances the video and audio latents. |
| **2** | **Conditioning Sigma (`σ_cond`)** | Per-modality float `(σ_v_adaln, σ_a_adaln)` | Noise level communicated to H3's 3-modality AdaLN (`H3-ImageSigmaFix` / `H29`). |
| **3** | **Update Mask (`M_update`)** | Continuous `[0, 1]` NestedTensor | Which latent frames/tokens (and how smoothly across feather/overlap boundaries) the numerical solver is allowed to modify. |
| **4** | **Context Mask (`M_context`)** | Strictly Binary `{0, 1}` NestedTensor | Which tokens H3's internal `denoise_mask_conds` treats as clean established conditioning (`t = 0.999`) vs. newly generated semantic content — **eliminating both `Exp 84` golden runes AND long-form boundary gibberish/dialogue repetition (`H58`)!** |

---

## 3. Catastrophic Interference Benchmark: `AcademiaSD` Failure → `DeTangle` Surgery vs. Orthogonal Gradients (`H41`–`H42`)

**[AcademiaSD/AcademiaSD_LoRAlab-MiniMax-H3](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-MiniMax-H3)** independently documented the exact shared-stream interference problem our `DeTangle` track targets:
- Training an audio-only voice LoRA on 69 recordings improved vocal spectral distance (`0.412` @ 600 steps `r8` → `0.343` @ 1,000 steps `r8`), **but destroyed video generation and prompt adherence**. Adding `30` diverse video anchors (`1,000` steps `r16`) reached `0.240` while retaining video (note rank also changed, so anchor effect isn't isolated).
- Independently, `Fizgig` reported its strongest audio training zone is **blocks `34–49`** (aligning closely with our `pi-H3` audio CKA cliff `B36–49`!) paired with Ostris's training adapter.

### Controlled 6-Arm Interference & Excision Matrix (`H41` & `H42`, Fixed Rank & Budget!)
| Arm | Strategy | Research Question Tested |
|---:|---|---|
| **1** | Full-50-block Audio-Only LoRA | Reproduces catastrophic video collapse cleanly at fixed rank. |
| **2** | Audio + Diverse Video Anchors (`AcademiaSD` baseline) | Quantifies anchor-data cost vs. protection ceiling. |
| **3** | Audio-Only Late-Block LoRA (`B34–49` / `Fizgig` zone) | How much video drift vanishes by depth restriction alone? |
| **4** | Audio-Only Modality-Dedicated Layers (`audio_patch_proj`, `FinalLayer` audio head, AdaLN `row 2`) | Pure zero-shared-weight ceiling (zero video drift by construction!). |
| **5** | **Post-Training `DeTangle` A-Side Excision (`H41`)** | Refit shared-weight `A` orthogonal to $G_{\text{vid+txt}}$ after unconstrained audio immersion. |
| **6** | **Online Video-Orthogonal Gradient Projection (`H42`)** | Project shared-weight audio gradients orthogonal to precomputed video covariance $G_{\text{vid}}$ *during* training — testing whether zero video anchor data is needed! |

---

## 4. Asymmetric Audio Attention Precision Policy (`H51`)

Informed by **[StripeAttn (`arXiv:2612.12344`)](https://arxiv.org/abs/2612.12344)** (explicitly evaluated on MiniMax-H3), **[Sol³](https://github.com/FofGofx/sol3)**, **[Prism](https://github.com/Tencent-Hunyuan/Prism)**, **[Veda](https://github.com/veda-sparse/Veda-on-ComfyUI)**, **[keboqi/minimax-h3](https://github.com/keboqi/minimax-h3)**, our `kvfp4s` `exact_av_rows` fix, and our cross-validated `MatlowAI ∩ fblissjr` head atlas:

| Attention Pathway | Token Share (720p) | Candidate Precision / Sparsity Treatment |
| :--- | ---: | :--- |
| **`Video → Video`** | `~95%` | Aggressive sparsity (`StripeAttn` / `Spark 10–20%` / `Sol³`) + `FP4`/`INT8` quantization. |
| **`Video → Audio` (`A←V`)** | `~2.4%` | **Exact attention** (especially hub heads `B18.H02, B23.H50, B28.H27, B36.H54` & `B00–04 / B25–34`). |
| **`Audio → Video` (`V←A`)** | `~2.4%` | **Exact attention on causal articulation heads** (`B22.H22, B32.H16, B23.H50, B27.H01, B24.H29`); adaptive compression elsewhere. |
| **`Audio → Audio`** | `<0.1%` | **Full BF16/FP32 precision**, always dense. |
| **`Ref Audio → Audio`** | `<0.2%` | **Full BF16/FP32 precision**, routed via Exact-LSE Partition Engine (`H37`). |

---

## 5. Deliberate Synthetic Acoustic Corruption Counterfactual Training (`H49`)

Rather than relying solely on slow paired `(Base 25st, Turbo)` 720p rollouts to train repair `Dials` and `H3MiniAudioGuide` specialists (`H16`), construct **thousands of perfectly paired `(Clean Target, Corrupted Counterfactual)` audio latents directly in DSP**:

1. **Source Pool:** Clean `32 kHz` lossless stereo speech, singing, acoustic music, foley, and ambience.
2. **Calibrated Defect Generators** (informed by **[henricksmedia/shimmer](https://github.com/henricksmedia/shimmer)** + our electroacoustic bench):
   - Comb filtering (0.5–8 ms metallic delays), F0 formant/pitch wobble, stereo mono collapse & phase inversion, `H2–H10` harmonic distortion & SMPTE/CCIF IMD, transient smearing (phase vocoder blur), HF metallic shimmer & narrowband whistles, `1.5–4 kHz` band limitation, unwanted room reverb leakage, and `40 Hz` stride clicks.
3. **Paired H3 Activation Atlas (`Depth × σ × Modality × Defect`):** Encode `(z_clean, z_corrupt)` via H3 `AudioVAE` (zero slow generation!), probe all 50 H3 blocks across `σ_a`, and extract:
   - **Training-free Artifact-Specific Repair Dials (`H50`)** bounded by a psychoacoustic *"clean-signal removal limit"* (so repair never strips legitimate audio on already-clean clips!), and
   - **Specialist `H3MiniAudioGuide` residuals** (subsequently fine-tuned/validated on **real** `pi-H3` / `Pika` / `AnyFlow2` failure trajectories so synthetic-to-real distribution shift is explicitly closed!).
