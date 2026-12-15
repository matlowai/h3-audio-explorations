# Track 5 Hypotheses — Multi-Stem Generation, Closed-Loop Dials, Specialist Repair & Difference-Flow Editing (`H11`–`H24`)

These hypotheses fold high-leverage 2026 audio-video diffusion papers (`research/SOURCE_INDEX.md`) directly into our existing `DeTangle`, `Dials`, `KVDeck`, and `h3-platos-key` machinery. All entries are **proposed, untested H3 experiments**.

---

## `H11` — `Soundwich` Multi-Stem Generation + `AVCache` Cross-Modal Residual Caching
* **Sources:** [Soundwich (`arXiv:2610.00691`, MiniMax-H3 impl)](https://github.com/CodyNing/Soundwich/tree/main/minimax-h3) · [AVCache (`arXiv:2612.11383`)](https://arxiv.org/abs/2612.11383)
* **Mechanism:** `Soundwich` already runs native training-free multi-stem generation on MiniMax-H3 (1 shared video row + `N` source rows + sound/quiet activation carriers + SAM 3 entity routing), **but** requires many evaluations and H200-class compute. Combine `Soundwich`'s multi-row stem architecture with **AVCache-style `V→A` residual caching** (guided by our `Exp D` `B00–04` / `B25–34` windows) and test replacing/augmenting raw activation carriers with our **contrastive `Dials` / `DeTangle` directions** (quiet carrier → selective noise/music suppressor!).
* **Effort / Priority:** Medium · Very High.
* **Falsifier:** Run 3-stem generation (Dialogue + Foley + Ambience) on a single 96 GiB Blackwell GPU in `<2×` single-stem wall time while maintaining stem isolation (`Demucs` / `sepaudio` gain-preserving null test) and intact `Sync0`.

## `H12` — Two-Dimensional `(σ_v, σ_a)`-Conditioned `H3MiniAudioGuide` *(Upgrades `H1.1`)*
* **Sources:** [UniAVC (`arXiv:2610.24791`)](https://arxiv.org/abs/2610.24791) · `DeTangle Exp 68` (`H3MiniJerkGuide v2`)
* **Why:** Extra audio substeps push MiniMax-H3 into **off-diagonal `(σ_v, σ_a)` combinations** poorly represented during joint training — causing artifacts even when ODE integration is numerically finer.
* **Mechanism:** Train `H3MiniAudioGuide` (`~2–4 MiB` Bottleneck-64 on audio tokens) across the **full 2D `(σ_v, σ_a)` plane** (shared schedule, shifted schedule, audio substeps at frozen intermediate `σ_v`, and locked-video `σ_v = 0` repair) instead of only diagonal step pairs.
* **Effort / Priority:** Medium · Very High.
* **Falsifier:** Must outperform a 1D diagonal-only `H3MiniAudioGuide` specifically during interleaved multi-rate audio substeps (`H1.2`) and `σ_v = 0` post-video repair across all 4 strata.

## `H13` — Teacher-Error Graph-Optimized Audio Sampling Schedules *(Upgrades `H1.3`)*
* **Source:** [Distill Locally, Schedule Globally (`arXiv:2609.36324`)](https://arxiv.org/abs/2609.36324)
* **Mechanism:** Instead of guessing a fixed `Dual-Shift Tail`, record Base-25st teacher audio velocity trajectories across our 4 strata (`Dialogue`, `Singing`, `Music`, `Broadband SFX`), build a directed graph where edge cost `c(σ_i → σ_j)` is the measured audio integration error of jumping `σ_i → σ_j`, and solve **exact shortest path** for `N ∈ {2, 3, 4, 5, 6, 8}` audio evaluations — per stratum!
* **Effort / Priority:** Low (~30–60 min GPU) · Very High.
* **Falsifier:** Shortest-path schedule at identical NFE (`+0.0 s` runtime!) must beat stock `shift_audio = 3.0` AND hand-tuned `Dual-Shift Tail` on `N=20` `audio_meter_v2` + electroacoustic `MTDR`.

## `H14` & `H24` — Closed-Loop Acoustic Dials (`H14`) & Probe-to-LoRA Compilation (`H24`)
* **Source:** [Pitch-Class Steering via Latent-Space Probes (`arXiv:2609.04516`)](https://arxiv.org/abs/2609.04516)
* **Mechanism:**
  - **`H14` (Closed-Loop Dials):** Train tiny `~100k`-param convolutional probes directly on H3's `32`-ch `40 Hz` audio latents (or `B30–35` hidden states) predicting live measurable acoustic properties (**F0 contour, loudness `LUFS`, spectral tilt, stereo width `StCorr`, reverberation `DRR`, speaker `ECAPA` similarity**). Compare live estimate against the user's target value and steer only the residual error — making Dials behave like calibrated audio-engineering knobs instead of blind open-loop strengths!
  - **`H24` (Probe-to-LoRA Compilation):** Distill probe steering gradients over a calibration set into inexpensive zero-hook corrective LoRA residuals (`DeTangle`) so production inference needs **zero backprop**.
* **Effort / Priority:** Medium (`H14`) / High (`H24`).
* **Falsifier:** On locked-seed target sweeps (e.g. target `LUFS = -20 vs -14`, target `StCorr = 0.95 vs 0.65`, target spectral tilt), closed-loop error `|measured − target|` must cut open-loop Dial error by `≥ 50%` without hurting `AB_PQ`.

## `H15` — DSP-Generated Contrastive `DeTangle` Training Pairs *(Acoustic Factorization Lab)*
* **Source:** [Where Does Timbre Hide? (`arXiv:2610.29150`)](https://arxiv.org/abs/2610.29150) · Full protocol in [`../research/synthesis/ACOUSTIC_FACTORIZATION_LAB.md`](../research/synthesis/ACOUSTIC_FACTORIZATION_LAB.md).
* **Mechanism:** Construct single-factor DSP pairs on identical clean studio recordings (brightness tilt, RIR room size, DRR distance, M/S width, WORLD vocal-tract formant warp vs F0/tempo delivery, additive noise, dynamics compression, distortion, binaural HRTF), probe H3 blocks `B00–49`, and compile orthogonal `<500 KB` `DeTangle` sliders.
* **Effort / Priority:** Low–Medium · Very High.
* **Falsifier:** 10 × 10 cross-talk matrix on held-out speakers (`|ρ| ≥ 0.85` diagonal, `< 15%` off-diagonal bleed).

## `H16` — `MosaicAudio` Specialist On-Policy Repair Guides + `DeTangle` Isolation *(Solves `BaseTail46` Conflict!)*
* **Source:** [MosaicAudio (EMNLP 2026)](https://aclanthology.org/2026.emnlp-main.1013/)
* **Why:** Our Dec 5 SFX gate proved one global harmonic fix (`BaseTail46`) wrecked broadband SFX (`action_blade_rain` `PQ 6.68 → 5.17`).
* **Mechanism:** Replace a single monolithic `H3MiniAudioGuide` with **6 tiny specialist guides** trained on-policy along Turbo trajectories (**Harmonic**, **Transient**, **Speech**, **Spatial**, **Broadband SFX**, **Sync**), isolated via `DeTangle` null-space projection and routed conditionally by block/sigma or a lightweight latent classifier (`H22`).
* **Effort / Priority:** Medium–High · High.
* **Falsifier:** Must strictly dominate both raw Turbo AND a single unified `H3MiniAudioGuide` on *all four* strata simultaneously (zero negative tradeoff on `action_blade_rain`).

## `H17` — Zero-DiT H3 Audio-VAE Electroacoustic Distortion Characterization
* **Sources:** [Addressing Tonal Weaknesses in Neural Audio Codecs (Nature 2026)](https://www.nature.com/articles/s41598-026-66022-1) · [UNITE-AUDIO (`arXiv:2609.28206`)](https://arxiv.org/abs/2609.28206) · Full spec in [`../benchmarks/SYNTHETIC_VAE_AND_DIT_TEST_BENCH.md`](../benchmarks/SYNTHETIC_VAE_AND_DIT_TEST_BENCH.md).
* **Mechanism:** Run `S1–S10` (sines, SMPTE, 32k-CCIF, 32-tone Multitone, Farina ESS, Dirac impulses, L/R crosstalk, MTF, digital silence) through H3's `DAC + BigVGAN` Audio VAE (`FP32` vs `BF16`, zero DiT!) to measure the exact **codec ceiling** before spending GPU hours trying to fix VAE limits inside the DiT.
* **Effort / Priority:** Low (`<30 min` total!) · **#1 Immediate First Experiment**.

## `H18` — Per-Character Acoustic Identity Routing (`NAVA` + `Soundwich` + Sync Heads)
* **Sources:** [NAVA (`arXiv:2605.30073`)](https://arxiv.org/abs/2605.30073) · [ControlFoley (`arXiv:2604.15086`)](https://arxiv.org/abs/2604.15086) · [Soundwich (`arXiv:2610.00691`)](https://arxiv.org/abs/2610.00691)
* **Mechanism:** Bind separate `ref_audio` voice identities (`ref_audio_0..2`) to specific character dialogue spans and SAM-3 visual masks via our LSE Attention Partition Engine (`H37`), preventing global cross-bleed in multi-speaker scenes.
* **Effort / Priority:** Medium · High.
* **Falsifier:** 2-speaker alternating dialogue test: Speaker A `ECAPA` vs Ref A `≥ 0.75` and vs Ref B `≤ 0.30` (and vice versa) with zero voice swap.

## `H19` — `SepGen`-Style Estimated-Clean Audio Stem Extraction Inside H3
* **Source:** [SepGen (`arXiv:2610.11361`, GitHub)](https://github.com/AviadDahan/SepGen)
* **Mechanism:** Train a lightweight auxiliary audio branch that reads H3's evolving mixed audio hidden state and predicts source-specific residuals (Dialogue / Foley / Music / Ambience), switching from noisy-mix conditioning to **estimated-clean mix (`x0_pred`)** once `σ_a` crosses a reliability threshold — giving native pre-mix stem access (also key for future 4D spatialized audio!).
* **Effort / Priority:** High · High (longer-term).

## `H20` — Spectrally Selective Difference-Flow Surgical Audio Editing (`AV-FlowEdit` / `EchoEdit`)
* **Sources:** [AV-FlowEdit (`arXiv:2610.13072`)](https://arxiv.org/abs/2610.13072) · [AudEdit / EchoEdit (`arXiv:2606.15149`)](https://arxiv.org/abs/2606.15149)
* **Mechanism:** Instead of destructively re-noising and regenerating an audio span (`H1.5`), compute the exact conditional velocity difference directly on the existing audio trajectory:
  $$d_a = v_a(z_\sigma, c_{\text{target}}) - v_a(z_\sigma, c_{\text{source}})$$
  gated by an event-activity, frequency-band, or diffusion-stage mask (unifying directly with our `cProjCos` conditional velocity difference!). Edit room reverb, swap one SFX, or change vocal delivery while preserving everything else untouched.
* **Effort / Priority:** Medium · High.
* **Falsifier:** Swap one attribute (e.g. dry room → hall, or glass crash → metal clang) while verifying untouched dialogue spans preserve `SI-SDR ≥ 18 dB` and `WER` unchanged.

## `H21`, `H22` & `H23` — Diagnostic & Adaptive Infrastructure
* **`H21` (Audio-Event-Triggered Video Cache Refresh — [EchoCache `arXiv:2608.02474`](https://arxiv.org/abs/2608.02474)):** Monitor 40 Hz audio transient energy flux during cached video generation and trigger selective visual cache refreshes *only* on high-energy audio events (impacts, speech onsets) to lock sync cheaply.
* **`H22` (Latent Acoustic Quality Predictor — `ArtifactNet` / `audio_meter_v2` distilled):** Train a tiny probe on `32`-ch `40 Hz` audio latents (`x0_pred`) predicting `F0Jit`, `CombPk`, `Click`, and `AB_PQ` **before BigVGAN waveform decoding** — enabling ultra-fast mid-sampling early exit, best-of-`N` pruning (`H38`), and automatic specialist routing (`H16`).
* **`H23` (Cross-Modal Interaction Jacobian Atlas):** Compute directional sensitivities $\left\|\frac{\partial v_a}{\partial h_v}\right\|$ and $\left\|\frac{\partial v_v}{\partial h_a}\right\|$ across all 50 blocks and sigmas — formalizing `Exp D` + `interpretability-crossover-2026-08-10.md` (`A3`/`B1`) into a full continuous coupling map.
