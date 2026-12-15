# Track 8 Hypotheses — Emergent Graph Syntheses (`H59`–`H66`)

> **Provenance:** Each hypothesis below emerged directly from computing structural intersections, bridge hubs, coverage gaps, and `CONFLICTS_WITH` paradoxes in our 73-node, 140-edge knowledge graph ([`../research/graph/knowledge_graph.json`](../research/graph/knowledge_graph.json) → [`../research/graph/GRAPH_REPORT.md`](../research/graph/GRAPH_REPORT.md), synthesized in [`../research/synthesis/QUALITY_GRAPH_AND_EMERGENT_SYNTHESIS.md`](../research/synthesis/QUALITY_GRAPH_AND_EMERGENT_SYNTHESIS.md)). Every entry is **untested** and includes explicit caveats and falsifiers.

---

## `H59` — `Audio_L ↔ Audio_R` Cross-Channel Stereo Head Atlas & Asymmetric Mid/Side Unclamp *(Resolves Stereo Polarity Paradox)*

* **Graph Parents:** `E07` (independent L/R DAC+BigVGAN tokenization packed as `2 * A` tokens) × `E06` (`Pika 6st` mono collapse `StCorrM 0.926` vs. `Sol sink-off 0.609` / `SLA prot_aud=F 0.62`) × `E05` (`B28–49` Rank-1 `PR = 1.00`) × `M01` (Exact-LSE partitioning) × `M12` (`SpectralHybridSampler`).
* **Core Insight:** Because MiniMax-H3's Audio VAE has zero cross-channel encoder coupling, **100% of stereo phase coherence, soundstage width, mono collapse, and stereo ripping is mediated by `Audio_L ↔ Audio_R` cross-channel self-attention inside the DiT**.
* **Mechanism (3 Steps):**
  1. **50×56 `L ↔ R` Stereo Head Atlas (`~10 min` GPU at `32×32` + 720p check):** Measure exact cross-channel attention mass (`L→R` and `R→L`) per `(block, head)` across wide-stereo vs. centered-mono clips to isolate MiniMax-H3's **Stereo Coherence Heads**.
  2. **Exact-LSE `m_LR` Cross-Channel Gain (`H37` extension):** Partition `A→A` keys into **Same-Channel (`L→L, R→R`)** vs. **Cross-Channel (`L↔R`)** with gain `m_LR`. Keep Stereo Heads **100% dense** under `Sol`/`SLA`/`StripeAttn` (curing `F04` stereo ripping), and sweep `m_LR ∈ [0.25, 1.5]` on `Pika 6st` to un-collapse mono (`F03`).
  3. **Asymmetric Mid/Side `M_audio` Unclamp & Stochastic Side Refresh:** Decompose audio latent velocity into Mid $v_M = \frac{1}{2}(v_L + v_R)$ and Side $v_S = \frac{1}{2}(v_L - v_R)$. Hold $v_M$ deterministic (preserving vocals, bass, and timing) while unclamping Rank-1 `M_audio` and/or applying variance-preserving stochastic refresh strictly to $v_S$ in `B36–49`.
* **Honest Caveat:** Over-attenuating `m_LR` or injecting excessive uncorrelated Side energy will induce stereo phasiness (`StCorrM < 0.55`) and mono-sum comb cancellation.
* **Est. Cost:** ~45 min GPU, zero training, `+0.0 s` inference overhead.
* **Falsifier:** On `N=20` native 720p clips (`audio_meter_v2`), must (a) move `Pika 6st` `StCorrM` from `0.926 → 0.74–0.84` (matching Base `0.783`) and reduce `CombPk ≥ 0.4` without hurting `F0Jit`/`AB_PQ`, AND (b) recover `Sol sink-off` / `SLA` `StCorrM` (`0.61 → ≥ 0.74`) when protecting only the discovered Stereo Heads + sinks.

---

## `H60` — Two-Phase Audio-Anchor → Clean-Video High-Res Finish Schedule

* **Graph Parents:** `E09` (`postbase20 d=0.65` F0/Comb/Stereo rescue) × `E10` (`shift_audio = 3` low-step cliff) × `H61` (sub-second 3-tier cached audio steps) × `M08` (`UniAVC`) × `M26` (`SoundCues`).
* **Core Insight:** Early interleaved multi-rate attempts (`h3_interleaved_sync.py`) suffered from conditioning audio substeps on blurry Step-0 `z_v_est`. Yet macro syllable timing and `V←A` lip articulation (`B22.H22, B32.H16, B23.H50`) lock by **`σ_a ≈ 0.55–0.65`**, whereas F0 wobble, comb-ringing, and shimmer are born in **`σ_a ∈ [0.55 → 0.0]`**.
* **Mechanism:**
  - **Phase 1 (Joint Bidirectional Anchor, `σ_v: 1.0 → 0.0`, `σ_a: 1.0 → σ_handoff ≈ 0.55`):** Run normal fast Turbo AV generation (optionally anchored by `40 Hz` `SoundCues` `H33`) so `V←A` mouth/body articulation and macro foley timing lock bidirectionally, **stopping audio integration cleanly at `σ_handoff`** (or re-noising only to `σ_handoff` without discarding macro structure).
  - **Phase 2 (Clean-Video High-Res Audio Finish, `σ_v = 0.0`, `σ_a: σ_handoff → 0.0`):** Freeze clean video and run `4–8` Base-H3 (or specialist-guided) audio ODE steps using `H61` (`<0.3 s/step`) along an `H13` shortest-path tail schedule.
* **Est. Cost:** ~30 min GPU (once `H61` is wired; can test quality first via `H3FrozenVideoCache`).
* **Falsifier:** On `N=20` native 720p clips, must match or beat `postbase20_d065` on `F0Jit`/`PraatHNR`/`CombPk`/`StCorrM` while strictly outperforming naive post-ADR on `Sync0` lip-sync alignment and adding `<2.5 s` total wall time.

---

## `H61` — Three-Tier Exact-LSE Residual-Cached Audio Substep Engine (`<0.3 s/step`, `<500 MB` VRAM)

* **Graph Parents:** `E01` (`B00–32` CKA `0.95–1.00`) × `E02` (`Exp D` bimodal `B00–04 = 0.315`, `B25–34 = 0.210/0.180`, **`B45–49 = 0.0141`**) × `E03` (4 cross-lab sync heads `B18.H02, B23.H50, B28.H27, B36.H54`) × `M01` (Exact-LSE) × `M02` (`AVCache` audio-side residuals) × `M04` (`H27` ROI compression) × `M06` (`MiniMax-H3-Swift` audio veto + `EchoCache`).
* **Graph Leverage:** **#1 highest-betweenness bridge hub (`0.1254`, `deg = 11`) in our 73-node graph.**
* **Mechanism (Three Block Tiers Across the 50 H3 Blocks During Audio-Only Substeps):**
  1. **Tier 1 — Live ROI-KV Cross-Modal Blocks (`B00–04`, `B25–34`, plus the 4 cross-lab sync heads):** Retain compressed video K/V (full-res mouth/hands/impact ROI tokens + pooled background via `H27`, cutting video K/V `>75%`) so evolving audio queries `Q_a(s)` re-attend live to visual timing. Refresh on `EchoCache` / audio-veto flux triggers.
  2. **Tier 2 — Cached Audio-Side Exact-LSE Residuals (`B05–24`, `B35–44` non-sync heads):** Cache the **audio-side** video-attention output `(O_v[b], L_v[b])` of shape `[400, 56, 128]` + `[400, 56]` (**`<200 MB` total in full BF16**, vs. `9.7 GB` INT4 for `H3FrozenVideoCache`!). Audio substeps touch **zero video tokens** in Tier 2, computing only 400-token `(O_a, L_a)` and merging exactly via `O = (e^Lv Ov + e^La Oa) / (e^Lv + e^La)`.
  3. **Tier 3 — Pure Audio-Only Tail (`B45–49`):** Drop video keys completely (`Exp D = 0.0141`) and run pure 400-token audio+text+ref blocks.
* **Honest Caveat:** In Tier 2, caching `(O_v, L_v)` is a zero-order approximation because `Q_a` evolves across substeps (`AVCache` Table 2 showed only `0.010` Mel error penalty vs full KV on LTX-2, `0.719` vs `0.709`, but H3 single-stream sensitivity must be measured explicitly). Always benchmark Tier 2 cached `(O_v, L_v)` against full `H3FrozenVideoCache` K/V on identical seeds!
* **Est. Cost:** ~1–2 days engineering inside `H37` + 45 min GPU 8-Arm Bakeoff extension.
* **Falsifier:** Per audio substep latency **`≤ 0.5 s`** on RTX PRO 6000 (at least `5×` faster than `H3FrozenVideoCache`'s `~3.6 s` and `>40×` faster than uncached), cache VRAM **`≤ 1.0 GB`**, and `N=20` `audio_meter_v2` + `Sync0` within `0.05 AB_PQ` / `0.3c F0Jit` of uncached Base audio refinement.

---

## `H62` — Per-`40 Hz`-Frame Harmonicity / Spectral-Flatness Gated Repair Blending *(Solves `BaseTail46` Paradox on Mixed Clips)*

* **Graph Parents:** `E04` (`BaseTail46` rain collapse `-7.85 dB` HNR) × `M15` (`MosaicAudio` specialists) × `M12` (`SpectralHybridSampler`) × `M16` (`shimmer` psychoacoustic cap).
* **Core Insight:** Clip-level routing fails on realistic cinematic scenes where speech/music and broadband SFX occur **in the same 5-second clip** (*character speaking in heavy rain or near ocean waves*).
* **Mechanism:**
  - At each refinement step, estimate a smooth **per-`40 Hz`-frame (`25 ms`) tonal-vs-broadband gate `g_tonal(t) ∈ [0, 1]`** directly from `x0_pred_audio` (via fast STFT spectral flatness / Wiener entropy on decoded `x0_pred` or a tiny `H22` latent harmonicity probe, smoothed across `±2` frames to prevent zipper noise).
  - Blend corrective velocity / specialist guide outputs per frame:
    $$v_a^{\text{gated}}(t) = g_{\text{tonal}}(t)\, v_a^{\text{harmonic/speech}}(t) + \big(1 - g_{\text{tonal}}(t)\big)\, v_a^{\text{broadband/base-safe}}(t)$$
  - Voiced dialogue and sustained instruments receive full F0/HNR/comb restoration while rain, fire, and blade-clash frames remain completely protected (or routed to the Broadband SFX specialist with variance-preserving stochasticity).
* **Est. Cost:** ~2 hr implementation + 30 min GPU test on `action_blade_rain` + new **mixed `dialogue_in_rain`** stress stratum!
* **Falsifier:** On BOTH `action_blade_rain` AND `dialogue_in_rain` (`N=12` mixed clips), must preserve rain broadband `AB_PQ` within `-0.10` and `HNR` within `0.5 dB` of raw baseline while delivering **`≥ 80%`** of full harmonic repair's `F0Jit` and voiced-HNR gain during spoken segments — with zero audible gating/pumping artifacts.

---

## `H63` — Closed-Loop Audio `cProjCos` → `ClauseVolume` Softmax Auto-Balancer

* **Graph Parents:** `E13` (Audio `cProjCos`) × `M01` (`ClauseVolume` Exact-LSE gain `m`) × `M21` (closed-loop feedback steering) × `M22` (`AV-FlowEdit`).
* **Core Insight:** Ignored `<Audio 1>` references (`AcademiaSD`), unwanted BGM bleed (`Pika`), and drowned dialogue happen because text clauses, `ref_audio`, and 16k video tokens compete inside one shared softmax denominator.
* **Mechanism:**
  1. At Step 1 (`σ_a ≈ 0.75`), compute fast leave-one-clause-out Audio `cProjCos` (`H2.3`) for key conditioning partitions (`dialogue_clause`, `ref_audio`, `bgm_clause`, `sfx_clause`).
  2. Compare observed attribution against user intent (e.g., if `ref_audio` utilization is near zero despite `<Audio 1>` declaration, boost `m_ref > 1.0`; if `non_diegetic_music: N/A` still shows music energy or BGM suppresses dialogue `cProjCos`, push `m_music → 0` and `m_dialogue > 1.0`) via bounded proportional LSE gain updates on Steps `2..N`.
* **Honest Caveat:** Computing multiple counterfactual passes per step costs extra evaluations if done naively; restrict evaluation to **cached-video 400-token audio-only passes (`H61`)** so 3 counterfactual checks take `<0.5 s` total!
* **Est. Cost:** ~1 day wiring atop `H37` + 30 min GPU test on `H57` reference-utilization & BGM-bleed suite.
* **Falsifier:** Increases `<Audio 1>` reference utilization (`ECAPA` gap vs no-ref) on previously ignored prompts without increasing Issue `#95` word leakage, and suppresses unwanted BGM energy by `≥ 8 dB` while holding `WER` flat.

---

## `H64` — Codec-Substrate Zero-Training Surgical Fixes (`+50 ms` Pre-Roll Edge Trim & `40 Hz` Latent De-Click) *(+ Conditional `H64b` BigVGAN Upgrade)*

* **Graph Parents:** `E07` (`+10 to +17 dB` `t ≈ 20 ms` AudioVAE edge step + `40 Hz` stride click lattice `1.141 → 1.288`) × `H17` (Zero-DiT Audio-VAE Ceiling) × `M12` (`SpectralHybridSampler`).
* **Mechanism:**
  1. **`H64a` — `+50 ms` Pre-Roll Edge-Step Trim (`+0.02%` compute, zero training):** Test (i) reflect-padding `2` latent frames before `decode_audio` and trimming `1600` samples (`50 ms`), and (ii) generating `A + 2` audio latent frames (`+4` tokens out of `16,400`!) and trimming the first `50 ms` post-BigVGAN — verifying whether the `t ≈ 20 ms` `+10 to +17 dB` noise-floor jump vanishes cleanly!
  2. **`H64a-click` — Non-Transient Latent Temporal-Derivative Damping:** Measure frame-to-frame latent step norm `||z_a[t+1] - z_a[t]||` across Base vs `pi-H3` vs `Pika` to test whether Turbo's `40 Hz` click jump (`1.141 → 1.288`) is caused by high-temporal-frequency latent jitter aliasing through BigVGAN's `800`-sample transposed convs; apply transient-preserving damping (`H36` Jacobian basis) on steady-state frames only.
  3. **`H64b` *(Strictly Gated on `H17`!)* — Frozen-Encoder Stereo-Aware BigVGAN Decoder Upgrade:** **ONLY if `H17` reveals an irreducible Audio-VAE tonal/IMD/40 Hz ceiling**, keep the **DAC encoder 100% frozen** (guaranteeing 100% compatibility with every existing MiniMax-H3 DiT checkpoint and LoRA!) and fine-tune only BigVGAN (or a lightweight stereo cross-channel post-decoder residual head) using clean `32 kHz` stereo audio + Nature 2026 synthetic tonal signals (`S1–S10`).
* **Est. Cost:** `H64a` = **10 minutes GPU** (bundle directly inside Stage-0 `H17`!); `H64b` = only triggered if `H17` justifies it (~4–8 GPU-hr).
* **Falsifier:** `H64a` must drop the `t ≈ 20 ms` edge step from `+10–17 dB` to `< 1.5 dB` and cut `Pika` `40 Hz` click ratio (`1.288 → ≤ 1.15`) without blunting genuine Dirac/drum transients (`transient_probe.py` attack time delta `< 1 ms`).

---

## `H65` — Reverse `DeTangle` Audio-Excised Turbo LoRA (`video = 1.0, audio = α`, `+0.0 s`, Zero Hooks)

* **Graph Parents:** `E05` (Turbo LoRAs lock AdaLN `video 0.52 > audio 0.27` with `B28–49` Rank-1 collapse) × `E08` (Aug 9 sweep: `strength 0.5` beats `0.8` on audio midrange `-1.4 dB` vs `-4.1 dB`) × `E01` (`B34–49` audio CKA cliff) × `E14` / `M13` (`DeTangle` closed-form A-side surgery `53.6×` silencing in `463 KB` zero-hook Kohya LoRAs).
* **Core Insight:** Flip `DeTangle`'s A-side excision (`H41`) in the **opposite direction** on existing video-first Turbo LoRAs (`Pika 6st`, `AnyFlow2 4st`, `LightX2V 4st`, `pi-H3`): instead of protecting video from an audio LoRA, **protect audio tokens from a video-first Turbo LoRA**!
* **Mechanism:**
  - Collect video+text activation covariance $G_{\text{vid+txt}}$ and audio activation covariance $G_{\text{aud}}$ across `20` diverse clips in **`B34–B49`** (the exact `pi-H3` CKA cliff / `Fizgig` zone).
  - Refit each late-block Turbo LoRA `A` matrix via closed-form `DeTangle` conditioning:
    $$A'\,(G_{\text{aud}} + \lambda\, G_{\text{vid+txt}} + \varepsilon I) = \alpha\, A\, G_{\text{aud}} + \lambda\, A\, G_{\text{vid+txt}} + \varepsilon\, A_0$$
    sweeping effective audio strength `α ∈ {0.0, 0.25, 0.50, 0.70}` while holding effective video strength strictly at **`1.0`**!
  - Optionally test restoring Base H3's **dedicated disjoint `row 2` audio AdaLN** (`docs/ARCHITECTURE_AND_MECHANISMS.md §2`) inside `B34–B49` (zero mathematical leakage into video `row 0` or text `row 1`).
  - Export as a **standard drop-in `.safetensors` Turbo LoRA** — zero custom hooks, **`+0.0 s` inference overhead**!
* **Honest Caveat:** On extreme 2-step distills (`pi-H3 2st`), setting `α = 0.0` without extra audio tail steps may leave audio under-denoised (`σ_a = 0.75 → 0.0` needs a distilled velocity unless paired with `H60`/`H61` finish); `α ∈ [0.35, 0.60]` on 4–6 step distills (`LightX2V`, `AnyFlow2`, `Pika`) is the prime zero-extra-step target, while `α = 0.0` shines when paired with a 2–4 step `H61` audio finish!
* **Est. Cost:** **~30 min GPU**, zero gradient training, pure closed-form linear algebra!
* **Falsifier:** On `N=20` native 720p clips (`Pika 6st` + `AnyFlow2 4st` + `LightX2V 4st`), must preserve video `PSNR > 36 dB` / `DINO` & `Laplacian` parity with stock Turbo while cutting midrange scoop (`≥ +2 dB`), reducing Pika `CombPk ≥ 0.35` and `StCorrM` mono collapse, and holding `action_blade_rain` `AB_PQ` intact (`≥ -0.10`).

---

## `H66` — Compounding Audio Quality Stack & Closed-Loop Quality Flywheel

* **Graph Parents:** Integrates `H43`, `H17`, `H64` → `H13`, `H65`, `H59`, `H63` → `H61`, `H60`, `H26+H38` → `H49+H50`, `H12+H16`, `H62`.
* **Mechanism:** Rather than chasing one silver bullet, stack orthogonal, strictly falsifier-gated layers where every component has an explicit leave-one-out ablation:
  1. **Floor (`+0.0 s`):** Stage-0 verified dual-clock ODE (`H43`) + `+50 ms` pre-roll trim (`H64`) + shortest-path audio schedule (`H13`) + Reverse `DeTangle` Audio-Excised Turbo LoRA (`H65`) + `L↔R` Stereo Head Lock & Side Unclamp (`H59`).
  2. **Fast Finish (`+1–2 s`):** 3-Tier Exact-LSE Residual-Cached 4–6 step Base/Specialist audio finish (`H61` + `H60`), optionally wrapped in latent-pruned Best-of-4 shared-video selection (`H26+H38` + `H22`) and Step-1 `cProjCos → ClauseVolume` auto-balancing (`H63`).
  3. **Zero-Regression Polish (`+0.1 s`):** Per-`40 Hz`-frame harmonicity-gated `2D (σ_v, σ_a)` specialist guides (`H12+H16` + `H62`) trained on both synthetic `shimmer`-bounded corruption pairs (`H49+H50`) and real Turbo failures.
* **Falsifier:** Run a **strict cumulative leave-one-out ablation on `N=20` native 720p clips** across all 4 PRISM strata + `dialogue_in_rain`; every retained layer must show a statistically significant (`p < 0.05` Wilcoxon) or Pareto-dominating gain without regressing any stratum or video metric.
