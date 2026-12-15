# Track 1 Hypotheses — Low-Step Turbo Audio Quality & Speed (`H1.1`–`H1.5`)

> **Core Problem:** MiniMax-H3 Turbo LoRAs (`pi-H3 1.5 2st`, `AnyFlow 2.0 4st`, `LightX2V 4st`, `Pika Flex 6st`) are video-first distillations (`Exp 6`: AdaLN lock-on is `video 0.52 > text 0.40 > audio 0.27`). Their audio degrades through four distinct failure modes:
> 1. **Pitch wobble & thin HNR** (`pi-H3 2st`: `F0Jit 16.38c`, `HNR 3.09 dB` vs Base `8.10c`, `5.90 dB`),
> 2. **Comb-ringing & mono collapse** (`Pika 6st`: `CombPk 4.22`, `StCorrM 0.926` vs Base `3.41`, `0.783`),
> 3. **Midrange scoop & dull high-frequency rolloff** (`LightX2V 4st`: `-4.1 dB` mid; `pi-H3 4st`: `BW95 1557 Hz`; `AnyFlow2` Lighthouse: `BW95 1359 Hz`),
> 4. **Schedule cliff on `shift_audio = 3.0`** (4-step jumps `σ_a = 0.50 → 0.0` in a single step; 2-step jumps `0.75 → 0.0`, skipping the entire `[0.45 → 0.05]` acoustic detail regime).

---

## `H1.1` — `H3MiniAudioGuide` (`~2–4 MiB` Bottleneck-64 Residual Guide, `+0.05 s`)

* **Grounding:** In `DeTangle Exp 68/84/87/88`, a **`4.05 MiB` 3-block Bottleneck-64 residual MLP (`B30+B38+B44`)** trained on just **10 paired `(Normal/Pika, Gold DeRoPE)` trajectories** prevented floating limbs on unseen HD scenes and boosted sharpness `+20–47%` at `+0.3 s` overhead. On H3 audio, `pi-H3` stays aligned (`CKA 0.95–1.00`) through `B00–B32` and craters specifically in **`B36–B49`** (`atlas_summary.json`), while audio is **`40×` fewer tokens** than 720p video (~400 vs ~16k).
* **Mechanism:**
  - Attach a compact Bottleneck-64 residual adapter strictly to the **audio token slice** at **`B30 + B38 + B44`** (or **`B36 + B42 + B48`**) with **cosine-bell step annealing** and a **per-token norm safety cap** (preventing over-push).
  - Supervise directly on paired `(Turbo audio hidden state h_turbo[b], Base-25st Gold audio hidden state h_base[b])` across **24–32 multi-domain scenes** spanning all 4 strata (**clean/ambient speech, singing/sustained pitch, polyphonic music, and broadband non-harmonic SFX like rain/impacts/fire** — specifically preventing `BaseTail46`'s SFX collapse!).
  - Train per-turbo variant (`pi-H3 2st`, `AnyFlow2 4st`, `Pika 6st`) or a single sigma-conditioned shared guide.
* **Why it could dominate:** Runs **inside** the 2–4 step turbo pass (`<0.1 s` extra wall time!), keeps 100% live bidirectional A/V attention, zero adapter swapping, and fits in `~4 MiB`.
* **Est. Cost:** ~1.5 GPU-hr to harvest paired audio trajectories + ~5 min training.
* **Falsifier:** On held-out `N=20` native 720p FLACs (`audio_meter_v2.py` + electroacoustic THD/IMD bench), must cut `pi-H3 2st` `F0Jit ≥ 4c` and lift `PraatHNR ≥ 1.0 dB` (or cut Pika `CombPk ≥ 0.5` and un-collapse `StCorrM`) at `<0.5 s` overhead **while holding `action_blade_rain` `AB_PQ` within `-0.15` of raw baseline** and zero video drift.

---

## `H1.2` — Interleaved Cached-Video Multi-Rate Audio Sub-Steps (`H3FrozenVideoCache` + Modality-Split LiteCa)

* **Grounding:**
  - `code/comfy_nodes/h3_interleaved_sync.py` (`H3MultiRateAudioSubstepSampler`) already improved guitar HNR (`1.49 → 4.66 dB`), F0 (`10.27c → 4.86c`), and dialog `sync0` (`+0.025 → +0.154`), **but took `57–157 s`** because it (a) ran dense 50-block 720p video prefill on every audio sub-step, (b) reloaded adapters per segment, and (c) stamped blurry Step-0 `z_v_est` with `VISUAL_COND_TIMESTEP = 0.999` instead of honest `t_v = 1 − σ_v`.
  - Meanwhile, `Adudeguyman/ComfyUI-H3-AudioRefine` (`H3FrozenVideoCache`) proved per-block cached video states speed up audio-only steps **`~5.7×`** (`20.7s → 3.6s/step`), `Exp D` proved `V→A` coupling is concentrated in **`B00–04` & `B25–34`** (`B45–49` is only `0.0141`!), and `LiteCa` proved AdaLN-weighted low-rank caches cut memory `90–99%` while `Part 2` showed full-sequence `LiteCa FE6/N4` hurt Katana audio (`HNR +2.7 → -3.0 dB`).
* **Mechanism (Two Complementary Modes):**
  1. **Interleaved Mid-Trajectory Video Cache (for Turbo 2–4 step):** At each turbo video step `i` (`σ_v[i]`), compute the joint video+audio forward pass **once** (caching video `hidden` or `kv` in `B00–34`, plus optional `B35–44` or skipping `B45–49` video-to-audio cache), then execute **`K = 3–6` fast audio-only ODE sub-steps** (with honest video timestamp `t_v = 1 − σ_v[i]` and **Base / un-LoRA'd audio path** or low-strength `0.5` audio LoRA!) before advancing the next turbo video step — especially subdividing `σ_a ∈ [0.50 → 0.0]`.
  2. **Modality-Split LiteCa (for Full-Step Base 20–30st):** Cache the ~16k video tokens with `LiteCa` (`FE8/N5 + TTC`, `1.9–2.3×` speedup) while running the ~400 audio tokens (~2.5% of tokens) **completely uncached** (or on tighter anchor spacing `N=2`) so `shift_audio = 3` transients never smear.
* **Est. Cost:** ~3–4 hr engineering (extending `H3FrozenVideoCache`'s `blocks_replace["dit"]` pattern) + 30 min GPU `N=20` benchmark.
* **Falsifier:** Interleaved cached multi-rate must match `H3PostVideoAudioPass` on `F0Jit`/`PraatHNR` at **`<10 s` added latency** (vs `+40–90 s` previously) while beating one-way ADR on `Sync0` lip/foley alignment; Modality-Split LiteCa must recover Katana `FE6/N4` `HNR` (`-3.0 dB → ≥ +2.5 dB`) at `<5%` speed penalty.

---

## `H1.3` — Audio `Dual-Shift Tail` + Modality-Split `M_audio` Unclamp + Asymmetric 5-Step Graft *(Zero Training!)*

* **Grounding:**
  - `Exp 71` proved `Dual-Shift Tail (12 → 4.5)` boosted video sharpness `+20–23%` at **`+0.0 s`, `0 MB`** simply by giving compressed tokens more low-`σ` steps. Audio under `shift_audio = 3.0` on a 4-step grid has an analogous cliff (`σ_a = 0.50 → 0.0` in one jump!).
  - `Exp 4B/6B` proved zeroing only the global Rank-1 mean scalar `M` (`mean_clamp`) breaks Turbo mode collapse without hurting sharpness (`+37%` DINO, `tCos 0.975` on H3 video); `Exp 6` proved H3 Turbo LoRAs lock onto video AdaLN (`0.52`) twice as strongly as audio (`0.27`).
  - `Exp 38` proved **5-Step Quality Graft** (`Step 1` fast turbo → `Steps 2–5` `21 MB LX8s R4`) beats `1.96 GB` Full Pika on video metrics (`4.51 s`), and has never been scored on `audio_meter_v2.py`.
* **Mechanism (3 Zero-Training Sweeps):**
  1. **Audio Dual-Shift Tail:** Sweep piecewise `shift_audio` (`3.0 → 1.0, 1.5, 2.0` after Step 1) and compare `4+1` / `4+2` audio-tail step splits (`0.50 → 0.25 → 0.0`).
  2. **Audio-Only `M_audio` Unclamp & Per-Stream LoRA Strength:** Inside `B28–49`, test `M_audio ∈ {0.0, 0.25, 0.5}` and `lora_strength_audio ∈ {0.0, 0.35, 0.5, 0.7}` strictly on the audio token slice while holding video at `1.0` (testing whether Aug 9's `strength=0.5` midrange rescue transfers to 720p AV without softening video!).
  3. **Audio Scoring of `Exp 38` 5-Step Quality Graft:** Score `Step 1 Turbo → Steps 2–5 LX8s R4 / Base` on `audio_meter_v2.py` across all 4 strata.
* **Est. Cost:** **~45 min GPU**, zero training, zero new weights.
* **Falsifier:** Measure exact paired `N=20` deltas on `F0Jit`, `PraatHNR`, `CombPk`, `StCorrM`, `BW95`, `AB_PQ`, and `Vid PSNR/Laplacian`. Any arm that improves audio without degrading video or runtime becomes a free floor.

---

## `H1.4` — Zero-Hook `<500 KB` `DeTangle` Audio-Only Orthogonal Redirector

* **Grounding:**
  - `DeTangle Exp 10` compiled H3 video basins into **`463 KB` FP32 zero-hook Kohya LoRAs** with **`53.6×` late-step silencing** that transferred 0-shot across 4 different H3 distills (`LightX2V`, `FastVideo VSA`, `HyperFlow 14B`, `FastH3 8s`).
  - `DeTangle Exp 29A/51B` proved Anti-Distill Training Adapters work by **redirection, not negation**: latching onto the exact same late input detector `v1` (`18–31σ`) with an orthogonal output `u1` (`cos ≈ 0.001`).
  - `DeTangle` **Executor Re-Key** (`32/32 → 0/39` unintended spread) solves closed-form A-side conditioning:
    $$A'\,(G_{\text{vid+txt}} + \mu\, G_{\text{aud}} + \varepsilon I) = \mu\, A\, G_{\text{aud}} + \varepsilon\, A_0$$
* **Mechanism:** Because audio tokens enter via `audio_patch_proj` + AdaLN row `2`, their activation covariance $G_{\text{aud}}$ is nearly orthogonal to video/text $G_{\text{vid+txt}}$. Refit `A` of a `B32–49` audio-repair delta (either from `W_base − W_turbo` projected onto audio, or a tiny audio-only correction LoRA) against $G_{\text{vid+txt}}$ so a **single standard `<500 KB` Kohya LoRA** fires *exclusively* on audio tokens (silencing video by `>30×`) and redirects Pika/`pi-H3`'s comb-ring / mono-collapse detector orthogonally into Base-H3's clean acoustic velocity — with **zero custom hooks and zero merge-time speed cost**.
* **Est. Cost:** ~1 GPU-hr to collect `G_vid+txt` & `G_aud` across 20 clips and solve closed-form.
* **Falsifier:** Held-out `audio / video` activation response SNR must exceed **`20×`**, live `Vid PSNR > 40 dB` (visually untouched video), and `N=20` `audio_meter_v2` must beat raw turbo across all 4 strata.

---

## `H1.5` — Reverse-Time Programmatic Binary `0/1` Audio Surgical Infill (`σ_low → σ_high`)

* **Grounding:**
  - `KVDeck` (*"Send Later Evidence Backward"*) showed localized late detections must be sent back to high-`σ` decision windows rather than patched at `σ ≈ 0`.
  - `DeTangle Exp 84` solved MiniMax-H3's exact native binary `0/1` `NestedTensor` `noise_mask` contract (`comfy/model_base.py:2440-2456`, zero `denoise_mask_function` golden runes, clean `H3StripNoiseMask` + `DisableNoise` handoff), programmatically erasing floating limbs in `87–108 s` with zero human masking.
* **Mechanism:**
  1. Generate a fast 2–4 step turbo AV clip.
  2. Score the decoded audio in sliding `0.5 s` windows (`20` latent frames) with `audio_meter_v2` / `ComfyUI-AudioCPP` / high-order Rub-&-Buzz click detector to flag **only localized defective spans** (e.g. a wobbly sung note, mangled word, comb burst, or missing foley impact).
  3. Build a strictly **binary `0/1` audio temporal mask** (`1.0` on flagged spans, `0.0` on clean audio spans + `0.0` on 100% of video) and run a targeted Base-H3 infill (`σ = 0.75 → 0.0`, optionally accelerated by `H3FrozenVideoCache`!).
* **Est. Cost:** ~1–2 hr wiring + 20 min GPU test.
* **Falsifier:** Zero audible or measured splice clicks at mask boundaries (`click_spike_ratio` delta `≤ 0.2`), untouched clean spans (`SNR > 30 dB` outside mask), and significant `F0Jit`/`HNR`/`WER` recovery inside flagged spans.
