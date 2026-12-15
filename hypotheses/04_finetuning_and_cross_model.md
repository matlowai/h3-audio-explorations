# Track 4 Hypotheses — Audio Fine-Tuning & Cross-Model Audio Grafting (`H4.1`–`H4.3`)

> **Core Goal:** Once zero-training probes (`Tracks 1–3`) map H3's exact audio geometry, use **surgical, parameter-efficient fine-tuning** to teach capabilities inference-time tricks cannot reach alone (studio-grade vocal/music fidelity, true disentangled reference timbre conditioning, turbo-audio distillation without video degradation, and cross-model `V→A` audio engines).

---

## `H4.1` — Audio-Only LoRA Fine-Tuning + Post-Hoc `DeTangle` Video-Null-Space Excision

* **Problem:** Standard LoRA training on MiniMax-H3 updates shared single-stream `qkv_proj / out_proj / mlp` weights across all 50 blocks. Even if loss is computed strictly on audio velocity (`L_audio`), shared weight updates drift video aesthetics and motion unless heavily constrained — and `DeTangle/docs/lessons.md` proved stacked training-time anti-bleed losses stall learning!
* **Mechanism (Immersion → Post-Hoc Excision):**
  1. **Targeted Audio Immersion (`32×32` or mixed `32×32 + 480p`):** Fine-tune a Rank-16/32 LoRA strictly on **`v/o + MLP` (`q/k` frozen** to preserve `A↔V` binding, per `DeTangle` Lesson 2!) plus `audio_patch_proj` and AdaLN **`row 2` (audio modulation row ONLY!)** using high-fidelity `32 kHz` lossless stereo audio datasets:
     - **Target A (Fidelity / Studio Audio):** High-dynamic-range studio vocals, acoustic instruments, cinema foley, zero compressed web-video mush (`-23 LUFS`, verified clean on our electroacoustic bench).
     - **Target B (Disentangled Reference Timbre):** Paired triplets `(noisy/reverberant ref_audio of Speaker S, clean studio target_audio of Speaker S with DIFFERENT emotion/words)` — directly teaching H3 to extract **clean speaker timbre** while ignoring reference background noise, reverb, and cadence!
     - **Target C (Clean Background Separation):** Contrastive paired stems (dialogue alone vs dialogue + controlled room/SFX/BGM with explicit prompt/control tags).
  2. **Post-Hoc `DeTangle` Video-Null-Space Excision:** After training converges, collect general video activations $G_{\text{vid}}$ and audio activations $G_{\text{aud}}$ and run closed-form A-side surgery (`A'(G_vid + μ G_aud + εI) = μ A G_aud`) across shared blocks — compiling an **audio-specialized LoRA with near-zero video drift**!
* **Est. Cost:** ~3–6 GPU-hr per focused audio LoRA (especially fast at `32×32` with `musubi-tuner` or `LatentFlow` `pytorch_block_parallel`!).
* **Falsifier:** Must significantly beat Base-H3 (or stock `ref2va`) on held-out `audio_meter_v2` + electroacoustic/disentanglement bench while holding 720p video `PSNR > 38 dB` and unchanged `Sync0` vs unmodified base!

---

## `H4.2` — ATOS-Style Test-Time-Repair-to-Distillation + Audio Secant Velocity LoRA (`Exp 61` Port)

* **Grounding:**
  - `notes/2026-08_foundations/interpretability_crossover_2026-08-10.md` (`C3`): *"Detect failure, repair at test time, distill the repair natively"* (with mandatory matched-parameter control & pre-registered negative gate).
  - `DeTangle Exp 61` (`exp61_ig46_path2_secant_lora`): Trained `820 KB – 3.5 MB` **Split Step-1 / Step-2 Secant Velocity LoRAs** in `5–10 minutes` on 1 GPU to teach exact multi-step trajectories natively in 2–3 steps!
* **Mechanism:**
  1. Generate paired `(Turbo video + Gold Base-25st audio)` teacher trajectories (`H3PostVideoAudioPass` / Base-25st dense / `H1.2` cached multi-rate outputs) across 200 diverse scenes covering all 4 strata (Dialogue, Singing, Music, Broadband SFX).
  2. Train a **Split-Step Audio Secant LoRA** (`S1` high-`σ_a` layout + `S2` low-`σ_a` `[0.50 → 0.0]` formant/transient/stereo-phase secant!) targeting **only** audio AdaLN row `2` + audio-rekeyed `B32–49` `MLP` weights — teaching `pi-H3 2st` / `AnyFlow2 4st` / `Pika 6st` to predict the **exact 20-step Base audio secant in 2–4 steps** natively!
* **Est. Cost:** ~4–8 GPU-hr (teacher trajectory generation + 10–30 min secant LoRA training).
* **Falsifier:** On `N=20` held-out 720p clips, a native 4-step turbo + Audio Secant LoRA must close **`≥ 70%` of the gap** to `H3PostVideoAudioPass` on `F0Jit`, `PraatHNR`, `CombPk`, `StCorrM`, and `BW95` at **`+0.0 s` inference overhead** and zero SFX regression.

---

## `H4.3` — Minimal-Block (`B00–04 + B25–34`) `V→A` Cross-Model Audio Engine *(Narrowed `h3-platos-key` Stage 2B)*

* **Grounding:**
  - `h3-platos-key/docs/ROADMAP.md` Stage 2B maps `Wan 2.2` pre-cliff `5120`-dim visual features (`B18–27`, `2×2` spatially pooled to match H3's `32×32` patch grid) into H3's **`5376`-dim pre-`qkv_proj` hidden-state slots** on a `K=3` shared temporal RoPE clock.
  - `Exp D` (`results/2026-12_platos_key_and_part2/exp_d_audio_xray_timeshift.json`) narrowed the exact causal `V→A` window: **`B00–04 (0.3154)`** and **`B25–29 (0.2097) / B30–34 (0.1796)`**, with `B45–49` dropping to `0.0141`!
* **Mechanism:**
  1. **Inside-H3 Narrow-Window Gate (First!):** Test feeding clean video tokens into H3's audio synthesis **ONLY inside `B00–04` and `B25–34`** (cutting video tokens out of the other 35 blocks!). If audio sync (`Sync0`) and quality (`audio_meter_v2`) hold, you immediately get a **`~3×` faster native Video-to-Audio Foley/ADR engine** for *any* silent video (including DeRoPE silent renders!).
  2. **Cross-Model Bridge (`Wan 2.2 → H3 B00–04 + B25–34`):** Only bridge those 15 causal blocks via closed-form FP64 Ridge (`5120 → 5376`), keeping `B35–49` as a pure 400-token H3 audio synthesizer (`~70 ms/step`!).
* **Est. Cost:** ~30 min GPU for the inside-H3 15-block gate; ~1 day for full `Wan 2.2 → H3` cross-model bridge.
* **Falsifier:** Inside-H3 15-block `V→A` must match 50-block `H3PostVideoAudioPass` within `±0.03` on `Sync0` impact alignment and `±0.15` on `AB_PQ` across `N=20` clips.
