# Track 3 Hypotheses — Audio Characteristic Separation & Reference Audio Exact Match vs. Voice Timbre Influence (`H3.1`–`H3.5`)

> **Core Goal (Operator Priority):** Go beyond prompt wording to achieve **direct internal control** over:
> 1. **Audio Characteristic Separation:** Independently boost, suppress, or steer **background noise**, **room tone / reverberation**, **non-diegetic BGM**, **diegetic foley / SFX**, and **foreground speech / dialogue** inside MiniMax-H3.
> 2. **Reference Audio Exact Match ↔ Voice Timbre Influence:** Replace H3's brittle binary prompt modes (`undeclared → noise`, `voice_timbre_and_performance → 0.06s collapse`, `voice_identity_only → unknown emotion/noise bleed`) with a **direct continuous architectural control** from **0% prompt-only → pure voice timbre influence (zero background noise / room / cadence bleed) → 100% exact acoustic clone**.

---

## Why This Is Mechanically Tractable in MiniMax-H3

From `docs/ARCHITECTURE_AND_MECHANISMS.md`:
- Reference audio (`ref_audio_0..2`) enters as `audio_condition` latent tokens (`[32, 2, A_ref]` → `audio_patch_proj` → `[2*A_ref, 5376]`, `audio_condition_clean = 1.0`, dedicated RoPE offsets) inside the **exact same 50-block single-stream attention** as `target_audio`.
- `32×32` dark-frame audio generation runs at **`0.70 s` (turbo) / `2.49 s` (base)** for 5.17 s stereo — meaning **we can run 100+ controlled counterfactual audio probes in minutes**, not days!

---

## `H3.1` — Separating Background Noise, Room Reverb, BGM, SFX & Dialogue Inside H3's Latent & Hidden Subspaces

* **Hypothesis:** Inside MiniMax-H3's `32`-ch DAC/BigVGAN audio latent AND its `5376`-dim DiT residual stream (`B20–48`), distinct acoustic strata (**foreground voice**, **stationary background noise/hiss**, **room reverb/tail**, **non-diegetic harmonic BGM**, and **punctate broadband SFX**) occupy **separable linear/low-rank subspaces** — allowing direct suppression/amplification without relying on prompt clauses that frequently fail or hallucinate.
* **Mechanism (Two-Level Separation Probe):**
  1. **Codec-Level (`32`-ch Audio VAE Latent Audit, Zero DiT!):** Encode matched clean vs. noisy vs. reverberant vs. music-mixed real stems (using clean speech + synthetic additive pink/cafe noise, measured RIR convolution reverb, and music stems at controlled SNRs `0 / +6 / +12 / +20 dB`) through H3's `AudioVAE`. Fit linear / whitened-SVD probes to map which of the `32` channels (or linear directions) carry **noise floor, diffuse stereo reverb (`L−R` side energy!), harmonic BGM, vs. foreground voice**.
  2. **DiT-Level (`B00–49` Contrastive Separation Dials):** On matched seeds at `32×32`, run minimal-pair contrasts (e.g. `non_diegetic_music: N/A` vs score; dry studio booth vs noisy crowded cafe; silent room tone vs rainstorm), extract per-block audio hidden-state deltas (`Δh_noise`, `Δh_reverb`, `Δh_bgm`, `Δh_voice`), orthogonalize them via Gram-Schmidt / whitened SVD so `Δh_noise ⊥ Δh_voice`, and compile into **`<500 KB` zero-hook `DeTangle` Kohya sliders** (e.g., a **Background Noise Suppressor / Injector**, **Room De-Reverb / Ambience Dial**, and **Hard BGM Kill Switch**!).
* **Why better than prompting alone:** Prompt negative clauses (*"no background noise, no music"*) frequently leak or shift vocal delivery; an orthogonalized residual/LoRA direction suppresses the `noise`/`BGM` subspace directly while leaving vocal formants, WER, and video untouched.
* **Est. Cost:** ~15 min GPU for 32-ch Audio-VAE stem probe; ~1 GPU-hr (`32×32`) for 50-block DiT separation atlas & zero-hook sliders.
* **Falsifier:** Evaluate with **stem-separation bleed** (Demucs / DNSMOS `SIG` vs `BAK` / NISQA Noisiness & Coloration / reverberation decay) on held-out prompts: dialing the `BGM` or `Noise` slider from `+1 → -1` must drop `BAK`/music energy by **`≥ 8–12 dB`** while keeping speech `WER` flat (`Δ ≤ 0.02`), speaker cosine `≥ 0.90`, and `Vid PSNR > 40 dB` on 720p check.

---

## `H3.2` — Reference Audio Exact Match vs. Voice Timbre Influence via Block/Head Routing & Step-Scheduled Conditioning

* **Hypothesis:** Just as `A←V` sync concentrates in specific blocks (`B00–04`, `B25–34`) and heads (`b18.h02, b28.h27, ...`), **`target_audio ← audio_condition` (`ref_audio`)** separates functionally across depth and denoising time:
  - **Early steps (`σ_a = 1.0 → 0.70`) & early/mid blocks** likely copy **macro pacing, cadence, pauses, and room/background bed** (exact acoustic match).
  - **Mid/late steps (`σ_a = 0.75 → 0.15`) & timbre-specific heads/blocks** likely pull **vocal tract formants, pitch register, and spectral timbre**!
* **Mechanism (Direct Architectural Control — Zero Retraining First!):**
  1. **50×56 `target_audio ← ref_audio` Attention Head Atlas (`~10 min` GPU at `32×32`!):** Run `ref2va` across 8 paired scenes (same speaker clean vs noisy ref, angry vs neutral ref) and map which blocks and heads attend heavily to `audio_condition` during **voiced speech frames** vs **unvoiced background/silence frames** of `ref_audio`!
  2. **Block-Window & Head-Selective Reference Masking:** Allow `target_audio` to attend to `audio_condition` **only** inside the discovered **timbre-selective blocks/heads** (blocking the heads that attend to reference silence/room-tone or copy exact temporal pacing!).
  3. **Continuous Attention-Logit Scale (`β_ref(σ, b)`) & `audio_condition_clean` Dial:** Sweep a continuous scalar logit bias `β_ref` on `target_audio → audio_condition` attention (and step-schedule it: e.g. `β_ref = 0` at `σ > 0.75` so the prompt sets delivery/cadence freely, then ramp `β_ref > 0` at `σ ≤ 0.75` to lock voice timbre!).
* **Why this beats `voice_timbre_and_performance` vs `voice_identity_only` text flags:** Turns a brittle prompt collapse (`0.06 s` silence) into a **smooth, continuous physical knob** from `0.0` (prompt-only) through `timbre-only influence` to `1.0` (exact acoustic copy).
* **Est. Cost:** ~1 GPU-hr at `32×32` (atlas + 2D grid of block-band × sigma-window × `β_ref`).
* **Falsifier:** Measure the **2-axis Pareto** on a noisy-reference + different-emotion-prompt benchmark:
  - Axis 1 (Timbre Transfer): `ECAPA-TDNN` / `WavLM` speaker cosine to reference voice (`↑`).
  - Axis 2 (Anti-Leakage): **Noise/reverb bleed** (`DNSMOS BAK` & room RT60 gap vs clean prompt baseline, `↓`) + **Prosody freedom** (ability to hit prompted emotion pitch/breath signature instead of copying reference prosody, `↑`) + **Zero collapse** (voiced duration healthy, `WER < 0.05`).

---

## `H3.3` — Voiced-Only, Time-Shuffled & Token-Pooled `ref_audio` Latent Conditioning *(Zero-Training Cadence & Noise Stripper!)*

* **Hypothesis:** When you feed a raw 5 s `ref_audio` waveform into H3, `audio_condition` carries **temporal order** (cadence, rhythm, pauses, spoken words) AND **unvoiced frames** (background noise, room tone, breathing bed, music). Manipulating `audio_condition` latents *before* `audio_patch_proj` (zero weights changed!) can physically strip cadence and background noise while keeping speaker timbre intact!
* **Mechanism (4 Cheap Pre-Projection Transforms on `[32, 2, A_ref]`):**
  1. **VAD / Voiced-Only Frame Filtering:** Keep only `40 Hz` latent frames aligned with active voiced vowel nuclei (high harmonicity, rejecting silence, room-tone gaps, breaths, and unvoiced noise!) before feeding `audio_condition`.
  2. **Temporal Chunk Shuffling (`4–8` frame micro-segments) or RoPE Phase Neutralization:** Shuffle voiced frames (or collapse their relative temporal RoPE offsets) so the DiT **cannot** read reference phrasing/word cadence, forcing it to extract *time-invariant timbre statistics* only!
  3. **K-Means / Prototype Token Compression (`A_ref → K = 8–16` timbre prototypes):** Cluster voiced `ref_audio` latent frames into `K` representative vowel/timbre centroids (like a zero-training audio IP-Adapter!). Cuts `ref_audio` token overhead `10×` while destroying temporal copying.
  4. **Mid-Only (`(L+R)/2`) Reference Projection:** Feed mono-summed `ref_audio` latents so the reference **cannot** bleed stereo room acoustics (`L−R` diffuse reverb) into the target's spatial stage!
* **Est. Cost:** **~30 min GPU** at `32×32` (zero training, trivial tensor ops before `audio_patch_proj`).
* **Falsifier:** Take a noisy, reverberant, whispered reference clip and prompt a clean, dry, energetic line. Compare raw `ref_audio` vs. Voiced-Only + Shuffled + Mono Prototype `ref_audio`: must maintain **`≥ 90%` of raw `ECAPA` speaker cosine** while cutting background-noise/reverb bleed (`DNSMOS BAK` gain `≥ +0.5 MOS` or noise-floor drop `≥ 6 dB`) and restoring prompted energetic pitch/duration.

---

## `H3.4` — Closed-Form Whitened-SVD / `DeTangle` Timbre-vs-Noise/Room Reference Projection

* **Hypothesis:** Even inside voiced frames, noisy or reverberant `ref_audio` latents contain mixed background energy. Using `H3.1`'s subspace decomposition (in `32`-ch Audio VAE space or `B00–10` post-`audio_patch_proj` space), we can **project `ref_audio` tokens onto the speaker-timbre subspace orthogonal to noise, room reverb, and BGM**:
  $$z_{\text{ref,timbre}} = P_{\text{timbre}} \cdot (I - P_{\text{noise} \cup \text{room} \cup \text{bgm}})\, z_{\text{ref}}$$
  and optionally mix continuously: $z_{\text{ref}}(\gamma) = (1 - \gamma)\, z_{\text{ref,timbre}} + \gamma\, z_{\text{ref,raw}}$, where `γ = 0` is **pure de-noised voice timbre influence** and `γ = 1` is **exact full-acoustic match**!
* **Secondary Twist (Acoustic-Environment-Only Reference!):** Invert the projection ($P_{\text{room+ambience}} (I - P_{\text{voice}}) z_{\text{ref}}$) to copy **ONLY the room acoustics / background ambience** from a reference clip onto a *completely different* prompted voice!
* **Est. Cost:** ~1 GPU-hr (`32×32`, closed-form FP64 covariance solve on synthetic clean+noisy+reverb+speaker pairs).
* **Falsifier:** On paired noisy/reverberant reference tests, `γ = 0` must preserve speaker identity (`ECAPA cos ≥ 0.75`) while matching clean-ref `DNSMOS BAK` within `0.2 MOS`, and inverted room-only projection must transfer acoustic environment while keeping speaker cosine near chance (`≤ 0.25`).

---

## `H3.5` — The Jacobian Emotion-vs-Identity Ref2VA Measurement (`2026-08-10` Open Question, Ready to Close!)

* **Grounding:** Explicitly flagged in `notes/2026-08_foundations/h3_voice_lab_skill.md` and `interpretability_crossover_2026-08-10.md` (B1): *"Hold identity fixed, vary the REFERENCE's emotion across a small ladder (`neutral → contempt → exhaustion → rage`), keep the prompt identical inside the working `voice_identity_only + prompt steering` cell, and measure whether `driftmeter.breath_events` and F0/level move."*
* **Why Run This First:** In **15 minutes on `32×32`**, it tells us quantitatively how much **emotion/prosody** leaks through stock `ref2va` today — giving us the exact baseline `H3.2–H3.4` must beat!
* **Falsifier:** Clear binary fork:
  - If `breath_events` + F0/level track the reference emotion → stock `ref2va` entangles prosody with identity (strong justification for `H3.2–H3.4` disentanglement).
  - If `breath_events` + F0/level stay pinned to the prompt while `ECAPA` follows reference → `voice_identity_only` already strips emotion cleanly, and focus shifts to stripping **background noise / room reverb** and tuning timbre strength smoothly.
