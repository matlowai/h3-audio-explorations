# Track 2 Hypotheses — Direct Audio Steering & Control (`H2.1`–`H2.4`)

> **Core Goal:** Move past fragile prompt-only audio alchemy toward **continuous, direct, locked-seed acoustic and A/V sync controls** inside MiniMax-H3 — letting a user dial energy/dynamics, vocal warmth, room ambience, stereo width, music-vs-SFX balance, and foley/lip-sync tightness independently of visual choreography.

---

## `H2.1` — Porting `Exp 43/44` 2D-Depth Audio Basins to MiniMax-H3 (`<500 KB` Zero-Hook Acoustic Dials)

* **Grounding:**
  - In `DeTangle Exp 43/44` on **LTX-2.5 22B AV** (`results/2026-12_detangle_adaln_and_ltx25/exp44_ltx25_2d_audio_summary.json`), video collapsed at `B25–26` while audio `||ΔW||_F` & std-norm surged across **`B35–47`**. Steering **only the audio stream (`B36/40/44`)** delivered a **`3.52 dB` locked-seed acoustic dial** (`-25.63` vs `-29.15 dB`, `audio_spec_div 3.67`) on `knight_vid` with **near-zero visual shift (`DINO 1.52, LumD 0.26`)**, while `joint_av` hit top sharpness (`lap 11.96`) and top `Audio SpecDiv (11.85)` across 12 unseen OOD clips.
  - MiniMax-H3 is Pre-Norm (`Exp 10` compiled `463 KB` zero-hook Kohya LoRAs with `53.6×` silencing) and `MAIDialBasinRack` already supports MiniMax-H3!
* **Mechanism (3 Steps):**
  1. **50-Block H3 Audio PR & Std-Norm Atlas (`~30 s` GPU):** Measure exact Step-1 audio token Participation Ratio (`PR`) and activation norm across all 50 H3 blocks (analogous to `Exp 43A` on LTX-2.5) to pinpoint H3's **Audio Pre-Cliff vs. Post-Cliff** depth boundary.
  2. **2D Depth Audio Factorization:** Test **Early Audio Basins (`~B10–24`)** (hypothesized to steer macro rhythm, event density, speech cadence, and `V↔A` triggering) vs. **Late Audio Basins (`~B36–48`)** (hypothesized to steer timbre, warmth/brightness, room reverb, stereo width, and loudness).
  3. **Contrastive Semantic Audio Dials → `<500 KB` Zero-Hook Kohya Sliders:** Rather than unsupervised PCA alone, harvest minimal-pair activation deltas on matched seeds (`32×32` takes seconds!) for concrete audio-engineering axes:
     - *Dry close-mic studio* ↔ *Cavernous reverberant hall*
     - *Soft/intimate/breathy (`>110 ms` breaths)* ↔ *Projected/high-energy*
     - *Warm dark analog* ↔ *Bright crisp airy*
     - *Wide stereo soundstage* ↔ *Tight centered mono*
     - *Pure diegetic foley (no music)* ↔ *Cinematic underscore*
     Compile each direction with `DeTangle` (`Xc = video`, `Xt = audio`) into a standard `<500 KB` Kohya LoRA slider (`strength ∈ [-1.5, +1.5]`) usable with **zero custom hooks**!
* **Est. Cost:** ~45 min GPU (`32×32` for contrastive extraction + 720p visual-drift verification).
* **Falsifier:** On locked-seed sweeps (`strength ∈ {-1.0, -0.5, 0.0, +0.5, +1.0}` across 10 unseen prompts), target acoustic metric (`LUFS`, `BW95`, `StCorrM`, `RT60`/reverb ratio, `breath_events`, music stem energy) must move **monotonically (`|Spearman ρ| ≥ 0.85`)** while keeping `Vid DINO` drift `< 3.0` and `AB_PQ` degradation `< 0.25`.

---

## `H2.2` — Universal Sync-Head (`A←V` / `V←A`) Coupling Dial + Causal Audio-RoPE Sync Nudge

* **Grounding:**
  - Our Dec 4 Universal 50×56 Sync Head Atlas (`results/2026-12_mech_interp/atlas_summary.json`) proved cross-scene consensus **`r = 0.9261` (`A←V`)** (`b18.h02, b28.h27, b32.h31, b36.h54, b23.h50, b11.h51`) and **`r = 0.8803` (`V←A`)** (`b27.h01, b24.h29, b19.h33, b32.h16, b22.h22`).
  - `h3-platos-key Exp D` (`results/2026-12_platos_key_and_part2/exp_d_audio_xray_timeshift.json`) proved `V→A` causality peaks at **`B00–04 (0.315)`** and **`B25–34 (0.210/0.180)`**, and shifting video time by `±5 latents` (`±0.691 s`) physically moves audio impact peaks by `+0.45 to +0.70 s` (`-0.65 s` on `droneimpact`).
* **Mechanism (Two Continuous Controls, Zero Training):**
  1. **Bidirectional Sync Gain (`α_AV`, `α_VA`):** Scale cross-modal attention logits/mass strictly on those **~12 universal sync heads** inside `B00–04` & `B18–36`:
     - `α_AV > 1.0` (e.g. `1.2–1.6`): tighten foley impact timing & lip-sync lock under turbo distillation.
     - `α_AV → 0.0`: intentionally **decouple** audio from hard visual cuts/camera motion for clean voiceover narration or non-diegetic BGM that shouldn't glitch on cuts!
     - `α_VA > 1.0`: amplify audio-driven visual reaction (dance/beat cuts, vocal lip articulation).
  2. **Causal Audio-RoPE Micro-Offset (`Δt_a`):** Shift audio temporal RoPE coordinates by a fractional offset `Δt_a ∈ [-2, +2]` video frames (`[-83 ms, +83 ms]`) inside `B00–04 + B25–34` to pull chronically early/late turbo foley hits straight into frame-0 lock (`Sync0`).
* **Est. Cost:** ~30 min GPU (building directly on `code/comfy_nodes/h3_mech_interventions.py`'s `H3SyncHeadBooster`).
* **Falsifier:** On 10 impact + dialogue clips, verify `α_AV` monotonically controls `Sync0` correlation without spiking `CombPk` or `Click`, and `Δt_a = ±3` frames shifts measured onset lag in the predicted direction (`r ≥ 0.8`).

---

## `H2.3` — Audio-Stream `cProjCos` Counterfactual Verifier + Audio Reverse Q-Former

* **Grounding:**
  - `h3-platos-key Exp A` (`N=10`, `notes/2026-12_platos_key_and_accel/MORNING_REPORT_2026-12-14.md`) proved plain denoising MSE fails as a prompt judge (`orig_vs_blank = 4/10`), whereas conditional velocity projection cosine **`cProjCos = cos(v_pred − v_uncond, v_tgt − v_uncond)`** hit **`10/10` `orig_vs_blank`** and `9/10` `orig_vs_irrel`.
  - Stage 1B (`N=420`, `510,300` patches) proved H3's `B30–35` single-stream `txt_readout` is a **zero-training reverse Q-Former** (`3.92×` raw VAE `R²`).
* **Mechanism:**
  1. **Audio-Stream `cProjCos` Judge (`0` training):** Compute `cProjCos` strictly on `out.audio` across `σ ∈ [0.85, 0.70, 0.55, 0.35]`. Enables:
     - **Leave-one-clause-out acoustic attribution:** find which words in `overall_soundscape` / acting notes H3's audio branch actually obeys vs ignores!
     - **Fast best-of-`K` audio prompt/seed/dial reranking** in 1 forward pass per candidate (zero 25-step rollout).
  2. **Audio Reverse Q-Former (`Audio Latent → B30–35 → Qwen3-VL`):** Feed a real reference WAV's clean 32-ch audio latent + blank/neutral `32×32` video + dummy text into H3 and fit a closed-form FP64 Ridge map from `B30–35` audio/text readout → `Qwen3-VL` prompt embeddings. Recovers **what native H3 audio prompt describes any real WAV**, enabling surgical 1-clause edits on top of real recordings!
* **Est. Cost:** ~25 min GPU for Audio `cProjCos` calibration (`N=10` clips × 5 counterfactual audio arms: `orig`, `paraphrase`, `wrong_sfx`, `silent`, `blank`); ~1 GPU-hr for Audio Reverse Q-Former pilot on `32×32`.
* **Falsifier:** Audio `cProjCos` must score **`≥ 9/10`** on `orig_vs_blank` and **`≥ 8/10`** on `orig_vs_wrong_sfx` before being used as an automated selector.

---

## `H2.4` — *"Same Words, Different Acoustic Computation"* (Hidden Audio-Director Prefix in `Qwen3-VL`)

* **Grounding:** `KVDeck` (`h3-platos-key/docs/KVDECK_CROSS_POLLINATION.md §2.1`) + `Exp #1` (`tok0_rms = 213.0` bare vs `3.4` sliced — Token-0 sink MUST be preserved when slicing prefixes!).
* **Mechanism:** Prepend dense technical audio-production direction (mic proximity, dry room tone, breath cadence `>110 ms`, zero background music, dynamic headroom, transient crispness) **before** `[Shot 1] ...` inside `Qwen3-VL-32B` layers `0..49`, **slice off the prefix tokens while retaining Token-0 sink**, and feed identical `[L, 5120]` prompt tokens into H3.
* **Honest Caveat (from `Exp #1`):** On video physics, `harm_from_wrong` (`+0.00068`) was stronger than `help_vs_neutral` (`5/9`). On audio, hidden prefixes may prove strongest either for **negative exclusion** (imprinting *"no music / no reverb"* without cluttering H3's caption schema) or for **prosody priming** without triggering H3's babble reflex (where extra prompt words accidentally get spoken aloud!).
* **Est. Cost:** ~20 min GPU on `32×32` (`8` clips × `4` arms: `native`, `good_acoustic_prefix`, `wrong_acoustic_prefix`, `length_matched_neutral_prefix`).
* **Falsifier:** Must beat **both** `native` and `length_matched_neutral_prefix` on target acoustic metrics + Audio `cProjCos` across `≥ 6/8` clips with zero extra spoken babble.
