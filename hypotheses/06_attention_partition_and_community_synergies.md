# Track 6 Hypotheses — Exact LSE Attention Partitioning, Multi-Take, & Community H3 Synergies (`H25`–`H40`)

Synthesizes direct code-level mechanisms from [Alex240z/ComfyUI-Multi-Take-Audio](https://github.com/Alex240z/ComfyUI-Multi-Take-Audio), [fblissjr/ComfyUI-h3-explorations](https://github.com/fblissjr/ComfyUI-h3-explorations), [Adudeguyman/ComfyUI-H3-AudioRefine](https://github.com/Adudeguyman/ComfyUI-H3-AudioRefine), [loading-awesome/MiniMax-H3-Swift](https://github.com/loading-awesome/MiniMax-H3-Swift), [xyzDist `re-gen_audio.json`](https://github.com/xyzDist/ComfyUI_Share_Files/blob/main/re-gen_audio.json), [Deveraux-Parker/minimax-h3-voice-api](https://github.com/Deveraux-Parker/minimax-h3-voice-api), and [Brioch/ComfyUI-MiniMaxH3-Preview](https://github.com/Brioch/ComfyUI-MiniMaxH3-Preview). All proposed combinations are **untested** until run locally.

---

## Foundational Engine & Cross-Validation

### `H37` — Unified Exact-LSE Attention Partition Engine *(Foundational)*
* **Sources:** [Alex240z `multi_take_audio_patch.py`](https://github.com/Alex240z/ComfyUI-Multi-Take-Audio/blob/main/multi_take_audio_patch.py#L394-L552) + [Fred Bliss `lse_surgery.py`](https://github.com/fblissjr/ComfyUI-h3-explorations/blob/main/steering/lse_surgery.py) · Full design in [`../research/synthesis/UNIFIED_ATTENTION_AND_DAW_ARCHITECTURE.md`](../research/synthesis/UNIFIED_ATTENTION_AND_DAW_ARCHITECTURE.md).
* **Mechanism:** Single composable attention policy engine over MiniMax-H3's single-stream `Q/K/V` using exact log-sum-exp (`LSE`) merging with per-partition, per-block, per-head, and per-sigma gain schedules — preventing custom-node monkeypatch collisions while unifying Multi-Take, `H3FrozenVideoCache`/`AVCache`, `ClauseVolume`, `AudioRefRouter`, `Soundwich` entity routing, and Sync-Head controls.

### `H25` — Cross-Validate Fred Bliss's Causal Sync-Head Atlas Against Ours *(Very High)*
* **Source:** [`../research/synthesis/SYNC_HEAD_CROSS_VALIDATION.md`](../research/synthesis/SYNC_HEAD_CROSS_VALIDATION.md) (`4/6` forward `A←V` overlap `B18.H02, B23.H50, B28.H27, B36.H54`; `2/5` reverse `V←A` overlap `B22.H22, B32.H16`; **`B23.H50` sole shared bidirectional hub in BOTH labs!**).
* **Mechanism:** 5-arm ablation (Intersection vs MatlowAI vs Fred vs Union vs Matched-Layer Random Control) across Base 25st, Pika 6st, `pi-H3 2st`, and AnyFlow 2.0 4st.

---

## Fast Video Context, Multi-Take & Best-of-`N` Audio

### `H26` — Fuse `Alex240z` Multi-Take Audio With `Adudeguyman` `H3FrozenVideoCache` *(Very High)*
* **Mechanism:** Reuse ONE frozen video context cache (`hidden`/`kv` or `AVCache` residuals) to generate **`N = 4–8` parallel/sequential audio refinement takes** (`reroll_audio_only` or mid-trajectory `take_0_coupled`) at a fraction of single-clip cost — included directly as **Arm H** in our First 8-Arm Audio Repair Bakeoff (`benchmarks/BENCHMARK_TRAJECTORIES.md`)!

### `H38` — Best-of-`N` Multi-Take Audio Generation With Automatic Acoustic Judging *(Very High)*
* **Mechanism:** Generate `N = 4–8` alternative stereo audio takes alongside ONE shared video (`H26`), rank them automatically with `audio_meter_v2` / `v3` + Audio `cProjCos` (`H2.3`) + `WER` (zero video re-renders!), and auto-select the highest-scoring take.
* **Falsifier:** On `N=20` clips, Best-of-4 shared-video selection must deliver a statistically significant (`p < 0.01`) jump in `AB_PQ`, `F0Jit`, and `Sync0` at `<1.35×` single-take wall time.

### `H39` — Multi-Take Dialogue / Foley / Music Stem Generation With Causal Source Isolation *(Very High)*
* **Mechanism:** Use `Alex240z` Multi-Take rows with independent per-take prompts (`take 0` = dialogue, `take 1` = diegetic foley, `take 2` = ambience/music, `take 3` = combined mix) + `Soundwich` quiet carriers / `ClauseVolume` isolation (`H32`) so stems lock to the exact same video timing while remaining independently mixable.

### `H27` — Selective Visual-Token Compression for Audio Generation *(Very High)*
* **Sources:** [xyzDist `re-gen_audio.json`](https://github.com/xyzDist/ComfyUI_Share_Files/blob/main/re-gen_audio.json) (`0.5×` latent downscale = `75%` fewer video tokens) + our `DeTangle Exp 69` operator lesson.
* **Critical Nuance (`Exp 69` Cross-Check):** In `Exp 69`, `bilinear(z)` video-latent *upscaling* baked `16×16` checkerboard into *output pixels*. Here, downscaled video is **read-only audio context** (output video stays untouched). We test **three** visual-context compressors head-to-head:
  1. `xyzDist` raw `0.5× / 0.25×` bilinear video-latent downscale (`Arms E / F` in the 8-Arm Bakeoff),
  2. Clean pixel-downscaled `VAE.encode(Lanczos(vid, 0.5×))` (staying strictly on-manifold!),
  3. **ROI-Selective Compression (New!):** Keep high-causal-value video tokens (SAM-3 / `H3JerkOracle` **mouth, hands, and colliding objects**) at **full `1×` resolution** while pooling static background tokens `4×–16×` — targeting `>80%` video token reduction with zero lip-sync or foley-timing loss!

### `H30` — Separate Audio Cache Veto & `Exp D` Adaptive Block Refresh *(Very High)*
* **Source:** [MiniMax-H3-Swift `PERFORMANCE_GUIDE.md`](https://github.com/loading-awesome/MiniMax-H3-Swift/blob/main/docs/PERFORMANCE_GUIDE.md) (`lip-sync 0.664 → 0.783` via audio cache veto) + our `Part 2` `LiteCa FE6/N4` HNR drop (`+2.7 → -3.0 dB`).
* **Mechanism:** Add an explicit audio-stream residual drift veto inside `LiteCa` and `H3FrozenVideoCache`, paired with our `Exp D` 5-tier block refresh schedule (`B00–04` & `B25–34` high-priority; `B45–49` independent audio).

---

## Sampling Schedules, Latent Frequency Geometry & Artifact Onset

### `H29` — Decoupled Audio Conditioning Sigma vs. Solver Integration Sigma *(Very High)*
* **Source:** [Alex240z/H3-ImageSigmaFix](https://github.com/Alex240z/H3-ImageSigmaFix)
* **Mechanism:** Expose four independent knobs: `(σ_a_solve, σ_a_cond_adaln, σ_v_solve, σ_v_cond_adaln)` — directly distinguishing whether turbo audio degradation stems from **numerical ODE step size** vs. **distorted AdaLN timestep conditioning** (strictly experimental; must check for off-manifold distortion on our `T2` bench).

### `H35` — Intermediate Waveform Decoding & Artifact-Onset Mapping *(Very High)*
* **Source:** [Brioch/ComfyUI-MiniMaxH3-Preview](https://github.com/Brioch/ComfyUI-MiniMaxH3-Preview)
* **Mechanism:** The exact audio counterpart of `DeTangle Exp 70` Probe 2 (`x0_pred` birth-of-threading filmstrip): decode `x0_pred_audio(s)` through BigVGAN at **every step `s = 0..N`** across Base 25st, Pika 6st, AnyFlow2 4st, and `pi-H3 2st`, and plot `F0Jit(s)`, `PraatHNR(s)`, `CombPk(s)`, `StCorrM(s)`, `BW95(s)`, and `Zwicker Roughness(s)` vs. `σ_a(s)`! Pinpoints the **exact step and sigma where metallic comb-ring, mono collapse, and pitch wobble are born** (~15 min GPU!).

### `H28` & `H36` — Audio Latent Decoder Jacobian Atlas (`H36`) & Spectral Hybrid Sampling (`H28`) *(High)*
* **Source:** [Alex240z/ComfyUI-SpectralHybridSampler](https://github.com/Alex240z/ComfyUI-SpectralHybridSampler)
* **Important Catch:** An FFT across H3's `40 Hz` latent time axis does **not** directly map to acoustic waveform frequency (high latent-time variation ≠ high audio kHz).
* **Mechanism:** First compute **`H36`** — the empirical sensitivity / Jacobian mapping between H3's `[32, 2, A]` latent channels + temporal-FFT bands and decoded acoustic bands (envelope, pitch/tonal core, transients, HF fizz, stereo `L−R` side). Then build **`H28`**: deterministic Euler integration on the envelope/timing/tonal basis + variance-preserving fresh stochastic LCM refresh strictly on artifact-prone residual components!

---

## Direct Reference Control, Clause Volume, Rolling Voice Memory & Acoustic Motion Clock

### `H31` — Dynamic Audio-Reference Release + `DeTangle` Timbre Isolation *(High)*
* **Source:** [fblissjr `audio_ref_router.py`](https://github.com/fblissjr/ComfyUI-h3-explorations/blob/main/audio_ref_router.py)
* **Mechanism:** Combine Fred's depth-split reference routing, selective reference noising, and **mid-sampling physical removal of timing/melody reference tokens** with our **DSP-supervised `DeTangle` timbre projection (`H15`/`H3.4`)** to overcome Fred's Dec 7 pure-H3 metallic-timbre / background-leakage barrier.

### `H32` — `ClauseVolume` Exact LSE Prompt-Clause Gain + Activation `Dials` *(High)*
* **Source:** [fblissjr `lse_surgery.py`](https://github.com/fblissjr/ComfyUI-h3-explorations/blob/main/steering/lse_surgery.py)
* **Mechanism:** Pair continuous LSE key-gain sliders (`m_dialogue`, `m_soundscape`, `m_music`, `m_ref_audio`, `m_sfx`) with orthogonalized activation-space `Dials` (`H2.1`/`H15`) — comparing attention-routing control vs. residual-stream control on identical locked-seed prompts (`T3`/`T6`).

### `H33` — Synthetic `40 Hz` `SoundCues` as an Acoustic Motion Clock for DeRoPE / TrueClock *(High)*
* **Source:** [fblissjr `sound_cues.py`](https://github.com/fblissjr/ComfyUI-h3-explorations/blob/main/sound_cues.py)
* **Mechanism:** Synthesize timed procedural impulses (footsteps, impacts, drum beats snapped to `40 Hz` / 3-frame `24 fps` multiples, padded with a quiet ambience floor so digital silence doesn't mute the room!), inject as `audio_condition` islands to anchor visual action beats, then release mid-sampling so H3 renders natural foley — testing whether an **acoustic clock** stabilizes fast choreography alongside DeRoPE / `K=3` TrueClock!

### `H34` & `H40` — Rolling Latent Voice Identity Memory (`H34`) Filtered by `DeTangle` (`H40`) *(High)*
* **Source:** [Deveraux-Parker/minimax-h3-voice-api](https://github.com/Deveraux-Parker/minimax-h3-voice-api) (rolling up-to-10 s latent voice memory).
* **Mechanism:** Sweep rolling memory length (`1 s, 2.5 s, 5 s, 10 s`) measuring identity (`ECAPA`), delivery drift, room acoustics, and noise buildup (`H34`), then apply our DSP-trained `DeTangle` timbre-vs-ambience projection (`H15`/`H3.4`) to the carried latent memory so long-form voice chains retain **exact speaker identity without accumulating room reverb, background noise, or `h3-long-video-research` audio drone** (`H40`)!
