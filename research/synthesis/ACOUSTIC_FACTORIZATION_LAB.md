# DSP-Generated Acoustic Factorization Laboratory (`H15`)

> **Inspiration:** [*Where Does Timbre Hide? Localizing Speaker Information in Speech Signals*](https://arxiv.org/abs/2610.29150) (`2026-10-21`) used WORLD source-filter decomposition, frequency filtering, phase/magnitude manipulation, and a 45-listener study to pinpoint where speaker identity lives (`1–8 kHz` spectral magnitude & vocal-tract spectral envelope for human perception; `>8 kHz` for machine speaker ID; compact shallow SSL layers).

---

## Why DSP Contrastive Pairs Beat Text-Prompt Contrastive Pairs

When you build acoustic `Dials` or `DeTangle` LoRAs from prompt pairs like *"warm voice"* vs. *"bright voice"*, changing a single adjective simultaneously shifts words, cadence, room ambience, pitch, mic proximity, and background music — entangling the extracted activation vector.

In the **Acoustic Factorization Laboratory**, we start from the **exact same clean studio recording** (identical speaker, words, timing, and performance) and apply **calibrated single-factor DSP transforms** before encoding both versions through H3's `AudioVAE` (`32 kHz` → `40 Hz` `[32, 2, A]`) and probing all 50 DiT blocks across `σ_a ∈ {0.90, 0.70, 0.50, 0.30, 0.10, 0.001}`!

---

## Ten Controlled Single-Factor Contrastive Axes

| Acoustic Factor | Clean DSP Pair Construction (`x_clean` vs `x_mod`) | Ground-Truth Verifier Metric | Target `DeTangle` / `Dial` Product |
| :--- | :--- | :--- | :--- |
| **1. Brightness / Spectral Tilt** | Linear-phase shelving EQ / `±3, ±6 dB/oct` spectral tilt pivot at `1 kHz` | `BW95`, spectral centroid, Zwicker Sharpness | Warm ↔ Bright tonal balance dial |
| **2. Room Size (`RT60`)** | Convolve with measured Room Impulse Responses (`dry booth` vs `small room 0.3s` vs `hall 1.8s`, loudness-matched) | `RT60`, `MTF / STI`, `NISQA Coloration` | Dry ↔ Reverberant room size dial |
| **3. Distance (`DRR`)** | Sweep Direct-to-Reverberant Ratio (`+12 dB` close-mic → `0 dB` → `-6 dB` distant) on fixed RIR | `DRR`, early-to-late energy (`C50`) | Close-mic ↔ Distant perspective dial |
| **4. Stereo Width (`M/S`)** | Mid-Side matrix scaling (`S × 0.0` mono → `1.0` native → `1.8` wide) + subtle Haas decorrelation | 4-band `StCorr`, `M/S` energy ratio, mono-sum loss | Mono ↔ Wide soundstage dial |
| **5. Vocal Timbre (Formant Envelope)** | **WORLD** vocoder spectral-envelope warp (`±8%, ±15%` vocal tract length) **holding F0 contour & timing bit-identical!** | `ECAPA-TDNN` / `WavLM` speaker cosine (while `F0` diff ≈ `0`) | **Pure voice timbre subspace** (`H3.4`, `H15`) |
| **6. Delivery / Prosody** | **WORLD** F0 shift/contour compression + WSOLA/phase-vocoder tempo & energy contour modulation **holding spectral envelope identical!** | `F0` mean/range, voiced duration, `driftmeter.breath_events` | **Pure delivery subspace** orthogonal to speaker identity |
| **7. Background Noise** | Additive calibrated noise stems (pink, cafe chatter, wind, street hum) at `SNR = {∞, +20, +10, +3, 0 dB}` | `DNSMOS BAK`, `NISQA Noisiness`, Demucs residual ratio | **Hard Background Noise Suppressor / Injector** (`H3.1`) |
| **8. Dynamics / Punch** | Controlled broadband compression (`1:1` vs `4:1` vs `10:1` limiter, `-23 LUFS` matched) | Crest Factor, `PLR`, `PSR`, `LRA` | Dynamic punch ↔ Broadcast-compressed dial |
| **9. Nonlinear Distortion** | Known memoryless soft-clipping (`tanh`), hard clipping, `H2/H3` tube shaper, and high-order fuzz | Order-resolved `THD`, `SMPTE IMD`, `GedLee G_m`, Zwicker Roughness | **Anti-Distortion / Cleanliness direction** |
| **10. Spatial Position (`ITD/ILD`)** | Convolve mono dry source with **binaural / KEMAR HRTF** impulses (`-60°, -30°, 0°, +30°, +60°` azimuth) | GCC-PHAT `ITD`, band-wise `ILD`, L/R crosstalk | **Direct Stereo Panning / Spatial Positioning dial** |

---

## Experimental Workflow & Cross-Talk Verification Matrix

1. **Stage 1 — `32`-Ch Audio-VAE Linear Separability Map (`~10 min` GPU, Zero DiT):**
   - Pass all 10 DSP factor pairs through `encode_audio_mode → decode_audio` (`benchmarks/SYNTHETIC_VAE_AND_DIT_TEST_BENCH.md`).
   - Fit linear probes predicting each factor's continuous parameter from `[32, 2, A]` latents — immediately revealing which factors survive the DAC/BigVGAN bottleneck cleanly and which suffer codec leakage (e.g. does `H3 AudioVAE` preserve KEMAR `ITD/ILD` azimuth?).
2. **Stage 2 — 50-Block H3 DiT Factor Localization Atlas (`~45 min` GPU at `32×32`):**
   - Run clean vs. DSP-modified latent pairs through all 50 H3 blocks across `σ_a` and map the **50 × 10 factor-sensitivity heatmap** (where does timbre peak vs room reverb vs stereo width vs background noise?).
3. **Stage 3 — `DeTangle` Orthogonal Compilation & Held-Out Cross-Talk Matrix:**
   - For each factor $f$, solve closed-form `DeTangle` A-side surgery with $X_t = \Delta_{\text{factor } f}$ and $X_c = \{\text{video tokens} \cup \text{all other 9 acoustic factors}\}$, compiling **10 orthogonal `<500 KB` zero-hook Kohya audio dials**!
   - **Falsifier:** On held-out unseen speakers/scenes, compute the **10 × 10 intervention cross-talk matrix** (steering factor $i$ across `[-1, +1]` must move verifier $i$ monotonically `|ρ| ≥ 0.85` while keeping off-diagonal factor drift `< 15%` of diagonal move!).
