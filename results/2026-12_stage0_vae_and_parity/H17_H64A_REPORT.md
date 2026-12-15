# Stage-0 `H17` + `H64a` — Zero-DiT MiniMax-H3 Audio-VAE Electroacoustic Ceiling Report

> **Checkpoint:** `/mnt/weights/ai/model-packages/minimax/minimax-h3/vae/minimax_h3_audio_vae_fp32.safetensors` · **Device:** `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` · **Sample Rate:** `32,000 Hz` stereo (`40 Hz` latent stride `800`) · **Wall Time:** `6.0 s`
> **Raw JSON:** [`h17_h64a_audio_vae_ceiling.json`](h17_h64a_audio_vae_ceiling.json)

---

## 1. S1 — Pure Sine Ladder (`-6 dBFS`): Codec THD, SINAD & 40 Hz Stride Sidebands (`FP32` vs `BF16`)

| Freq | `FP32` THD% (`dB`) | `FP32` H2 / H3 (`dB`) | `FP32` SINAD (`dB`) | `FP32` 40 Hz SB (`dB`) | `BF16` THD% (`dB`) | `BF16` SINAD (`dB`) | `BF16` 40 Hz SB (`dB`) |
|---|---:|---|---:|---:|---:|---:|---:|
| **100Hz** | `2.057%` (`-33.74`) | `-34.33` / `-43.58` | **`32.34 dB`** | `-41.99` | `1.407%` (`-37.03`) | `34.6 dB` | `-47.71` |
| **440Hz** | `0.156%` (`-56.13`) | `-56.47` / `-67.89` | **`42.47 dB`** | `-43.12` | `0.266%` (`-51.51`) | `40.61 dB` | `-42.4` |
| **1000Hz** | `0.381%` (`-48.38`) | `-48.39` / `-91.82` | **`42.34 dB`** | `-46.19` | `0.413%` (`-47.68`) | `37.33 dB` | `-38.83` |
| **4000Hz** | `1.141%` (`-38.86`) | `-38.86` / `-93.74` | **`19.56 dB`** | `-21.37` | `1.564%` (`-36.12`) | `17.99 dB` | `-19.31` |
| **10000Hz** | `0.000%` (`-240.0`) | `None` / `None` | **`-14.95 dB`** | `-5.04` | `0.000%` (`-240.0`) | `-14.49 dB` | `-3.26` |

### S1 Level Linearity Sweep (`1 kHz`: `-24 → -1 dBFS`)

| Input Level | `FP32` Gain Err (`dB`) | `FP32` THD (`dB`) | `FP32` SINAD (`dB`) | `BF16` Gain Err (`dB`) | `BF16` SINAD (`dB`) |
|---|---:|---:|---:|---:|---:|
| **-24dBFS** | `+0.085` | `-55.46` | `45.69 dB` | `+0.229` | `40.58 dB` |
| **-12dBFS** | `+0.123` | `-62.5` | `45.59 dB` | `+0.051` | `40.72 dB` |
| **-6dBFS** | `-0.554` | `-48.38` | `42.34 dB` | `-0.183` | `37.33 dB` |
| **-1dBFS** | `-0.835` | `-46.79` | `42.37 dB` | `-0.713` | `39.5 dB` |

---

## 2. S2/S3/S4 — Intermodulation Distortion (SMPTE, 32k-CCIF, 32-Tone Multitone MTDR)

| Test | Metric | `FP32` | `BF16` |
|---|---|---:|---:|
| **S2 SMPTE IMD** (`60 Hz + 7 kHz`, 4:1) | IMD% (`dB`) | **`115.219%` (`1.23 dB`)** | `80.945%` (`-1.84 dB`) |
| **S3 CCIF (`6.5 + 7.5 kHz`)** | Total IMD% (`dB`) / `1 kHz` D2 | **`4.528%` (`-26.88 dB`)** / `-55.53 dB` | `4.484%` (`-26.97 dB`) / `-52.79 dB` |
| **S3 CCIF (`11 + 12 kHz`)** | Total IMD% (`dB`) / `1 kHz` D2 | **`82.404%` (`-1.68 dB`)** / `-48.51 dB` | `48.089%` (`-6.36 dB`) / `-45.67 dB` |
| **S4 32-Tone Multitone** (`40 Hz–14 kHz`) | Broadband **MTDR (`dB`)** | **`2.66 dB`** | `2.56 dB` |
| **S4 Sub-Band MTDR** (`LF / Mid / HF`) | `dB` | `11.89 / -0.0 / -21.45` | `11.52 / -0.02 / -21.12` |

---

## 3. S5/S6/S7/S8 — Frequency Response, Transients, Stereo Phase & MTF

| Test | Metric | `FP32` | `BF16` |
|---|---|---:|---:|
| **S5 Farina ESS** (`30 Hz–15 kHz`) | `SI-SDR` / `MR-STFT` | `6.89 dB` / `2.1207` | `6.98 dB` / `3.7788` |
| **S5 Frequency Flatness** | `100 Hz–12 kHz` p-p / `14 kHz` / `15 kHz` | `11.992 dB` / `-22.518 dB` / `-22.651 dB` | `12.114 dB` / `-22.287 dB` / `-22.204 dB` |
| **S6 Transients** (`313 ms` walk) | Peak Err / 40 Hz Phase Spread / Pre-Ring | `-8.25 dB` / `4.97 dB` / `-52.44 dB` | `-8.26 dB` / `5.00 dB` / `-50.08 dB` |
| **S7 Stereo Isolation & Phase** | `L→R` Isol / Anti-Phase Null / `StCorr` | `87.47 dB` / `-2.35 dB` / `-0.26418` | `59.72 dB` / `-2.32 dB` / `-0.26053` |
| **S7 Spatial `ITD` / `ILD`** | `ITD` err (`μs`) / `ILD` err (`dB`) | `-500.0 μs` / `+0.176 dB` | `+0.0 μs` / `+0.227 dB` |
| **S8 MTF Ratio** (`2 / 4 / 10 Hz`) | Modulation preservation (`1.0` = ideal) | `0.9603 / 0.9944 / 0.9891` | `0.9664 / 0.9978 / 0.9933` |

---

## 4. S10 + `H64a` — Self-Noise Floor, `t ≈ 20 ms` Edge Step & Pre-Roll / Reflect-Pad Mitigations (`FP32`)

| Signal & Mode | `0–20 ms` (`dBFS`) | `20–100 ms` (`dBFS`) | Steady (`dBFS`) | **Edge Step (`0–20` vs Steady)** | **Step (`20–100` vs `0–20`)** | `40 Hz` Click Ratio |
|---|---:|---:|---:|---:|---:|---:|
| `digital_silence` / **`raw`** | `-95.14` | `-96.62` | `-97.03` | **`+1.89 dB`** | `-1.48 dB` | `0.859` |
| `digital_silence` / **`latent_reflect_2f_50ms`** | `-79.75` | `-93.39` | `-97.03` | **`+17.28 dB`** | `-13.64 dB` | `0.8762` |
| `digital_silence` / **`latent_reflect_4f_100ms`** | `-73.01` | `-87.33` | `-97.03` | **`+24.02 dB`** | `-14.32 dB` | `0.8685` |
| `digital_silence` / **`preroll_zero_2f_50ms`** | `-96.79` | `-96.72` | `-97.03` | **`+0.24 dB`** | `+0.07 dB` | `0.8724` |
| `digital_silence` / **`preroll_zero_4f_100ms`** | `-96.68` | `-96.96` | `-97.03` | **`+0.35 dB`** | `-0.28 dB` | `0.8662` |
| `digital_silence` / **`preroll_reflect_4f_100ms`** | `-96.68` | `-96.96` | `-97.03` | **`+0.35 dB`** | `-0.28 dB` | `0.8662` |
| `dither_minus70dbfs` / **`raw`** | `-72.6` | `-71.74` | `-71.63` | **`-0.97 dB`** | `+0.86 dB` | `1.14` |
| `dither_minus70dbfs` / **`latent_reflect_2f_50ms`** | `-69.15` | `-71.88` | `-71.63` | **`+2.48 dB`** | `-2.73 dB` | `1.1353` |
| `dither_minus70dbfs` / **`latent_reflect_4f_100ms`** | `-68.09` | `-71.15` | `-71.63` | **`+3.54 dB`** | `-3.06 dB` | `1.1449` |
| `dither_minus70dbfs` / **`preroll_zero_2f_50ms`** | `-71.84` | `-71.64` | `-71.62` | **`-0.22 dB`** | `+0.20 dB` | `1.1352` |
| `dither_minus70dbfs` / **`preroll_zero_4f_100ms`** | `-71.81` | `-71.68` | `-71.63` | **`-0.18 dB`** | `+0.13 dB` | `1.1442` |
| `dither_minus70dbfs` / **`preroll_reflect_4f_100ms`** | `-72.24` | `-71.58` | `-71.63` | **`-0.61 dB`** | `+0.66 dB` | `1.1362` |
| `room_tone_minus30dbfs` / **`raw`** | `-46.36` | `-41.67` | `-43.73` | **`-2.63 dB`** | `+4.69 dB` | `0.9573` |
| `room_tone_minus30dbfs` / **`latent_reflect_2f_50ms`** | `-44.26` | `-42.6` | `-43.73` | **`-0.53 dB`** | `+1.66 dB` | `0.966` |
| `room_tone_minus30dbfs` / **`latent_reflect_4f_100ms`** | `-43.74` | `-42.74` | `-43.73` | **`-0.01 dB`** | `+1.00 dB` | `0.9674` |
| `room_tone_minus30dbfs` / **`preroll_zero_2f_50ms`** | `-45.93` | `-41.83` | `-43.73` | **`-2.20 dB`** | `+4.10 dB` | `0.9617` |
| `room_tone_minus30dbfs` / **`preroll_zero_4f_100ms`** | `-45.89` | `-41.8` | `-43.73` | **`-2.16 dB`** | `+4.09 dB` | `0.9607` |
| `room_tone_minus30dbfs` / **`preroll_reflect_4f_100ms`** | `-46.15` | `-42.22` | `-43.72` | **`-2.43 dB`** | `+3.93 dB` | `0.961` |
