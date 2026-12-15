# Morning Report Part 2 — Native 720p (`1280×704`) MiniMax-H3 Acceleration Bakeoff (2026-12-14)

All fresh runs executed on **GPU 1 (`RTX PRO 6000 96 GiB`)** at native **`1280×704`** with identical seeds/prompts matched to **existing Pika H3 Flex MP4s on disk** (zero Pika re-runs). Every metric is reported in isolation.

- **Codec parity note:** Fresh runs save both **lossless 32 kHz float32 WAV** (pure model audio quality, reported in Sparse/LiteCa tables) AND **AAC MP4** (codec-matched apples-to-apples comparison against existing Pika MP4s in the Pika tables).
- **Contact strips:** `/mnt/weights/ai/platos_key_h3_pilot/overnight_part2_20261214/strips`

## 1. AnyFlow 2.0 (4-step T2VA & Ref2VA) vs Existing Pika H3 Flex (6-step) & Base H3 (20-step) — Codec-Matched MP4 Audio

### 1a. Katana Action + Transient Steel-Clash Audio (`1280×704`, `124f`, `seed=20261117`)
| Variant | Steps | DiT (s) | Speedup | Peak VRAM (MiB) | Vid PSNR | Vid SSIM | Sharp (Lap) | Motion |d1| | Jerk Max | SpecSNR (dB) | HNR (dB) | WinTHD (%) | Ref SI-SNR | Harsh 2-5k | Fizz 6-16k | BW95 (Hz) | Comb | StCorrM | Click |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pika Flex 6st (existing MP4)** | 6 | — | — | — | — | — | 56.42 | 0.0033 | 0.1081 | 16.0 | 6.9 | 500.0 | — | 12.5 | 5.6 | 9820 | 2.99 | 0.98 | 31.8 |
| Base FL2VA 20st Dense | 20 | 351.1 | 1.00× | 31634 | 14.36 | 0.372 | 34.13 | 0.0039 | 0.0783 | 36.5 | 2.7 | — | -63.4 | 25.4 | -9.5 | 6305 | 2.53 | 0.90 | 16.1 |
| AnyFlow2 T2VA 4st Dense | 4 | 71.5 | 4.91× | 37632 | 15.69 | 0.552 | 50.90 | 0.0069 | 0.2013 | 10.0 | -0.5 | — | -5.1 | -10.1 | -6.9 | 9258 | 2.17 | 0.91 | 27.7 |
| AnyFlow2 Ref2VA 4st (T2VA) | 4 | 71.5 | 4.91× | 57658 | 14.22 | 0.447 | 16.57 | 0.0077 | 0.2839 | 28.8 | 2.1 | — | -8.9 | 24.4 | -5.0 | 8953 | 2.65 | 0.80 | 19.9 |
| AnyFlow2 T2VA 4st + Spark k20 | 4 | 52.6 | 6.67× | 37624 | 16.33 | 0.543 | 46.62 | 0.0041 | 0.1011 | 17.5 | 5.1 | — | 3.8 | -11.0 | -12.2 | 8602 | 2.29 | 0.91 | 43.5 |
| AnyFlow2 T2VA 4st + Sol tau=1.0 | 4 | 48.1 | 7.29× | 37632 | 16.69 | 0.568 | 38.99 | 0.0060 | 0.1534 | 12.6 | 0.5 | — | 2.3 | -1.3 | -2.4 | 9680 | 2.27 | 0.91 | 72.1 |

### 1b. Lighthouse Dusk + Surf/Wind Audio (`1280×704`, `73f`, `seed=1234`)
| Variant | Steps | DiT (s) | Speedup | Peak VRAM (MiB) | Vid PSNR | Vid SSIM | Sharp (Lap) | Motion |d1| | Jerk Max | SpecSNR (dB) | HNR (dB) | WinTHD (%) | Ref SI-SNR | Harsh 2-5k | Fizz 6-16k | BW95 (Hz) | Comb | StCorrM | Click |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pika Flex 6st (existing MP4)** | 6 | — | — | — | — | — | 28.05 | 0.0050 | 0.0172 | 15.9 | -5.9 | — | — | -10.0 | -14.1 | 4758 | 2.79 | 0.95 | 3.3 |
| Base FL2VA 20st Dense | 20 | 170.8 | 1.00× | 29296 | 13.99 | 0.541 | 55.90 | 0.0071 | 0.0285 | 20.7 | -5.6 | — | -37.0 | -11.8 | -17.4 | 2602 | 2.91 | 0.62 | 3.9 |
| AnyFlow2 T2VA 4st Dense | 4 | 35.2 | 4.85× | 34128 | 19.13 | 0.738 | 48.48 | 0.0071 | 0.0271 | 21.3 | -1.3 | — | 3.8 | -12.9 | -17.2 | 1359 | 2.43 | 0.72 | 3.2 |
| AnyFlow2 Ref2VA 4st (T2VA) | 4 | 35.4 | 4.83× | 54154 | 17.35 | 0.693 | 22.58 | 0.0065 | 0.0244 | 20.9 | -5.4 | — | 6.1 | -13.3 | -18.6 | 1992 | 2.88 | 0.54 | 3.1 |

## 2. FL Image Pairs (First+Last Keyframes) & Reference Images (`Ref2VA`) — `FL2VA` vs `Ref2VA` vs Existing Pika

| Case / Variant | Steps | DiT (s) | 1st-Fr PSNR | 1st-Fr SSIM | Last-Fr PSNR | Last-Fr SSIM | Ref LabCos | Ref MaxSSIM | Sharp (Lap) | Motion |d1| | SpecSNR (dB) | HNR (dB) | WinTHD (%) | BW95 (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train: **Pika I2VA 6st (existing)** | 6 | — | 33.94 | 0.944 | 60.00 | 1.000 | — | — | 28.70 | 0.0232 | 33.0 | -3.4 | — | 3539 |
| Train: **Pika Ref2VA 6st (existing)** | 6 | — | — | — | — | — | 0.928 | 0.942 | 27.78 | 0.0223 | 30.4 | -2.4 | — | 3562 |
| Train: Base FL2VA 20st (FL-Pair) | 20 | 464.2 | 34.28 | 0.947 | 34.35 | 0.945 | — | — | 23.75 | 0.0214 | 40.5 | -5.0 | — | 1945 |
| Train: AnyFlow2 T2VA 4st (I2VA 1st) | 4 | 99.0 | 33.27 | 0.941 | — | — | — | — | 30.90 | 0.0243 | 40.8 | -0.9 | — | 1031 |
| Train: AnyFlow2 T2VA 4st (FL-Pair) | 4 | 98.0 | 33.10 | 0.939 | 32.69 | 0.936 | — | — | 38.31 | 0.0237 | 41.2 | -1.1 | — | 1242 |
| Train: Base Ref2VA 20st (Ref1) | 20 | 434.2 | — | — | — | — | 0.877 | 0.932 | 16.72 | 0.0246 | 37.2 | -4.5 | — | 2133 |
| Train: AnyFlow2 Ref2VA 4st (Ref1) | 4 | 91.7 | — | — | — | — | 0.905 | 0.929 | 16.82 | 0.0218 | 35.6 | -3.4 | — | 1711 |
| Train: AnyFlow2 Ref2VA 4st (FL-as-2Ref) | 4 | 105.8 | 31.29 | 0.927 | 9.35 | 0.357 | 0.895 | 0.671 | 19.24 | 0.0216 | 40.8 | -3.3 | — | 1734 |
| Katana: AnyFlow2 T2VA 4st (FL-Pair) | 4 | 90.6 | 30.82 | 0.929 | 29.71 | 0.914 | — | — | 87.01 | 0.0043 | 31.2 | 6.0 | 83.6 | 7312 |
| Katana: AnyFlow2 Ref2VA 4st (FL-as-2Ref) | 4 | 90.3 | 29.86 | 0.929 | 30.20 | 0.925 | 0.940 | 0.931 | 37.55 | 0.0151 | 26.6 | 1.3 | — | 7148 |
| Swordsman: Base Ref2VA 20st (2-Ref) | 20 | 395.0 | — | — | — | — | 0.017 | 0.258 | 4.73 | 0.0265 | 8.1 | -5.0 | — | 8039 |
| Swordsman: AnyFlow2 Ref2VA 4st (2-Ref) | 4 | 83.5 | — | — | — | — | 0.023 | 0.266 | 7.45 | 0.0188 | 10.5 | -6.4 | — | 6258 |
| Swordsman: AnyFlow2 T2VA 4st (FL-Pair) | 4 | 90.3 | 12.44 | 0.762 | 13.97 | 0.653 | 0.196 | 0.710 | 72.77 | 0.0168 | 9.4 | -4.8 | — | 8555 |

## 3. Official `LiteCa` (Low-Rank AdaLN Caching + TTC) vs Dense Base H3 — Lossless Pre-AAC WAV Audio

| Variant | Steps | DiT (s) | Speedup | Peak VRAM (MiB) | Vid PSNR | Vid SSIM | Sharp (Lap) | Motion |d1| | Jerk Max | SpecSNR (dB) | HNR (dB) | WinTHD (%) | Ref SI-SNR | Harsh 2-5k | Fizz 6-16k | BW95 (Hz) | Comb | StCorrM | Click |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Katana Dense 20st (ref) | 20 | 351.1 | 1.00× | 31634 | 14.36 | 0.372 | 34.13 | 0.0039 | 0.0783 | 34.6 | 2.7 | — | -63.7 | 25.3 | -7.7 | 6891 | 2.52 | 0.90 | 16.8 |
| Katana LiteCa FE8/N5/O1+TTC (20st) | 20 | 181.4 | 1.94× | 37183 | 27.10 | 0.867 | 27.57 | 0.0037 | 0.0927 | 37.6 | 5.6 | — | 1.3 | 30.8 | -4.5 | 7664 | 3.11 | 0.93 | 21.5 |
| Katana LiteCa FE6/N4/O1+TTC (20st) | 20 | 163.4 | 2.15× | 37183 | 26.79 | 0.857 | 27.29 | 0.0039 | 0.0324 | 36.9 | -3.0 | — | -0.8 | 30.3 | -4.6 | 7055 | 3.10 | 0.90 | 13.1 |
| Lighthouse Dense 20st (ref) | 20 | 170.8 | 1.00× | 29296 | 13.99 | 0.541 | 55.90 | 0.0071 | 0.0285 | 19.4 | -5.7 | — | -35.2 | -11.7 | -16.3 | 2977 | 2.84 | 0.61 | 3.0 |
| Lighthouse LiteCa FE8/N5/O1+TTC (20st) | 20 | 89.6 | 1.91× | 32502 | 26.78 | 0.845 | 56.16 | 0.0073 | 0.0304 | 17.9 | -5.0 | — | 0.1 | -10.7 | -16.4 | 3797 | 2.84 | 0.57 | 3.0 |
| Lighthouse Dense 30st (paper ref) | 30 | 243.9 | 1.00× | 29051 | 13.74 | 0.535 | 52.36 | 0.0071 | 0.0273 | 19.2 | -4.8 | — | -37.5 | -12.7 | -16.6 | 2250 | 2.83 | 0.65 | 3.1 |
| Lighthouse LiteCa FE8/N5/O1+TTC (30st) | 30 | 106.0 | 2.30× | 32502 | 26.76 | 0.854 | 60.32 | 0.0078 | 0.0321 | 18.1 | -6.2 | — | 5.3 | -11.1 | -15.8 | 3773 | 2.88 | 0.55 | 3.3 |

## 4. Isolated Sparse Attention Bakeoff (Spark-Attn vs Sol-Attn vs H3SLAAttention vs Dense) — Lossless Pre-AAC WAV Audio

### 4a. Katana `1280×704`, `124f`, `20` steps (`seed=20261117`, ~35.5k packed tokens)
| Variant | Steps | DiT (s) | Speedup | Peak VRAM (MiB) | Vid PSNR | Vid SSIM | Sharp (Lap) | Motion |d1| | Jerk Max | SpecSNR (dB) | HNR (dB) | WinTHD (%) | Ref SI-SNR | Harsh 2-5k | Fizz 6-16k | BW95 (Hz) | Comb | StCorrM | Click |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense BF16 SDPA (oracle) | 20 | 351.1 | 1.00× | 31634 | 14.36 | 0.372 | 34.13 | 0.0039 | 0.0783 | 34.6 | 2.7 | — | -63.7 | 25.3 | -7.7 | 6891 | 2.52 | 0.90 | 16.8 |
| Dense INT8 Sage-class | 20 | 280.6 | 1.25× | 31397 | 28.04 | 0.882 | 34.64 | 0.0038 | 0.1097 | 30.7 | 0.8 | — | 2.8 | 24.1 | -3.5 | 6961 | 2.42 | 0.90 | 15.1 |
| **Spark-Attn Fidelity (k=0.20, rew=T)** | 20 | 243.0 | 1.44× | 31634 | 15.36 | 0.576 | 19.58 | 0.0019 | 0.0269 | 9.3 | 5.7 | — | -24.8 | -10.0 | -5.4 | 9352 | 2.41 | 0.89 | 40.5 |
| **Spark-Attn Speed (k=0.10, rew=T)** | 20 | 222.9 | 1.58× | 31397 | 14.29 | 0.544 | 14.62 | 0.0021 | 0.0262 | 5.7 | -0.7 | — | -27.3 | -8.5 | -1.8 | 9680 | 2.45 | 0.95 | 37.3 |
| Spark-Attn Ablation (k=0.20, rew=F) | 20 | 230.8 | 1.52× | 31397 | 16.53 | 0.597 | 20.83 | 0.0041 | 0.0983 | 6.8 | -5.5 | — | -31.9 | -3.6 | 1.6 | 10570 | 2.43 | 0.94 | 47.9 |
| Sol-Attn (tau=1.0, block tail) | 20 | 219.0 | 1.60× | 31397 | 16.31 | 0.585 | 24.09 | 0.0041 | 0.0773 | 8.2 | -2.4 | — | -18.1 | -5.0 | 0.1 | 9539 | 2.43 | 0.90 | 19.0 |
| Sol-Attn (tau=1.3, block tail) | 20 | 212.7 | 1.65× | 31397 | 16.19 | 0.547 | 24.89 | 0.0055 | 0.0926 | 7.8 | 1.0 | — | -25.2 | -5.6 | -1.4 | 9398 | 2.41 | 0.87 | 33.5 |
| H3SLAAttention (s=0.90, prot_aud=T) | 20 | 216.2 | 1.62× | 31397 | 14.15 | 0.594 | 13.67 | 0.0016 | 0.0226 | 10.2 | -2.3 | — | -3.7 | -8.7 | -7.8 | 7242 | 2.44 | 0.89 | 13.6 |
| H3SLAAttention (s=0.90, prot_aud=F ablation) | 20 | 212.2 | 1.65× | 31397 | 14.21 | 0.586 | 13.93 | 0.0022 | 0.0413 | 19.8 | 3.2 | — | -3.8 | 13.1 | 1.3 | 7734 | 3.06 | 0.62 | 11.2 |

### 4b. Lighthouse 2nd-Scene Sparse Validation (`1280×704`, `73f`, `20` steps, `seed=1234`)
| Variant | Steps | DiT (s) | Speedup | Peak VRAM (MiB) | Vid PSNR | Vid SSIM | Sharp (Lap) | Motion |d1| | Jerk Max | SpecSNR (dB) | HNR (dB) | WinTHD (%) | Ref SI-SNR | Harsh 2-5k | Fizz 6-16k | BW95 (Hz) | Comb | StCorrM | Click |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense BF16 SDPA (oracle) | 20 | 170.8 | 1.00× | 29296 | 13.99 | 0.541 | 55.90 | 0.0071 | 0.0285 | 19.4 | -5.7 | — | -35.2 | -11.7 | -16.3 | 2977 | 2.84 | 0.61 | 3.0 |
| **Spark-Attn Fidelity (k=0.20, rew=T)** | 20 | 135.2 | 1.26× | 29296 | 18.68 | 0.751 | 45.94 | 0.0067 | 0.0270 | 15.8 | -5.6 | — | 11.4 | -11.6 | -14.1 | 3938 | 2.79 | 0.60 | 3.0 |
| Sol-Attn (tau=1.0, block tail) | 20 | 121.7 | 1.40× | 29051 | 18.60 | 0.737 | 38.20 | 0.0063 | 0.0254 | 18.9 | -4.5 | — | 10.8 | -12.7 | -16.5 | 2203 | 2.81 | 0.62 | 3.1 |

## 5. Kernel & Cache Dispatch Verification (Zero Silent Fallbacks)

- `katana_af2_t2va_4step_sol_tau1p0`: sparse_calls=200, dense_calls=0, errors=0
- `katana_af2_t2va_4step_spark_k20`: sparse_calls=200, dense_calls=0, errors=0
- `katana_base20_dense_int8_sage`: sparse_calls=1000, dense_calls=0, errors=0
- `katana_base20_liteca_fe6n4`: LiteCa anchors=9/20, cached=11/20
- `katana_base20_liteca_fe8n5`: LiteCa anchors=10/20, cached=10/20
- `katana_base20_sla_s90_noprot`: sparse_calls=1000, dense_calls=0, errors=0
- `katana_base20_sla_s90_prot`: sparse_calls=1000, dense_calls=0, errors=0
- `katana_base20_sol_tau1p0`: sparse_calls=1000, dense_calls=0, errors=0
- `katana_base20_sol_tau1p3`: sparse_calls=1000, dense_calls=0, errors=0
- `katana_base20_spark_k10`: sparse_calls=1000, dense_calls=0, errors=0
- `katana_base20_spark_k20`: sparse_calls=1000, dense_calls=0, errors=0
- `katana_base20_spark_k20_norew`: sparse_calls=1000, dense_calls=0, errors=0
- `lighthouse_base20_liteca_fe8n5`: LiteCa anchors=10/20, cached=10/20
- `lighthouse_base20_sol_tau1p0`: sparse_calls=1000, dense_calls=0, errors=0
- `lighthouse_base20_spark_k20`: sparse_calls=1000, dense_calls=0, errors=0
- `lighthouse_base30_liteca_fe8n5`: LiteCa anchors=12/30, cached=18/30
