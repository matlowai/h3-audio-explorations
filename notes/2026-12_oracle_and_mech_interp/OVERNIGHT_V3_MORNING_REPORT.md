# Overnight v3 Single-GPU Grand Lab — Morning Report

- Started: `2026-12-04 02:10:23` · Finished: `2026-12-04 03:04:45`
- Showcase folder: `/mnt/weights/ai/datasets/h3_motion_clock_phase2/overnight_v3/MORNING_SHOWCASE`
- Errors logged: `30`

## Phase 1: Fast-DWD Pixel-Shift + Screened Poisson (Raw Uncompressed PNGs, All 32 Phases)

| Config | Raw Xmax / Ymax | 2-Shot Xmax / Ymax | 4-Shot Xmax / Ymax | Sharp (Raw → 2Sh → 4Sh) |
|---|---:|---:|---:|---:|
| `guitar_studio__s4242__d25_2shot` | 1.284 / 1.268 | 1.101 / 1.141 | — | 162 → 145 |

## Phase 2: Zero-Training `pi-H3 4st` × Stage-2 DeRoPE Variable-Clock

| Run | Time (vs Pika) | OutPSNR | Chunk17 | SharpErr | SlowMoFlow |
|---|---:|---:|---:|---:|---:|
| `bench_beach_volleyball_dive__s4242` | 127.2s (vs 178s) | 35.03 dB | 1.73 | 0.195 | 3.88 |
| `bench_cyber_kunoichi_katana__s4242` | 99.6s (vs 178s) | 33.09 dB | 3.09 | 0.190 | 16.76 |
| `bench_fantasy_huntress_arrow__s4242` | 131.1s (vs 178s) | 30.40 dB | 2.17 | 0.257 | 1.74 |
| `bench_neon_dance_hairwhip__s4242` | 128.6s (vs 178s) | 30.40 dB | 4.20 | 0.227 | 6.05 |
| `bench_pier_heldout_anchor__s4242` | 147.1s (vs 210s) | 35.87 dB | 2.22 | 0.067 | 1.37 |
| `bench_poolside_backflip_splash__s4242` | 130.7s (vs 178s) | 31.20 dB | 2.21 | 0.283 | 2.32 |
| `bench_rooftop_parkour_kick__s4242` | 127.0s (vs 176s) | 34.63 dB | 0.74 | 0.025 | 0.50 |
| `bench_supercar_drift_sparks__s4242` | 131.0s (vs 178s) | 32.91 dB | 4.54 | 0.136 | 10.43 |
| `sweep_S_h000_t85_tap00` | 153.7s | 33.09 dB | 3.09 | 0.190 | 16.76 |
| `sweep_S_h000_t92_tap20` | 98.9s | 33.00 dB | 8.90 | 0.173 | 16.32 |
| `sweep_S_h093_t95_tap00` | 141.1s | 32.97 dB | 41.29 | 0.185 | 14.92 |
| `sweep_S_h093_t95_tap20` | 85.4s | 32.82 dB | 23.51 | 0.171 | 14.04 |

## Phase 3: Base-H3 High-Sigma Start → `pi-H3 + DWD` Sync Lab (incl. English Broadway!)

| Run | Time | PQ | HNR | F0Jit | Sharp | Sync0 | Peak Sync |
|---|---:|---:|---:|---:|---:|---:|---:|
| `guitar_studio__s4242__H1_Base4of16_Cont_piH3_4st` | 146.2s | 7.69 | -0.4 dB | 7.2c | 62 | +0.004 | +0.179@+4f |
| `guitar_studio__s4242__H2_Base6of16_Cont_piH3_4st` | 152.2s | 7.68 | -0.4 dB | 7.4c | 53 | +0.180 | +0.180@+0f |

## Phase 4: Slimmed Low-VRAM `pi-H3 1.5` SVD Adapters

| Run | Disk Size | Time | PSNR vs Stock | Sharp | PQ | F0Jit |
|---|---:|---:|---:|---:|---:|---:|
| `anime_rain_nomusic__S1_r32_b46r64` | 0.951 GB | 26.5s | 10.19 | 204 | 6.03 | 45.3c |
| `anime_rain_nomusic__S2_r16_b46r32` | 0.837 GB | 26.5s | 10.17 | 184 | 5.82 | 52.4c |
| `anime_rain_nomusic__S3_r32_keepb49` | 1.213 GB | 25.7s | 12.14 | 96 | 6.23 | 10.5c |
| `anime_rain_nomusic__Stock_2.19GB` | 2.192 GB | 51.0s | None | 41 | 6.02 | 24.9c |
| `dialog_cafe__S1_r32_b46r64` | 0.951 GB | 37.5s | 11.12 | 375 | 5.21 | 23.0c |
| `dialog_cafe__S2_r16_b46r32` | 0.837 GB | 24.4s | 10.98 | 365 | 5.24 | 22.9c |
| `dialog_cafe__S3_r32_keepb49` | 1.213 GB | 38.2s | 13.22 | 294 | 5.71 | 21.9c |
| `dialog_cafe__Stock_2.19GB` | 2.192 GB | 24.2s | None | 271 | 5.50 | 24.1c |
| `guitar_studio__S1_r32_b46r64` | 0.951 GB | 49.8s | 9.47 | 218 | 6.43 | 10.8c |
| `guitar_studio__S2_r16_b46r32` | 0.837 GB | 47.5s | 9.47 | 245 | 6.27 | 8.6c |
| `guitar_studio__S3_r32_keepb49` | 1.213 GB | 49.5s | 11.92 | 150 | 6.94 | 8.9c |
| `guitar_studio__Stock_2.19GB` | 2.192 GB | 52.7s | None | 109 | 7.31 | 10.3c |

## Phase 5: Audio MFSR & 40 Hz Audio-VAE Lattice Audit

- **40 Hz Audio-VAE Boundary Click Ratios:** `{"01_base_25st_dense": {"n_clips": 8, "mean_40hz_boundary_ratio": 1.1412}, "06_pika_6st_dense": {"n_clips": 8, "mean_40hz_boundary_ratio": 1.2881}, "08_pih3_15_2st_dense": {"n_clips": 8, "mean_40hz_boundary_ratio": 1.191}, "16_pih3_2st_spark20_postbase": {"n_clips": 8, "mean_40hz_boundary_ratio": 1.1704}}`

| Scene | Single PQ / HNR / Fizz | MFSR PQ / HNR / Fizz |
|---|---:|---:|
| `broadway_english` | 7.67 / 7.8dB / -28.7dB | 7.62 / 9.8dB / -29.8dB |
| `dialog_cafe` | 7.01 / 10.1dB / -39.3dB | 6.27 / 10.0dB / -41.5dB |
| `guitar_studio` | 7.48 / 1.7dB / -18.5dB | 7.48 / 3.0dB / -21.5dB |

## Logged Errors

- `02:14:04` **P1/guitar_studio__s4242__d35_4shot**: `<urlopen error [Errno 111] Connection refused>`
- `02:14:04` **P1/guitar_studio__s4242__d45_2shot**: `<urlopen error [Errno 111] Connection refused>`
- `02:14:04` **P1/guitar_studio__s7771__d25_2shot**: `<urlopen error [Errno 111] Connection refused>`
- `02:14:04` **P1/guitar_studio__s7771__d35_2shot**: `<urlopen error [Errno 111] Connection refused>`
- `02:14:04` **P1/guitar_studio__s7771__d45_2shot**: `<urlopen error [Errno 111] Connection refused>`
- `02:14:04` **P1/tokyo_arch_grid__s4242__d30_4shot**: `<urlopen error [Errno 111] Connection refused>`
- `02:14:04` **P1/tokyo_arch_grid__s4242__d40_2shot**: `<urlopen error [Errno 111] Connection refused>`
- `02:14:04` **P1/tokyo_arch_grid__s7771__d30_2shot**: `<urlopen error [Errno 111] Connection refused>`
- `02:14:04` **P1/tokyo_arch_grid__s7771__d40_2shot**: `<urlopen error [Errno 111] Connection refused>`
- `02:14:04` **P1/anime_rain_nomusic__s4242__d30_2shot**: `<urlopen error [Errno 111] Connection refused>`
- `02:14:04` **P1/anime_rain_nomusic__s4242__d40_2shot**: `<urlopen error [Errno 111] Connection refused>`
- `02:14:04` **P1/dialog_cafe__s4242__d30_2shot**: `<urlopen error [Errno 111] Connection refused>`
- `02:48:20` **P3/guitar_studio__s4242__H3_Base5of16_Cont_piH3_2st**: `<urlopen error [Errno 111] Connection refused>`
- `02:48:20` **P3/guitar_studio__s7771__H1_Base4of16_Cont_piH3_4st**: `<urlopen error [Errno 111] Connection refused>`
- `02:48:20` **P3/guitar_studio__s7771__H2_Base6of16_Cont_piH3_4st**: `<urlopen error [Errno 111] Connection refused>`
- `02:48:20` **P3/guitar_studio__s7771__H3_Base5of16_Cont_piH3_2st**: `<urlopen error [Errno 111] Connection refused>`
- `02:48:20` **P3/dialog_cafe__s4242__H1_Base4of16_Cont_piH3_4st**: `<urlopen error [Errno 111] Connection refused>`
- `02:48:20` **P3/dialog_cafe__s4242__H2_Base6of16_Cont_piH3_4st**: `<urlopen error [Errno 111] Connection refused>`
- `02:48:20` **P3/dialog_cafe__s4242__H3_Base5of16_Cont_piH3_2st**: `<urlopen error [Errno 111] Connection refused>`
- `02:48:20` **P3/dialog_cafe__s7771__H1_Base4of16_Cont_piH3_4st**: `<urlopen error [Errno 111] Connection refused>`
- `02:48:20` **P3/dialog_cafe__s7771__H2_Base6of16_Cont_piH3_4st**: `<urlopen error [Errno 111] Connection refused>`
- `02:48:20` **P3/dialog_cafe__s7771__H3_Base5of16_Cont_piH3_2st**: `<urlopen error [Errno 111] Connection refused>`
- `02:48:20` **P3/broadway_english__s4242__GOLD_Base25_Spark20**: `<urlopen error [Errno 111] Connection refused>`
- `02:48:20` **P3/broadway_english__s4242__H1_Base4of16_Cont_piH3_4st**: `<urlopen error [Errno 111] Connection refused>`
- `02:48:20` **P3/broadway_english__s4242__H2_Base6of16_Cont_piH3_4st**: `<urlopen error [Errno 111] Connection refused>`
- `02:48:20` **P3/broadway_english__s4242__H3_Base5of16_Cont_piH3_2st**: `<urlopen error [Errno 111] Connection refused>`
- `02:48:20` **P3/broadway_english__s7771__GOLD_Base25_Spark20**: `<urlopen error [Errno 111] Connection refused>`
- `02:48:20` **P3/broadway_english__s7771__H1_Base4of16_Cont_piH3_4st**: `<urlopen error [Errno 111] Connection refused>`
- `02:48:20` **P3/broadway_english__s7771__H2_Base6of16_Cont_piH3_4st**: `<urlopen error [Errno 111] Connection refused>`
- `02:48:20` **P3/broadway_english__s7771__H3_Base5of16_Cont_piH3_2st**: `<urlopen error [Errno 111] Connection refused>`