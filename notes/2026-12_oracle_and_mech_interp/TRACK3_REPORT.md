# Wave 8B: Track 3 Closed-Form Per-Channel RYS Gate (DeTangle v0.3 §7.8)

## Closed-Form Channel Alignment Diagnostics (4 Calibration Prompts, Block 32)

- Matched `(prompt, sigma)` steps: **12**, hidden dim `D = 5376` (**24 KB** total gate size)
- **Video-Temporal `Δh_rys` vs `(h_base - h_pika)`:** `37.9%` positive channels, mean cos `-0.0439` (`p10=-0.229`, `p90=+0.138`), ridge non-neg mean `0.079`
- **Audio `Δh_rys` vs `(h_base - h_pika)`:** `2.3%` positive channels, mean cos `-0.4034` (`p10=-0.617`, `p90=-0.159`), ridge non-neg mean `0.005`

## All 6 Prompts × 2 Seeds (12 clips/arm)

| Arm | N | Time | `dy_hf` | `jerk` | `sharp` | `HNR_dB` | `Purity` | `F0_jit` | `HF_fizz` | `AV_r` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_stock_pika` | 12 | 30.3s | 0.114 | 0.277 | 236.3 | 5.95 | 0.725 | 21.2c | -40.4 | +0.240 |
| `02_scalar_temprys_025_020` | 12 | 31.9s | 0.059 | 0.277 | 230.5 | 6.40 | 0.735 | 20.1c | -40.1 | +0.277 |
| `03_track3_gate_nonneg_norm25` | 12 | 31.7s | 0.087 | 0.271 | 231.5 | 6.06 | 0.710 | 18.2c | -39.7 | +0.248 |
| `04_track3_gate_nonneg_raw` | 12 | 31.8s | 0.092 | 0.281 | 233.7 | 5.78 | 0.701 | 17.4c | -39.6 | +0.240 |
| `05_track3_gate_signed_raw` | 12 | 32.0s | 0.100 | 0.285 | 231.4 | 5.27 | 0.691 | 18.4c | -39.5 | +0.244 |
| `06_track3_gate_plus_svd_nomlp` | 12 | 32.4s | 0.074 | 0.298 | 221.5 | 5.74 | 0.723 | 21.9c | -39.9 | +0.272 |

## Strictly Held-Out Unseen Prompts (`dialog_emotional`, `guitar_riff`, 4 clips/arm)

| Arm | N | Time | `dy_hf` | `jerk` | `sharp` | `HNR_dB` | `Purity` | `F0_jit` | `HF_fizz` | `AV_r` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_stock_pika` | 4 | 30.1s | 0.022 | 0.259 | 260.9 | 8.94 | 0.848 | 31.0c | -31.7 | +0.212 |
| `02_scalar_temprys_025_020` | 4 | 32.1s | 0.025 | 0.252 | 245.4 | 10.20 | 0.882 | 28.7c | -32.7 | +0.286 |
| `03_track3_gate_nonneg_norm25` | 4 | 32.1s | 0.026 | 0.266 | 234.3 | 8.44 | 0.835 | 29.7c | -32.9 | +0.261 |
| `04_track3_gate_nonneg_raw` | 4 | 32.1s | 0.022 | 0.257 | 247.8 | 8.00 | 0.819 | 27.1c | -31.9 | +0.230 |
| `05_track3_gate_signed_raw` | 4 | 32.1s | 0.022 | 0.271 | 240.5 | 6.45 | 0.781 | 25.2c | -31.0 | +0.228 |
| `06_track3_gate_plus_svd_nomlp` | 4 | 32.1s | 0.023 | 0.268 | 223.8 | 8.37 | 0.843 | 33.1c | -32.2 | +0.254 |

## Strictly Held-Out Unseen Seed (`s7771`, 6 clips/arm)

| Arm | N | Time | `dy_hf` | `jerk` | `sharp` | `HNR_dB` | `Purity` | `F0_jit` | `HF_fizz` | `AV_r` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_stock_pika` | 6 | 30.4s | 0.126 | 0.298 | 223.2 | 7.26 | 0.758 | 19.6c | -39.7 | +0.198 |
| `02_scalar_temprys_025_020` | 6 | 31.8s | 0.052 | 0.293 | 210.8 | 6.95 | 0.757 | 20.3c | -39.7 | +0.221 |
| `03_track3_gate_nonneg_norm25` | 6 | 31.8s | 0.067 | 0.286 | 215.6 | 6.58 | 0.744 | 13.0c | -38.8 | +0.229 |
| `04_track3_gate_nonneg_raw` | 6 | 31.8s | 0.118 | 0.289 | 216.2 | 6.57 | 0.733 | 17.3c | -39.6 | +0.211 |
| `05_track3_gate_signed_raw` | 6 | 32.1s | 0.134 | 0.300 | 211.6 | 5.64 | 0.718 | 18.4c | -39.0 | +0.214 |
| `06_track3_gate_plus_svd_nomlp` | 6 | 32.4s | 0.075 | 0.316 | 202.6 | 6.49 | 0.751 | 17.8c | -39.3 | +0.272 |
