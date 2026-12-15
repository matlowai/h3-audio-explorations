# Overnight GPU-1 Research Suite — Morning Report (`2026-12-14`)

- **Total suite runtime (post Exp #1):** `78.3 min` on GPU 1 (`RTX PRO 6000 Blackwell Max-Q`, GPU 0 untouched).
- **Heavy media outputs (MP4 / WAV / JPG strips):** `/mnt/weights/ai/platos_key_h3_pilot/overnight_20261214`
- **Compact JSON telemetry:** `/mnt/work/AI/h3-platos-key/results/overnight_2026-12-14`

---

## 1. Exp #1 Completed Audit (`Same Words, Different Computation`, `N=9` Physics Clips)
| Contrast (positive = lower MSE for candidate) | Mean Gain | Wins / 9 |
|---|---:|---:|
| `help_vs_neutral` | `-0.000036` | `5/9` |
| `harm_from_wrong` | `+0.000677` | `5/9` |
| `wrong_minus_correct` | `+0.000641` | `6/9` |
| `help_vs_native` | `-0.000195` | `3/9` |
| `help_vs_blank` | `-0.002585` | `0/9` |

## 2. Exp #B — H3 DiT Block-30 Source-Sink Audit (`dit_b30` `p999=1435`, `max=2861`)
- Spatial/temporal sink audit: `count > 1000 = 54`, `by_temporal_slot = [19, 14, 21]`, `border_frac = 0.148`, `corner_frac = 0.000`.
| Target | Baseline HE `R²` | `src_filter_p995` HE `R²` | `src_rms_clamp_p995` HE `R²` | `src_unit_rms_norm` HE `R²` |
|---|---:|---:|---:|---:|
| `vit_emb` | `+0.1013` | `+0.1005` | `+0.1012` | `+0.0988` |
| `vit_ds0` | `+0.2835` | `+0.2827` | `+0.2834` | `+0.2791` |
| `vit_ds1` | `+0.1527` | `+0.1518` | `+0.1525` | `+0.1500` |
| `vit_ds2` | `+0.1174` | `+0.1167` | `+0.1174` | `+0.1150` |

## 3. Exp #A — H3 Prompt-Ranking Judge Calibration (`N=10` Clips × 5 Arms × 4 Sigmas)
| Comparison | FM MSE Wins / 10 | FM MSE Mean Gain | `cProjCos` Wins / 10 | `cProjCos` Mean Gain |
|---|---:|---:|---:|---:|
| `orig_vs_cf` | `5/10` | `+0.000281` | `7/10` | `+0.00311` |
| `para_vs_cf` | `6/10` | `+0.000071` | `3/10` | `-0.00189` |
| `orig_vs_irrel` | `9/10` | `+0.004598` | `9/10` | `+0.03586` |
| `orig_vs_blank` | `4/10` | `-0.000228` | `10/10` | `+0.13103` |
| `orig_vs_para` | `5/10` | `+0.000210` | `9/10` | `+0.00500` |

## 4. Exp #D — Stage 2A `V → A` Causal Block X-Ray & Video Time-Shift Sync
- Mean audio velocity `rel_L2` shift when swapping ONLY video tokens inside each 5-block window:
  - `B00-04: 0.3154`, `B05-09: 0.1099`, `B10-14: 0.1578`, `B15-19: 0.1530`, `B20-24: 0.1499`, `B25-29: 0.2097`, `B30-34: 0.1796`, `B35-39: 0.1067`, `B40-44: 0.0654`, `B45-49: 0.0141`
| Clip | Base Peak (s) | `+5 lat` Peak (s) | `Δ(+5)` | `-5 lat` Peak (s) | `Δ(-5)` | Wrong-Clip Peak (s) |
|---|---:|---:|---:|---:|---:|---:|
| `p5b_bottlebreak` | `0.47` | `1.18` | `+0.70` | `0.72` | `+0.25` | `1.62` |
| `p5b_windowcrash` | `0.53` | `1.18` | `+0.65` | `1.27` | `+0.75` | `1.62` |
| `p5b_droneimpact` | `1.18` | `1.62` | `+0.45` | `0.53` | `-0.65` | `1.62` |

## 5. Exp #C — Zero-Training Damped RYS Mid-Block Loop (`B20–36, α=0.20, σ ≥ 0.80`) on 4 Physics Clips
| Clip | MAD vs Base (`/255`) | Jerk Ratio (`RYS/Base`) | Sharpness Ratio (`RYS/Base`) |
|---|---:|---:|---:|
| `physics_dropped_glass_v001` | `10.06` | `0.947` | `1.071` |
| `physics_braking_coffee_v001` | `41.08` | `1.106` | `1.233` |
| `physics_bath_overflow_v001` | `21.93` | `1.255` | `1.378` |
| `physics_pour_two_glasses_v001` | `42.52` | `0.951` | `0.995` |

## 6. Exp #E — Exp #1 Real Rendered 4-Arm Visual Check (`864×480 × 73f`, `20` steps, `seed=42`)
| Clip | `MAD(C, A)` | `MAD(C, D)` | `MAD(C, E)` | `MAD(D, E)` | `MAD(E, A)` |
|---|---:|---:|---:|---:|---:|
| `physics_ice_skillet_v001` | `25.42` | `27.74` | `26.38` | `19.78` | `20.10` |
| `physics_hourglass_v001` | `27.73` | `15.08` | `20.88` | `16.21` | `26.56` |
