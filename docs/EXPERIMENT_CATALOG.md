# MiniMax-H3 Audio Experiment Catalog (`2026-08-06` → `2026-12-14`)

Complete chronological ledger of all verified MiniMax-H3 audio experiments, measurements, and audits consolidated into this repository. Compact JSON/CSV data live in [`../results/`](../results/), primary lab reports in [`../notes/`](../notes/), scripts/nodes in [`../code/`](../code/), and heavy audio/video/latent archives on `/mnt/weights` (indexed in [`../results/HEAVY_MEDIA_MANIFEST.json`](../results/HEAVY_MEDIA_MANIFEST.json)).

---

## Summary Timeline Across 7 Eras

| Era | Dates | Workstream | Scale / Instrument | Local Notes & Telemetry |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `2026-08-06 → 08-10` | Dual-clock fix, `32×32` Voice Lab (`RTF 0.14`), babble/emotion/breath acoustics, Radio Drama, `driftmeter`, Interpretability Crossover | `volumedetect`, `driftmeter` (`17` unit tests, `breath_events >110ms`) | `notes/2026-08_foundations/` |
| **2** | `2026-08-09 → 09-05` | `H3AudioRecover` transient blunting & splice-click fix, Foley vs Jerk, `ComfyUI-H3-AudioRefine` frozen cache, `kvfp4s` FP4 `exact_av_rows` fix, `#15988` voice-follow | `transient_probe.py`, `foley_onset_baseline.py` (`2000` shift null), `probe_fp4_audio_segments.py` | `notes/2026-08_precision_and_foley/`, `results/2026-08_a6_precision/` |
| **3** | `2026-09-06 → 10-30` | Village Zero TTS Bakeoff (H3 vs Fish-S2-Pro / VoxCPM2 / MOSS-TTS) & Pika `non_diegetic_music: N/A` suppression | `72` H3 candidates (`qwen3_asr` WER, `ecapa-voxceleb`), LUFS spectrograms | `notes/2026-09_tts_bakeoff/`, `results/2026-09_village_zero_tts/` |
| **4** | `2026-11-26` | LFM3-Omni Multimodal AV Graft (design + dataset scout; text-only night-1 fit) | Proposal in `musubi-tuner/docs/h3_lfm3_graft/` | Referenced externally |
| **5** | `2026-12-01 → 12-04` | Pre-audit Pika waves (audited Dec 2) → Calibrated `audio_meter_v2` `N=20` Oracle Lab (`360` 720p FLACs), Interleaved/Multi-Rate A/V Sync, Audio MFSR & 40 Hz click audit | Gate 1 `11/11`, Gate 2 `N=20` (`f0_jit p=0.0004`), `18` arms × `20` clips | `notes/2026-12_oracle_and_mech_interp/`, `results/2026-12_oracle_and_sync/` |
| **6** | `2026-12-04 → 12-10` | Universal 50×56 A↔V Sync Head Atlas, `pi-H3` `B36–49` CKA cliff, Interventions & 3-Seed Causal Ablation + SFX Gate, DeTangle `Exp 6` 3-Modality AdaLN MI & `Exp 43/44` LTX-2.5 Audio Dial | `N=4` scenes atlas (`r=0.926/0.880`), `N=12`/arm 3-seed + SFX gate, `8` H3 LoRAs, `192` LTX-2.5 AV clips | `results/2026-12_mech_interp/`, `results/2026-12_detangle_adaln_and_ltx25/` |
| **7** | `2026-12-13 → 12-14` | Plato's Key Stage 2A `Exp D` `V→A` Causal Block X-Ray (`B00–04` & `B25–34`) + `±5` Latent Time-Shift Sync & Native 720p Acceleration Bakeoff | `3` impact clips × 10 windows + `±5` lat shift; `35`-arm WAV+MP4 bakeoff (AnyFlow2, LiteCa, Spark, Sol, SLA) | `notes/2026-12_platos_key_and_accel/`, `results/2026-12_platos_key_and_part2/` |

---

## Key Verified Quantitative Tables

### 1. `32×32` Dark-Frame Audio-Only Speed & Turbo Sweep (`2026-08-09`, RTX PRO 6000)
* **Speed (warm, `5.17 s` clip, ~562 tokens):** Base 25-step = **`2.49 s`** (`RTF 0.48`, `2.1×` RT); LightX2V 4-step Turbo = **`0.70 s`** (`RTF 0.14`, **`7.4×` RT**); cold load ~`17 s`.
* **LightX2V Turbo Audio Sweep vs Base 25-step:** `5 steps @ 0.5` = best balance (`mid 300–3000 Hz = -1.4 dB`, upper `-0.2 dB`); `4 steps @ 0.8` = tinny midrange scoop (`-4.1 dB`, upper `+1.5 dB`); `7–8 steps` collapses midrange `-8 to -10 dB`.
* **Duration / Babble Curve (`4` seeds/length, 8-word line):** `2.33 s` = `0/4`, `3.75 s` (`90f`, sweet spot) = `0/4`, `5.17 s` = `1/4`, `6.58 s` = `2/4`; containment prompt clauses cut voiced babble ~`3×` (`2.96 s → 0.92 s`).
* **Emotion Discrimination:** High arousal moves pitch/level/tilt (rage `+118 Hz` / `+126 Hz` range; terror `+115 Hz` / `-6.0 dB` / `+17.5` tilt); low arousal (contempt vs exhaustion) separates cleanly on **`driftmeter.breath_events` (`>110 ms`)** — neutral `0`, contempt `1–2` long events (`≤300 ms`), exhaustion spread across the line.

### 2. Village Zero TTS Bakeoff (`2026-09-06`, `18` rows, `results/2026-09_village_zero_tts/metrics.csv`)

| Family | Valid / Cand | Median WER | Rows `>0.25` WER | Speaker Cos vs Ref (`ecapa`) | Speaker Cos vs Own Neutral | Warm RTF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **MiniMax-H3 (`ref2va` 30st, `32×32`)** | `65/72` | `0.000` | **`4` (#1)** | `0.802` (`N=20`) | **`0.957` (#1)** | `4.752` *(GPU1)* |
| Fish-Audio-S2-Pro | `72/72` | `0.000` | `8` | **`0.810`** (`N=20`) | `0.903` | `0.380` *(GPU0)* |
| VoxCPM2 | `54/54` | `0.000` | `6` | `0.618` (`N=15`) | `0.704` | **`0.168`** *(GPU0)* |
| MOSS-TTS-v2-sft-dpo | `166/168` | `0.000` | `19` | `0.539` (`N=64`) | `0.629` | `0.492` *(GPU0)* |

*(Cross-GPU RTFs not like-for-like; `audio_ref_keep` sweep blocked at `1.0`.)*

### 3. Calibrated `N = 20` Native 720p Audio & Sparsity Oracle (`2026-12-03`, `results/2026-12_oracle_and_sync/results_gpu0_oracle.json`)
*5 seeds × 4 strata (`dialog_cafe`, `broadway_vocal`, `guitar_studio`, `action_blade_rain`), pre-AAC lossless `32 kHz` FLAC normalized to `-23 LUFS` via `audio_meter_v2.py` (Gate 1 `11/11`, Gate 2 `f0_jit p=0.0004`):*

| Arm (`N = 20`, Native 720p `1280×704 × 124f`) | Wall (s) | `AB_PQ` ↑ | `PraatHNR` ↑ | `F0Jit_c` ↓ | `CombPk` ↓ | `StCorrM` | `Click` ↓ | Paired Wilcoxon Verdict (`N=20`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `01_base_25st_dense` | 471.1 | 7.005 | 5.90 dB | 8.10c | 3.41 | 0.783 | 6.06 | Gold Dense Oracle |
| **`02_base_25st_spark20`** | **258.4** | **7.037** | **6.05 dB** | **8.22c** | 3.67 | 0.772 | 6.52 | **Free `1.82×` speedup** (NS vs Dense, `p=0.26–0.93`) |
| `04_base_25st_sol_t10` | 274.9 | **7.229** | 5.16 dB | 8.48c | 3.61 | 0.742 | 6.15 | #1 `AB_PQ` (`1.71×` speedup) |
| `12_base_25st_sol_t15_probe_db` | 303.2 | 7.062 | 5.66 dB | 8.08c | 3.52 | 0.749 | 6.58 | Probe dense blocks `32,34-35,38-43` lifts HNR **`+0.70 dB (p=0.030)`** |
| `13_base_25st_sol_t15_sink_off` | 250.4 | 6.870 | 5.01 dB | 9.66c | 3.49 | **0.609** | 5.78 | Sinks OFF **collapses stereo (`-0.130, p<0.0001`)** |
| `06_pika_6st_dense` | 134.8 | 6.967 | 6.25 dB | 8.28c | **4.22** | **0.926** | 6.50 | Metallic comb-ring + mono collapse |
| `07_pih3_15_4st_dense` | 82.3 | 6.419 | 2.72 dB | 11.11c | 3.43 | 0.722 | 6.96 | Dull `BW95 = 1557 Hz` |
| `08_pih3_15_2st_dense` | 48.5 | 6.771 | 3.09 dB | **16.38c** | 3.32 | 0.767 | 7.14 | High F0 wobble + thin HNR |
| **`14_pih3_2st_postbase20_d065`** | 84.2 | 6.985 | 4.32 dB | **10.51c** | 3.38 | 0.752 | 7.40 | Cuts F0 **`-5.87c (p<0.0001)`**, HNR **`+1.23 dB (p=0.0056)`** |
| **`16_pih3_2st_spark20_postbase`** | **63.4** | 6.888 | 4.27 dB | **11.03c** | 3.38 | 0.758 | 7.55 | **`7.4×` faster than Dense**; F0 **`-5.36c (p=0.0003)`** |
| `17_pika_6st_temprys_audtaper` | 141.1 | 6.904 | **7.56 dB** | **6.45c** | 3.70 | 0.953 | 6.09 | Cuts Pika F0 **`-1.83c (p=0.007)`**, HNR `+1.31 dB`; still mono |
| `18_pika_6st_postbase20_d065` | 176.1 | **7.104** | 4.27 dB | 10.44c | **3.47** | **0.830** | 8.00 | Kills Pika Comb **`-0.74 (p=0.004)`**, un-collapses mono **`-0.096 (p=0.0001)`** |

### 4. Mechanistic X-Ray, 3-Seed Ablation + SFX Gate & DeTangle / Plato's Key (`2026-12-04 → 12-14`)
* **Universal 50×56 Sync Heads (`atlas_summary.json`, `N=4` scenes):** Cross-scene consensus **`r = 0.9261` (`A←V`)** (`b18.h02, b28.h27, b32.h31, b36.h54, b23.h50, b11.h51`) and **`r = 0.8803` (`V←A`)** (`b27.h01, b24.h29, b19.h33, b32.h16, b22.h22`).
* **`pi-H3` Audio Divergence Cliff:** Audio CKA stays `0.95–1.00` through `B00–B32`, plunges to `0.59` across **`B36–B49`** (`aud_relL2 = 0.91` at `B47`).
* **3-Seed Ablation (`results_h3_3seed_ablation.json`, `N=12`/arm) & SFX Gate (`results_h3_sfx_gate.json`):** `I10_Raw2st_Polish14_d80` (`PQ 6.998, F0 11.93c, HNR 4.06 dB`) beat `I9b/I9e` (`BaseTail46`) overall because `BaseTail46` collapsed broadband non-harmonic SFX (`action_blade_rain`: `PQ 6.68 → 5.17`, `HNR -0.02 → -7.85 dB`), whereas light polish without `BaseTail46` (`I12`, `d=0.30`) preserved SFX (`PQ 6.52, HNR -0.33 dB`).
* **DeTangle `Exp 6` (`exp6_h3_weight_mi.json`, 8 H3 Turbo LoRAs):** Late blocks (`B28–49`) collapse to `PR = 1.00–1.02` (`99.8%` Rank-1) and lock onto AdaLN strictly **`video (0.45–0.54) > text (0.33–0.42) > audio (0.21–0.29)`**.
* **DeTangle `Exp 43/44` (`exp44_ltx25_2d_audio_summary.json`, LTX-2.5 22B AV, `N=12` OOD):** First live audio-stream basin dial — `B36/40/44` audio-only steering produced a **`3.52 dB` locked-seed acoustic dial** (`-25.63` vs `-29.15 dB`) with minimal visual drift (`DINO 1.52, LumD 0.26`).
* **Plato's Key `Exp D` (`exp_d_audio_xray_timeshift.json`, `N=3` clips):** Swapping ONLY video tokens per 5-block window shifts audio velocity bimodally at **`B00–04 (0.3154)`** and **`B25–29 (0.2097) / B30–34 (0.1796)`**, falling to **`0.0141` in `B45–49`**. Shifting video `±5 latents` (`±0.691 s`) shifts audio impact peaks by `+0.45 to +0.70 s` (`-0.65 s` on `droneimpact`).
* **Part-2 Native 720p Bakeoff (`part2_accel_benchmark_results.json`, single-seed Katana/Lighthouse):** `AnyFlow 2.0 4st + Spark k20` (`52.6 s`, `6.67×`) hit `HNR 5.1 dB, Comb 2.29`; `LiteCa FE8/N5` (`1.91–2.30×`) preserved audio while `FE6/N4` dropped Katana `HNR +2.7 → -3.0 dB`; `SLA prot_aud=F` spiked Harsh `-8.7 → +13.1`, Comb `2.44 → 3.06`, and collapsed `StCorrM 0.89 → 0.62`.
