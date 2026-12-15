# MiniMax-H3 Lab Handoff & Rehydration Brief (`2026-12-03`)

> **Purpose:** Self-contained rehydration document for any future agent session (Antigravity, Claude Code, Codex) picking up Dylan's MiniMax-H3 **Stage-2 DeRoPE Variable-Clock** and **Audio / Attention-Sparsity Oracle** research.
> Written as a strict post-audit follow-up to [`docs/H3_ANTIGRAVITY_REVIEW_2026-12-02.md`](H3_ANTIGRAVITY_REVIEW_2026-12-02.md). Every claim below is backed by calibrated meters, exact sample sizes (`N`), paired Wilcoxon `p`-values, and direct visual/frame diagnostics.

---

## 1. Executive TL;DR (State as of `2026-12-03 23:00 EST`)

| Workstream | GPU | Status | Headline Finding |
| :--- | :--- | :--- | :--- |
| **Track A: Stage-2 DeRoPE Variable-Clock** | GPU 1 (Max-Q) | **100% DONE** (`224` clips, `N = 24`/arm, GPU 1 idle) | 1. **All 4 trained HF LoRAs lose to zero-training `K=3`** across 8 strictly non-training scenes × 3 unseen seeds (`p < 0.001` on 3/4, NS on 1/4).<br>2. **1-line 5-token VAE chunk-alignment fix in `h3_prog_window.py` (`10_Track7_ChunkAligned_v3`)** fixed the `pier` `+45.1` white-halo flash (`45.10 → 0.70`) and achieved **`OutPSNR = 32.73 dB` (`+20.52 dB, p < 0.001`)**, **`OutSSIM = 0.911`**, **tied-#1 lowest `AllChunk17 = 2.44`**, zero LoRA.<br>3. **Reel pitfall caught by Dylan:** Always present **`*_kept.mp4`** (`H3ExactRecover` 1× world clock), NOT `*_all_frames.mp4` (the pre-recover 4× smeared canvas shimmers in place with `mean_flow_cos ≈ 0.0`). |
| **Track B: Audio & Attention-Sparsity Oracle** | GPU 0 | **Running** (`200/200` 5-seed ladder DONE; `112/160` Recovery DONE; ETA ~`1:15 AM EST`, auto-stops on exit) | 1. **Gate 1 (11/11 synthetic) + Gate 2 (`N = 20`) calibrated `audio_meter_v2.py`:** `f0_jit_cents` passes Gate 2 (`p = 0.0004`, `Step ρ = 1.0`, `Spark ρ = 1.0`).<br>2. **`Base 25st + Spark 20%`** gives a **free `1.82×` speedup** (`258s` vs `471s`) statistically indistinguishable from Dense across `N = 20`.<br>3. **`pi-H3 1.5 2-step` + `Base-H3 20-step Audio Oracle`** (`~64–90s` cold at 720p, **5–7× faster than Dense**) cuts 2-step pitch wobble **`-6.49c` (`p = 0.0001`, `N = 14`)**, boosts `PraatHNR +1.19–1.52 dB` (`p = 0.011–0.030`), and matches Base Dense `AB_PQ` (`7.04 vs 7.01, p = 0.855`).<br>4. **`SolAttnBlockProbe`** proved MiniMax-H3's sparsity hotspot is **blocks `39–42`** (`rel err 0.30–0.32`), NOT early/late blocks (`1–3, 46–48` are *least* sensitive at `0.08–0.12`). Turning **Sol sinks OFF** collapses stereo coherence (`-0.12, p = 0.0001`). |

---

## 2. Environment, Hardware & Non-Negotiable Safety Rules

### Hardware & GPU Allocation
* **Host RAM:** `91 GiB` total (+ `8 GiB` swap). **Always check `MemAvailable >= 12 GiB` before spawning ComfyUI.**
* **GPU 0:** `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`97.9 GiB`), UUID `GPU-76f67850-c3e0-14bc-1f21-50d0ed90a589` → Audio/Sparsity Lab (`:8199`, unit `h3-overnight-gpu0`).
* **GPU 1:** `NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition` (`97.9 GiB`, ~`19 GiB` permanent desktop/user baseline), UUID `GPU-7ae0d428-642f-b85c-6a03-1f43e4b0e0f6` → Stage-2 DeRoPE Lab (`:8200`, unit `h3-overnight-gpu1`).
* **Storage:**
  * `/mnt/weights` (`~500+ GiB` free): **ALL heavy outputs, checkpoints, videos, FLACs, test ComfyUI dirs go here.**
  * `/mnt/work` (`~74 GiB` free): Code & docs only. Never write large artifacts here.

### Strict Operational Guardrails
1. **NEVER touch live ComfyUI** (`:8188`, `:8189`, `:8753`).
2. **NEVER touch `ComfyUI-MAINodes` `main` branch** or untracked `h3_lfm3_graft` files in `musubi-tuner`.
3. **NEVER use `git worktree`** (banned by Dylan's global rule `2026-10-09`).
4. **NEVER run heavy inference bare-shell:** Always spawn isolated test ComfyUI under `systemd-run --user` with:
   ```text
   -p MemoryMax=18G -p MemorySwapMax=0 -p OOMScoreAdjust=900 (or 950)
   --highvram --listen 127.0.0.1 --disable-auto-launch
   ```
   and stop the unit cleanly in a `finally:` block.
5. **Scientific honesty:** Never compare unmatched `N` means, never claim single-seed wins, always run paired Wilcoxon signed-rank tests, and always visually/acoustically inspect outputs before claiming fixes.
6. **Video / Reel HUD Requirement (Dylan's UX Rule):** On **all future DeRoPE / variable-clock videos and comparison reels**, render a crisp **upper-right corner badge** showing the live per-frame **temporal compression / dilation multiplier** straight from `hold_map_used` (e.g., `1.0x` outside hold, ramping `2.0x → 3.0x → 4.0x` inside hold; clearly distinguished between `*_kept.mp4` compute-budget `4x -> 1x` vs `*_all_frames.mp4` dilated playback). That way any viewer immediately knows where the variable clock is active!

### Installed Test Stack (Isolated in `/mnt/weights/ai/datasets/h3_motion_clock_phase2/`)
* **ComfyUI app:** `/mnt/work/ai/apps/ComfyUI` (`v0.45.0`), Python venv `/mnt/work/ai/venvs/comfyui-cu132/bin/python` (PyTorch `2.14.0.dev+cu132`, `comfy-kitchen 0.2.41`, `spark-h3-kitchen 0.2.37+spark.h3.sm120.cu130.1`).
* **Test ComfyUI base dir:** `/mnt/weights/ai/datasets/h3_motion_clock_phase2/comfy_test/`
  * `custom_nodes/ComfyUI-MAINodes` (contains our patched `h3_prog_window.py` and upgraded `h3_av_lab.py`)
  * `custom_nodes/ComfyUI-piFlow` (`v1.4.3`, `Lakonik/ComfyUI-piFlow`)
  * `custom_nodes/ComfyUI-Spark-H3` (`v0.2.0 SM120 CU130` GitHub release — NOTE: the GitHub `main` repo is Diffusers; ComfyUI node comes from the SM120 release ZIP!)
  * `custom_nodes/ComfyUI-SolAttn_triton` (symlinked Kijai Triton Sol-Attn)
  * `custom_nodes/sol_attn_minimax_v5.py` (symlinked local Sol-Attn v5 + `SolAttnBlockProbe`)
  * `custom_nodes/ComfyUI-SelfRefiningSamplerPlus`, `custom_nodes/ComfyUI-H3-Probe`
  * `models/loras/pi_h3/pi_h3_1_5_{2step,4step}_dwd_adapter_int8_convrot.safetensors` (`2.1 GB` each, from `Lakonik/pi-H3`)
* **Isolated Eval Venv:** `/mnt/weights/ai/datasets/h3_motion_clock_phase2/eval_venv/bin/python`
  * Contains `audiobox_aesthetics` (415 MB checkpoint pre-cached; **must pass raw float32 stereo torch tensor `{"path": wav_t, "sample_rate": sr}` loaded via `soundfile` to avoid `TorchCodec` ImportError**), `praat-parselmouth`, `pyloudnorm`, `librosa`, `scipy`, `soundfile`, `opencv-python-headless`, `scikit-image`, `torch`, `torchaudio`.
  * **Sandbox note:** `/mnt/weights/...` is outside the default workspace sandbox for `run_command` (`read_file` works directly; `eval_venv` & `systemd-run --user` need `BypassSandbox: true`).

---

## 3. Track A — Stage-2 DeRoPE Variable-Clock (`GPU 1`, 100% Complete)

### Experimental Design (Fixes Every Dec 2 Audit Flaw)
* **Zero Training Leakage:** Generated 7 brand-new, high-action 8s (`864×480 × 192f`) source clips (`Base H3 25st + Spark 20%`, never seen by `run_g/h/i`) + 1 held-out anchor (`pier_heldout_anchor`, `h3attach243.mp4`, `243f`).
  * Scenes: `cyber_kunoichi_katana`, `beach_volleyball_dive`, `neon_dance_hairwhip`, `fantasy_huntress_arrow`, `poolside_backflip_splash`, `rooftop_parkour_kick`, `supercar_drift_sparks` (`hold_range="82-102"`, `hold=4, ramp=True, bridge=8`), plus `pier_heldout_anchor` (`hold_range="132-150"`).
* **3 Unseen Seeds:** `7771`, `4242`, `9001` → **`N = 24` paired clips per arm** (`224` total Stage-2 clips).
* **Fixed Meter (`tools/h3_motion_clock/stage2_meter_v2.py`):** True 17-frame chunk seams on `all_frames`, source-referenced `|sharp/src - 1|`, outside-hold `PSNR/SSIM` & `OutFlowR` against source, and `all_frames` flow/jerk/stall.

### Final `N = 24` Paired Results (`OVERNIGHT_DEROPE_ACTION_REPORT.md`)

| Arm (`N = 24`, except `v2` Seed-1 `N = 8`) | Time | `OutPSNR` (Δ vs `01`, p) | `OutSSIM` | `SharpErr` (Δ vs `01`, p) | `OutFlowR` | `AllChunk17` | `SlowMoFlow` | `SlowMoJerk` | `Stall%` |
| :--- | ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `01_K3_NO_LoRA_s973` | 194.4s | 12.21 dB | 0.456 | 0.767 | 0.806 | 3.11 | 3.99 | 0.598 | 2.5% |
| `02_K3_run_i_s1000_s973` (HF LoRA) | 177.0s | 12.01 dB (`-0.20, p<0.001`) | 0.441 | 1.095 (`+0.33, p<0.001`) | 0.818 | 3.38 | 3.65 | 0.587 | 2.1% |
| `03_K3_run_i_lateattn_s973` (HF LoRA) | 176.6s | 12.04 dB (`-0.17, p<0.001`) | 0.446 | 0.978 (`+0.21, p<0.001`) | 0.814 | 3.21 | 3.86 | 0.614 | 3.1% |
| `04_K3_run_h_s400_s973` (HF LoRA) | 177.4s | 12.20 dB (`-0.01, p=0.484`) | 0.451 | 0.764 (`-0.00, p=0.858`) | 0.838 | 3.45 | 4.13 | 0.610 | 3.3% |
| `05_K3_run_g_s1000_s973` (HF LoRA) | 177.5s | 12.01 dB (`-0.20, p<0.001`) | 0.447 | 1.045 (`+0.28, p<0.001`) | 0.812 | 2.93 | 3.98 | 0.616 | 3.0% |
| **`06_K3_NO_LoRA_s923`** (Best global, zero LoRA) | **139.5s** | **15.56 dB (`+3.35, p<0.001`)** | **0.536** | **0.430 (`-0.34, p<0.001`)** | **0.948** | **2.44** | 3.76 | **0.564** | **1.2% (`p=0.026`)** |
| `07_K3_run_i_s1000_s923` | 141.0s | 15.53 dB (`+3.32, p<0.001`) | 0.531 | 0.544 (`-0.22, p=0.007`) | 0.943 | 3.63 | 3.12 | 0.644 | 3.5% |
| `08_K3_NO_LoRA_s800` | 102.8s | 21.32 dB (`+9.11, p<0.001`) | 0.696 | 0.146 (`-0.62, p<0.001`) | 1.012 | 2.81 | 3.11 | **1.312 (`p<0.001`)** | **24.4% (`p<0.001`)** |
| `09_Track7_AnchorFixed_v2` (pre-fix, `N = 8`) | 179.0s | 33.19 dB (`+21.11, p=0.008`) | 0.918 | 0.179 (`-0.57, p=0.008`) | 1.016 | **9.43 (`pier=45.10`)** | 4.95 | 0.593 | 3.3% |
| **`10_Track7_ChunkAligned_v3`** (**Winner, zero LoRA**) | **188.3s** | **32.73 dB (`+20.52, p<0.001`)** | **0.911** | **0.172 (`-0.60, p<0.001`)** | **1.014** | **2.44 (TIED #1)** | **5.03 (#1)** | **0.597 (`p=0.742`)** | **3.8% (`p=0.888`)** |

### Major Technical Discoveries & Bugs Fixed (Track A)
1. **HF LoRAs Do Not Beat Zero-Training `K=3`:** On strictly non-training scenes, `run_i_s1000`, `run_i_lateattn`, and `run_g_s1000` are **statistically worse** (`p < 0.001`) than zero-training `K=3` on both `OutPSNR` and `SharpErr` (over-sharpening). `run_h_s400` is statistically indistinguishable (`p = 0.48–0.86`). At `σ = 0.923`, `NO_LoRA` also beats `run_i_s1000` on every metric (`AllChunk17 2.44 vs 3.63`, `Stall 1.2% vs 3.5%`).
2. **Pass-2 Anchor-Latent Masking Bug (Fixed in `h3_prog_window.py`):** Previously Pass 2 passed `mid_out` with `denoise_mask=None`, pinning noisy Pass-1 anchor tokens as clean at `t=0.999`. Fixed via `p2_latent = mid_out * m_pass2 + win_latent * (1.0 - m_pass2)` + passing consistent `win_mask` to Pass 2.
3. **5-Token H3 Video-VAE Chunk-Split White-Halo Bug (Diagnosed & Fixed in `h3_prog_window.py`):**
   * **Symptom:** `09_Track7_AnchorFixed_v2` got `AllChunk17 = 45.10` specifically at `f=238 (mod17=0)` on `pier_heldout_anchor` (a blinding white halo decaying across `f=238..241`), while 5/8 scenes looked clean.
   * **Root cause:** H3's Video VAE uses **5-token (17-frame) chunks** with `(1, 4, 4, 4, 4)` temporal stride — every `t % 5 == 0` token is a singleton keyframe anchor (`f = 17k`), and `t % 5 in {1..4}` are 4-frame causal deltas. On `pier` (`132-150`), `burst_tokens = [37..70]`, so `burst_hi = 70` (`70 % 5 == 0`, `f=238`) denoised keyframe `70` from noise while pinning its 4 sibling deltas `[71..74]` to untouched `src_v`! (The 7 action scenes `82-102` happened to land on `burst_hi = 59`, `(hi+1)%5 == 0`, escaping at the tail by pure luck.)
   * **Fix:** Aligned `mode="anchor_only"` (and `taper_strength`) strictly to whole 5-token VAE chunks: `c_lo = max(0, (burst_lo // 5) * 5)`, `c_hi = min(T_v, ((burst_hi + 5) // 5) * 5)`.
   * **Verified Result:** `pier` `AllChunk17` dropped **64× (`45.10 → 0.70`)** across all 3 seeds (`AllLumaJmp 1.08–1.22`, matching source `1.09`). `cyber_kunoichi_katana` `AllChunk17` dropped `13.94 → 2.79`.
4. **CRITICAL REEL & METRIC LEARNING (Caught by Dylan on `2026-12-03`):**
   * **`*_kept.mp4` vs `*_all_frames.mp4`:** Stage-2 DeRoPE (`H3TimeSmear` → denoise → `H3ExactRecover`) outputs TWO files:
     * `*_kept.mp4` (node `41`, post-`H3ExactRecover`): **the world-clock corrected 1× video** (`192f` / `243f`) with repeated hold frames dropped. **This is the primary output to showcase!**
     * `*_all_frames.mp4` (node `43`, pre-`H3ExactRecover`): the un-recovered 4× dilated canvas (`294f` / `328f`). Directional optical-flow check (`check_all_stutter.py`) proved `mean_flow_cos ≈ 0.0` (and `-0.36` on `rooftop_parkour_kick`, `48–87%` frame-to-frame bounce-back) inside the 4× hold — meaning playing `*_all_frames.mp4` looks like a shimmer/stutter pause rather than true smooth 4× bullet-time!
   * **Metric bug to fix in `stage2_meter_v2.py` next:** `SlowMoFlow` currently measures raw flow magnitude `mean(|flow|)`, which mistakes high-frequency shimmer (`mean_flow_cos ≈ 0`) for smooth slow-motion! Add **directional flow cosine coherence (`mean_flow_cos`)** and **signed forward progress** if evaluating `*_all_frames.mp4` for genuine slow-motion in the future. Also add a **source-relative luma jump check** (anime `cyber_kunoichi_katana` has `72.95` source blade/lightning cuts that inflate raw `AllLumaJmp` for faithful arms).

---

## 4. Track B — Calibrated Audio & Attention-Sparsity Oracle Lab (`GPU 0`)

### Calibrated Meter (`tools/h3_motion_clock/audio_meter_v2.py`)
* **Replaces broken `audio_quality_meter.py`** (which summed harmonics 1–8 into `thd_purity`, pinned `<140 Hz` F0 to `1102.5 Hz`, quantized F0 jitter to `~17c`, and scored AAC-compressed audio without loudness norm).
* Scores **raw pre-AAC lossless `.flac`** directly from `VAEDecodeAudio` after ITU-R BS.1770 **`-23 LUFS`** loudness normalization.
* **Gate 1 Synthetic Perturbation Sanity Suite: 11/11 PASS** (gain invariance exact `78.64 vs 78.64 dB`, 100 Hz & 1000 Hz F0 exact, IEEE THD monotonic `0.0% < 22.36% < 42.88%`, sub-cent F0 catches 20c vibrato `4.47c`, Praat HNR & Audiobox `PQ` monotonic across noise ladder, low-pass rolloff collapse, comb-filter cepstral peak `6.72 vs 2.45` with harmonics 1–7 notched, stereo phase flip `-1.0 vs +1.0`, click spike `429 vs 4.7`).
* **Gate 2 Calibration Audit at Full `N = 20` (5 seeds `20260923, 7771, 4242, 1337, 9001` × 4 strata `dialog_cafe, broadway_vocal, guitar_studio, action_blade_rain`, native 720p `1280×704 × 124f`):**
  * **`f0_jit_cents` (Praat sub-cent F0 wobble) PASSED Gate 2 (`p = 0.0004`, `Step ρ = 1.0`, `Spark ρ = 1.0`):** `Base 25st 8.10c → Pika 6st 8.28c → pi-H3 4st 11.11c → pi-H3 2st 16.38c` (`Δ = -8.28c`).
  * **`click_spike_ratio`:** `Step ρ = 1.0, Spark ρ = 1.0` (`p = 0.058`, `6.06 → 6.50 → 6.96 → 7.14`).
  * **`praat_hnr_db`:** `p < 0.0001` Base (`5.90 dB`) vs `pi-H3 4st/2st` (`2.72 / 3.09 dB`).
  * **`bw_rolloff95_hz`:** `p = 0.0196` Base (`2673 Hz`) vs `pi-H3 4st/2st` (`1557 / 2113 Hz`).

### Full 5-Seed Ladder Leaderboard (`N = 20` Complete!)

| Arm (`N = 20`, Native 720p, Pre-AAC FLAC) | Time | `AB_PQ` | `AB_CE` | `PraatHNR` | `F0Jit_c` | `CombPk` | `StCorrM` | `Fizz_dB` | `BW95_Hz` | `v_jerk` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_base_25st_dense` | 471.1s | 7.005 | 6.194 | 5.90 dB | 8.10c | 3.41 | 0.783 | -26.6 | 2673 | 0.372 |
| **`02_base_25st_spark20`** (**Free 1.82× speedup**) | **258.4s** | **7.037** | **6.264** | **6.05 dB** | **8.21c** | 3.67 | 0.772 | -25.5 | 2786 | 0.397 |
| `03_base_25st_spark10` | 238.0s | 6.983 | 6.143 | 5.70 dB | — | 3.57 | 0.763 | -26.3 | 2618 | 0.363 |
| **`04_base_25st_sol_t10`** (**#1 `AB_PQ`, 1.71×**) | **274.9s** | **7.229** | **6.209** | 5.16 dB | 8.48c | 3.61 | 0.742 | -25.2 | 2851 | 0.321 |
| `05_base_25st_sol_t15` | 247.2s | 7.085 | 6.148 | 4.96 dB | — | 3.45 | 0.740 | -24.4 | 3014 | 0.295 |
| `06_pika_6st_dense` (mono + metallic comb-ring) | 134.8s | 6.967 | 5.793 | 6.25 dB | 8.28c | **4.22** | **0.926** | **-22.9** | 3802 | 0.313 |
| `07_pih3_15_4st_dense` (dull BW rolloff) | 82.3s | 6.419 | 5.551 | 2.72 dB | 11.11c | 3.43 | 0.722 | -32.9 | **1557** | 0.291 |
| `08_pih3_15_2st_dense` (wobbly F0, thin HNR) | 48.5s | 6.771 | 5.950 | 3.09 dB | **16.38c** | 3.32 | 0.767 | -25.9 | 2113 | 0.377 |
| `09_pih3_15_2st_spark20` | 26.8s | 6.721 | 5.952 | 2.98 dB | — | 3.34 | 0.770 | -25.9 | 2132 | 0.402 |
| `10_pih3_15_2st_sol_t15` | 23.6s | 6.691 | 5.868 | 2.79 dB | — | 3.38 | 0.755 | -24.8 | 2329 | 0.356 |

### `SolAttnBlockProbe` 50-Block Sparsity Sensitivity Map (`sol_probe_done.txt`)
* **Worst sparsity hotspot (MUST keep dense first):** **Blocks `42 (0.3246), 41 (0.3047), 40 (0.3015), 39 (0.2991)`**, followed by **`34 (0.2389), 35 (0.2321), 38 (0.2300), 32 (0.2252), 43 (0.2228), 33 (0.2145), 31 (0.2140)`**.
* **Least sensitive blocks (safe to sparsify aggressively):** **Blocks `1 (0.0849), 3 (0.0936), 47 (0.1068), 48 (0.1075), 46 (0.1120), 2 (0.1202)`**.
* **Key insight:** Directly disproves the common heuristic `dense_blocks="0-4,45-49"`. Our probe-guided string is `dense_blocks="32,34-35,38-43"`.

### Strictly Paired `N = 14` Recovery Findings (Running to `N = 20` on GPU 0 Now!)
*All comparisons below are strictly matched on the same 14 completed `prompt × seed` pairs (Seeds 1–3 complete + Seed 4 `dialog_cafe` & `broadway_vocal`):*
1. **`15_pih3_2st_postbase20_d100` vs `08_pih3_15_2st_dense` (`N = 14`):**
   * **`f0_jit_cents`: `-6.49c` (`p = 0.0001`!)**, **`praat_hnr_db`: `+1.19 dB` (`p = 0.0295`)**, **`bw_rolloff95_hz`: `+1055 Hz` (`p = 0.0063`)**.
   * **vs `01_base_25st_dense` (`N = 14`):** Statistically indistinguishable on `AB_PQ (+0.03, p=0.855)`, `AB_CE (-0.01, p=0.903)`, `f0_jit (+0.96c, p=0.119)`, `comb_peak (+0.01, p=1.000)`, `stereo_corr_mid (-0.01, p=0.952)`, `click_spike_ratio (+0.41, p=0.542)`. Only `praat_hnr_db` trails slightly (`-1.82 dB, p=0.049`).
   * *Timing caveat:* `15` logged `44.4s` because ComfyUI's execution cache reused `14`'s 2-step video latent; cold standalone runtime for `pi-H3 2-step` + `Base 20st Audio Oracle` is **`~85–90s`** (**~5.2× faster than Base 25st Dense `471s`**).
2. **`14_pih3_2st_postbase20_d065` (`84.3s` standalone) vs `08_pih3_15_2st_dense` (`N = 14`):**
   * `f0_jit_cents`: **`-6.12c` (`p = 0.0009`)**, `praat_hnr_db`: **`+1.27 dB` (`p = 0.0245`)**, `ab_ce`: **`+0.20` (`p = 0.0295`)**.
3. **`16_pih3_2st_spark20_postbase` (`63.5s` standalone — `7.4×` faster than Dense!) vs `09_pih3_15_2st_spark20` (`N = 14`):**
   * `f0_jit_cents`: **`-6.58c` (`p = 0.0052`)**, `praat_hnr_db`: **`+1.52 dB` (`p = 0.0107`)**.
4. **`13_base_25st_sol_t15_sink_off` vs `05_base_25st_sol_t15` (`N = 14`):**
   * Turning Sol-Attn sinks OFF **significantly collapses stereo correlation (`-0.12, p = 0.0001`!)** — causal proof that attention sinks protect stereo audio coherence.
5. **`11_base_25st_spark10_fid_d8` vs `03_base_25st_spark10` (`N = 14`):**
   * Eliminates Spark 10%'s click/transient penalty (`click_spike_ratio`: **`-1.50, p = 0.0134`**).
6. **`12_base_25st_sol_t15_probe_db` (`dense_blocks="32,34-35,38-43"`) vs `05_base_25st_sol_t15` (`N = 14`):**
   * Trending positive (`f0_jit -0.52c p=0.104`, `HNR +0.64 dB p=0.135`, `v_jerk 0.288`) and matches Base Dense `AB_PQ` (`+0.12, p=0.268`) and `HNR` (`-0.14, p=0.715`) at `303s` vs `471s`; re-check at full `N = 20`.
7. **`18_pika_6st_postbase20_d065` vs `06_pika_6st_dense` (`N = 14`):**
   * Statistically **kills Pika's metallic comb-ringing (`-0.85, p = 0.0067`)** and **reduces mono collapse (`-0.08, p = 0.0031`)**, lifting `AB_PQ` to `7.158`, though reducing narrowband HNR (`-2.12 dB, p=0.0052`).
8. **`17_pika_6st_temprys_audtaper` vs `06_pika_6st_dense` (`N = 14`):**
   * Trims comb-ringing (`-0.64, p = 0.0134`), but stays mono-collapsed (`StCorrM = 0.957`) with elevated fizz (`-24.6 dB`) and lower `AB_CE` (`-0.44, p=0.091`).

---

## 5. Key Artifact & File Map

### Reports & Raw JSON Data (`/mnt/weights/ai/datasets/h3_motion_clock_phase2/overnight_v2/`)
* **GPU 1 Final Report & Data:** `gpu1_derope_action/{OVERNIGHT_DEROPE_ACTION_REPORT.md, results_gpu1_derope.json}`
* **GPU 0 Live Report & Data:** `gpu0_audio_oracle/{OVERNIGHT_AUDIO_ORACLE_REPORT.md, results_gpu0_oracle.json, gate2_audit.json, sol_probe_done.txt}`

### Best Reels to Watch / Listen To
* **Stage-2 World-Clock Corrected (`*_kept.mp4`, post-`H3ExactRecover`, exact 1× speed):**
  * `gpu1_derope_action/reels/STAGE2_2x2_CORRECTED_KEPT_REEL.mp4` (`86.4 MB` — Source vs `s973` vs `s923` vs `Track7 v3`, 7 scenes in 1× sync)
  * `gpu1_derope_action/reels/TRACK7_V3_VS_SOURCE_CORRECTED_KEPT.mp4` (`52.1 MB` — Left=Source, Right=`Track7 v3`, all 8 scenes)
  * `gpu1_derope_action/reels/PIER_FLASH_FIX_KEPT_BEFORE_AFTER.mp4` (`3.3 MB` — `v2` flash vs `v3` spotless)
* **Visual Diagnostics (Contact Sheets):**
  * `gpu1_derope_action/inspect/{all_7_action_sources_grid, beach_volleyball_dive_identity_check, neon_dance_hairwhip_identity_check, pier_track7_flash_diag, pier_track7_v3_fixed_diag, neon_consecutive_hold_frames}.jpg`
* **Audio Hero Reel & Blind Shuffled A/B Pack (Native 720p, lossless `.flac` sourced):**
  * Labeled Seed `4242` showcase (`-16 LUFS`, 320k AAC): `gpu0_audio_oracle/reels/AUDIO_ORACLE_HERO_SHOWCASE_s4242.mp4` (`76.7 MB`)
  * Unbiased Seed `20260923` Blind A–F reels + lossless `.flac` stems + `ANSWER_KEY.json`: `gpu0_audio_oracle/blind_ab_pack/`

### Code & Scripts Modified / Created
* **Test ComfyUI Custom Nodes (uncommitted, in `comfy_test/custom_nodes/ComfyUI-MAINodes/`):**
  * `h3_prog_window.py` — Fixed Pass-2 anchor-latent masking (`mid_out * m + win_latent * (1 - m)` + consistent `win_mask`) AND fixed 5-token H3 Video-VAE chunk alignment in `mode="anchor_only"` and `taper_strength`.
  * `h3_av_lab.py` — Upgraded `H3PostVideoAudioPass` v2 (fresh `t_v` text + frozen video K/V cache), `H3HybridLCMEulerSampler` (`audio_only_taper`), `bf16` Track-3 gate hook.
* **Meters & Overnight Supervisors (untracked, in `/mnt/work/AI/musubi-tuner/tools/h3_motion_clock/`):**
  * `audio_meter_v2.py` (calibrated 11/11 Gate-1 audio meter), `stage2_meter_v2.py` (fixed Stage-2 meter)
  * `overnight_gpu0_audio_oracle.py`, `overnight_gpu1_derope_action.py`
  * `setup_overnight_env.sh`, `setup_spark_and_eval_fix.sh`

---

## 6. Next Session Checklist (Rehydrate & Pick Up Here)

1. **Verify GPU 0 `N = 20` Final Completion:**
   * Check `systemctl --user status h3-overnight-gpu0` (should be cleanly stopped after finishing Seeds 4–5 Recovery around `2026-12-04 01:15 EST`) and read `gpu0_audio_oracle/OVERNIGHT_AUDIO_ORACLE_REPORT.md`.
   * Run a final strictly paired **`N = 20`** Wilcoxon summary across all 18 arms (`analyze_gpu0_n14.py` adapted to `N = 20`) and check the rebuilt final `blind_ab_pack/`.
2. **Collect Dylan's Blind A/B Ear-Test Verdict & `*_kept.mp4` Visual Feedback:**
   * Compare Dylan's blind listening preferences against `ANSWER_KEY.json` and our calibrated `audio_meter_v2` metrics (`f0_jit_cents`, `praat_hnr_db`, `ab_pq`, `comb_peak`, `stereo_corr_mid`).
   * Confirm how `STAGE2_2x2_CORRECTED_KEPT_REEL.mp4` and `TRACK7_V3_VS_SOURCE_CORRECTED_KEPT.mp4` look to his eyes — especially whether `10_Track7_ChunkAligned_v3` cleanly improves fast-motion anatomy/detail inside the held window at 1× world clock.
3. **Pending Cleanup / Publication (Wait for Dylan's Explicit OK):**
   * **Update public HF card (`MATLOWAI/MiniMax-H3-Variable-Clock`) & `exp-stage2-rys` docs** so they reflect the honest `N = 24` zero-leakage result (zero-training `K=3` + `Track7 ChunkAligned v3` beating all 4 trained LoRAs).
   * **Back up uncommitted lab code** (`h3_av_lab.py`, `h3_prog_window.py`, `audio_meter_v2.py`, `stage2_meter_v2.py`, overnight supervisors) to a clean private branch (never touching `main` or `h3_lfm3_graft`).
4. **Targeted Technical Follow-Ups (If Worth Pursuing):**
   * Upgrade `stage2_meter_v2.py` to add **directional flow coherence (`mean_flow_cos`)** and **source-relative luma jump** so future slow-mo / bullet-time experiments never confuse shimmer with true slow motion.
   * **Add upper-right live temporal-multiplier HUD (`1.0x → 4.0x`)** to all Stage-2 reel builders (driven per-frame from `hold_map_used`).
   * **Spatial Patch-Shift / Burst De-Patching Prototype (Section 7 below):**
     1. Run a 3-second zero-GPU diagnostic on our existing 720p clips measuring **16px vs 32px periodic seam energy** (`x % 16 == 0` vs `x % 32 == 0`) to quantify ViT3D-VAE vs DiT-patchifier contribution before writing any node!
     2. Test **Method A (Free Burst De-Patching inside `H3ExactRecover`)** on our already-generated Stage-2 clips (`*_all_frames.mp4` → flow-warped Screened Poisson fusion into `*_kept.mp4`) — zero extra DiT/VAE compute!
     3. Test **Method B (Zero-training `-0.5` Spatial MM-RoPE Swin Roll)** for the `32×32` DiT grid, and **Method C (Chunk-Anchored Micro-Pan Smear + Track7 v3)** for full static+moving 16×16 healing in a single pass.
   * **Native H3 Self-Attention Masking / Steering** (from Dylan's Dec 2 screenshots of Fred Bliss's H3 SAM-lite self-attention masking & Sauers' Qwen attention introspection/control): if Dylan wants to explore using H3's own self-attention maps for object-localized editing or audio-source steering!

---

## 7. Future Lab Synthesis: Spatial "Pixel-Shift" De-Patching, Burst Harvesting & Pure-Latent Sub-Token Operators

> **Origin (`2026-12-03`):** Emerged from Dylan noticing 16×16 ViT patchification stair-stepping on sharp diagonals in MiniMax-H3's visual VAE (`f16t4d24`: 3D causal CNN encoder + 36-layer ViT3D decoder projecting each latent token directly into a hard `16×16×4` block via `proj_out` with no overlapping conv tail), asking whether a Sony/Olympus camera "pixel-shift" multi-exposure trick could heal it, and then realizing De-RoPE **already generates and discards correlated sub-frames inside every hold**.

### How the Idea Evolved (Step-by-Step Chain of Reasoning)
1. **Two Nested Grids in H3:**
   * **Macro VAE tile seams:** Tiling attention boundaries (largely addressed by overlap feathering + ComfyUI PR `#16422`; shifting tile windows moves macro seams but leaves the 16×16 token lattice frozen).
   * **DiT `(1, 2, 2)` patchifier grid (`32×32px`):** Can be shifted losslessly by `±16px` via a `±1` latent shift!
   * **Micro ViT3D VAE `proj_out` grid (`16×16px`):** Shifting latents by `±0.5` cells via interpolation mushes packed 24-ch patch descriptors into ghosting/blur — moving the `16×16` lattice requires either a pixel-space shift + fast CNN re-encode, or a learned micro-operator.
2. **Zero-Adapter 2-Pass `(+8, +8)` + Screened Poisson FFT Fusion:**
   * Decode Pass A `(0, 0)` → reflect-pad by `8px` on all 4 sides (`+16px` total, staying mod-16 clean and shifting the image `(+8, +8)` relative to the 16px lattice) → fast H3 CNN encode → tiny DiT refinement (`denoise = 0.08–0.12`, 2–4 steps so H3's prior actively straightens Pass A's stair-stepped diagonals now sitting dead-center inside Pass B's patches!) → decode & crop `[8:-8, 8:-8]`.
   * **Why flat pixel blending fails at `(0, 8)` & `(8, 0)` crossings:** At `(0, 8)`, Pass A has a vertical seam (`x % 16 == 0`) and Pass B has a horizontal seam (`y % 16 == 8`).
   * **Screened Poisson Directional Gradient Fusion (~25 lines PyTorch FFT, `<1 ms/frame`):** A vertical seam only breaks `∂x`, not `∂y` (and vice versa). Blend `g_x` by `w_x = sin²(π(x+1)/16)` and `g_y` by `w_y = sin²(π(y+1)/16)`, then solve `(λ − Δ)I = λ I_A − ∇·g` via `torch.fft.rfft2` (reflect-padded by 16px). Anchors global color/exposure to Pass A via `λ ≈ 0.01–0.05` while healing all 4 sides + `(0,8)/(8,0)` crossings in 2 passes instead of 4! Extends trivially to 3D `rfftn` with `(+2f, +8px, +8px)` for `f16t4` temporal seams.
3. **Pure-Latent Directions (Avoiding Pixel Round-Trips):**
   * **Free Lunch — `1`-Latent Swin Roll + `-0.5` Spatial MM-RoPE:** Reflect-pad latent `(H+2, W+2)` on alternating or final steps, offset `(h, w)` MM-RoPE by `-0.5` (exact continuous center of straddled `2×2` DiT tokens), slice `[1:-1, 1:-1]` back. Zero training, zero pixel decode; kills `32×32` DiT blockiness (does not touch final `16×16` VAE `proj_out`).
   * **Tiny Pure-Latent "Re-Lattice" Conv3D Micro-Operators (~3–8M params):** Trained strictly on frozen `(VAE.encode(X), VAE.encode(T(X)))` pairs — `LatentSmear2x`, `LatentRecover2x` (with `5n+2` chunk phase embedding), and `LatentShift8px` — allowing the entire De-RoPE Pass 1 → Smear → Pass 2 → Recover loop to stay 100% in latent space until one final decode.
   * **Pure-Latent Pass 2 via Per-Row Timesteps + High-Freq RoPE Damping:** Pin Pass 1 latent as clean reference rows and attenuate only high-freq `t/h/w` reference RoPE bands modulated by `H3JerkOracle`.
4. **The "Google Pixel MFSR" Eureka Inside `H3ExactRecover`:**
   * De-RoPE currently throws away **50–75%** of fully decoded frames inside every hold (`*_all_frames.mp4` → `*_kept.mp4`).
   * **Free Burst De-Patching (works today on existing clips, zero extra GPU sampling!):** Inside `H3ExactRecover`, compute dense optical flow `(u, v)` from discarded hold neighbors onto kept frame `t`, warp them onto `t`, and weight their gradients analytically by their warped seam phase `w_x = sin²(π(x + u)/16)`, `w_y = sin²(π(y + v)/16)` (gated by forward-backward flow consistency to prevent disocclusion ghosting) into Screened Poisson fusion! Every moving diagonal heals its 16×16 shear from frames headed for the trash.
   * **Single-Pass "Micro-Pan Smear" (fixes static backgrounds too!):** Inside `H3TimeSmear`, reflect-pad by `8px` and apply a tiny triangle-wave micro-pan (e.g. `2px/frame` = `8px` per 4-frame token, ~9× below H3's `~69px/4f` motion-blur threshold!) across the expanded hold so even static diagonals sweep cleanly across `mod 16` phases, then unshift + Screened-Poisson fuse in `H3ExactRecover`.
   * **Two Extra Freebies in `H3ExactRecover`:** (a) **Residual Seam/Flicker Oracle** (high flow-warped residual flags 16×16 shear & 1-frame micro-glitches so clean interiors stay bit-identical), and (b) **Optional 180° Optical Shutter Blend** on ultra-fast velocity pixels to avoid 45°-shutter strobing.

### New Cross-Pollination Insights (Synthesizing Against Our Dec 3 Lab Findings!)
1. **Diagnostic First — Measure `16px` vs `32px` Grid Energy on Existing 720p Clips (3 Seconds, Zero GPU):**
   * Before building nodes, measure vertical/horizontal gradient jumps at `x % 32 == 0` vs `x % 16 == 8` (odd 16px multiples) across our existing 720p clips (`gpu0_audio_oracle/clips/`). That immediately tells us how much diagonal shear comes from the **32×32 DiT `(1,2,2)` patchifier** (solvable 100% in latent space with the free `-0.5` RoPE Swin Roll!) vs the **16×16 ViT3D VAE `proj_out`** (requiring pixel-shift / burst Poisson).
2. **Chunk-Boundary-Zeroed Micro-Pan Smear × `Track7 ChunkAligned v3`:**
   * Because `10_Track7_ChunkAligned_v3` locks `src_v` outside `[c_lo..c_hi)` on 5-token VAE chunk boundaries (`OutPSNR = 32.73 dB`), any Micro-Pan triangle wave inside `H3TimeSmear` **must hit `(0, 0)` cleanly at `c_lo` and `c_hi`**!
   * That preserves exact `(0, 0)` pixel lock on the untouched anchor chunks while turning the currently-wasted shimmer frames inside the 4× hold (`mean_flow_cos ≈ 0`) into a **phase-diverse 4-frame Pixel-Shift burst** that heals both static and moving `16×16` seams right inside `H3ExactRecover` with **zero extra DiT passes**.
   * *Caution on `H3` temporal VAE (`t4`):* Test whether a `2px/frame` pan inside a single 4-frame token vs a token-stepped pan (`(0,0)` on token `k`, `(+8,+8)` on token `k+1`) stays cleaner through `H3VideoVAE`'s causal 3D encoder/decoder.
3. **1D Temporal Screened Poisson to Eliminate Track 7's Remaining Exposure Step (`poolside 5.71`, `supercar 4.53`):**
   * Our 5-token VAE chunk alignment killed the `pier` `+45.10` white-halo flash (`→ 0.70`), leaving only mild exposure steps (`4.5–5.7`) at `c_hi` on two high-contrast scenes. Solving the exact **1D temporal** analog of Screened Poisson (preserving denoised interior `∂_t` while anchoring boundary DC exposure to `c_lo - 1` and `c_hi`) eliminates that residual step cleanly without blurring frames.
4. **`-0.5` Spatial RoPE Swin Roll × Sparse Attention (`Sol-Attn` / `Spark-H3`) Compatibility Catch:**
   * Both `Sol-Attn` (`morton=True`) and `Spark-H3` (`reblock_layout`) pack `(H_tok, W_tok)` into fixed spatial block tiles; padding `(H_lat + 2, W_lat + 2)` shifts `(H_tok, W_tok)` by `(+1, +1)` which can break tile divisibility or change Morton curves. Keep `-0.5` Swin Roll on **dense** steps (e.g. final 2–4 steps or `Sol/Spark` dense warmup/tail steps) rather than sparse-routed steps!
5. **Audio-Lattice Periodic Click Check (Audio Analog of 16×16 Patch Seams):**
   * Check the inter-click period (autocorrelation of `d2` spikes in our existing lossless `.flac` stems from `gpu0_audio_oracle/lossless_flac/`) against H3's Audio-VAE token hop size. If `Pika`/`pi-H3`/`Spark 10%` click spikes (`6.5–7.1` vs Dense `5.03`) cluster periodically on Audio-VAE token boundaries, a 1D audio shift + overlap-add (or `H3PostVideoAudioPass` shifted hop) could heal audio patch boundaries with the exact same math!


---

## 8. Future Lab Synthesis: Fixing Bidirectional A↔V Sync in Fast Hybrids (Audio-First & Low-Res Base Joint-AV → 720p `pi-H3`)

> **Origin (`2026-12-03`):** Listening to `GUITAR_2STEP_RAW_vs_SPARK20_BASE_AUDIO_64s_AB_LOOP.mp4`, Dylan noticed immediately:
> 1. `H3PostVideoAudioPass` makes the **audio quality massively better** (clean studio tone, zero pitch wobble).
> 2. **However, visual motion-to-audio sync (e.g. guitar picking/fretting locked to exact note onsets) still lags behind Base 25-step**, because in Video-First → Audio-Second:
>    * During `pi-H3 2-Step`, step 1 (`σ = 1.0 → 0.5`) commits gross hand/pick trajectories while audio is still unformed noise, and step 2 only sees blurry 2-step audio.
>    * In Stage 2 (`H3PostVideoAudioPass`), video is **frozen (`t_v = VISUAL_COND_TIMESTEP`)**, so Base H3 can only do "studio ADR/Foley dubbing" chasing the already-locked 2-step hands — it cannot nudge a finger or pick strike by even 2 frames!
> *(Also noted on `broadway_vocal`: prompts without explicit quoted English lyrics cause H3 to sing Simlish/vocalese — always include quoted English lyrics in future vocal tests!)*

### Three Zero-Training Mechanisms to Flip / Restore Bidirectional A↔V Sync at ~50–75s (720p)

MiniMax-H3 natively exposes **per-modality timesteps (`VISUAL_COND_TIMESTEP` AND `AUDIO_COND_TIMESTEP` in `comfy/ldm/minimax/model.py`)**, and 5s of audio is only **~400 tokens** (~40× fewer than 720p video's ~16k tokens):

1. **Candidate A (Highest Potential!) — Low-Res Base-H3 Joint AV Draft (`~18–25s`) → 720p `pi-H3 1.5 + Spark 20%` Detail Refine with Pinned Base Audio (`~26–35s`):**
   * **Pass 1 (`~18–25s`):** Run **un-distilled Base-H3 for 20 steps at low resolution (`384×224` or `448×256`, ~8–12% of 720p token count!)** with full joint video+audio. Because Base H3 runs all 20 steps jointly, **audio and video co-evolve bidirectionally** — pick strikes, fret changes, and lip movements lock cleanly to the real 20-step Base-H3 studio audio!
   * **Pass 2 (`~26–35s`):** Upscale Pass 1's video to `1280×704` (`H3LatentUpscale` or pixel-upscale + fast CNN `VAEEncode`) and run **`pi-H3 1.5` (`2-step` or `4-step`) + `Spark 20%` at partial denoise (`max_raw_t = 0.65–0.80`)** while **keeping Pass 1's pure Base-H3 studio audio untouched** (pinned via `AUDIO_COND_TIMESTEP` or trajectory-locked `z_a(σ) = (1 - σ) z_{a,clean} + σ ε_a` so `pi-H3` stays 100% in-distribution!).
   * **Why it's potentially the Holy Grail:** **`~45–60s` total at native 720p** (even *faster* than our `64s` Post-Video Audio Oracle!), **100% pure 20-step Base-H3 studio audio**, AND **true 20-step bidirectional A↔V motion sync**!
   * *Honest check to test:* Verify minimum resolution (`384×224` vs `448×256` vs `512×288`) where Base-H3 produces clean, coherent hands/faces/audio, and verify `pi-Flow Scheduler` partial-denoise (`max_raw_t < 1.0`) fidelity.
2. **Candidate B — Audio-First Base-H3 Pre-Roll (`~10–18s`) → Audio-Guided `pi-H3 1.5` 720p Video (`~26–42s`):**
   * Generate clean 20-step Base-H3 audio FIRST (either pure `T2A` zero-video tokens if Base H3 supports it cleanly, or tiny `256×144` proxy video).
   * Feed that clean Base-H3 audio into full 720p `pi-H3 1.5` (`2-step` or `4-step` + `Spark 20%`) via either:
     * **(B1) Native A2V Audio Pin** (`t_a = AUDIO_COND_TIMESTEP`, `denoise_mask_audio = 0.0`), OR
     * **(B2) Trajectory-Locked Audio Re-Injection** (`z_a(σ) = (1 - σ) z_{a,clean} + σ ε_a` at matched `t_a = t_v`, 100% in-distribution for `pi-H3`!).
   * Clean Base-H3 pick attacks and vocal syllables actively steer the guitarist's hands & singer's lips from step 1/2!
3. **Candidate C — Interleaved Mid-Flight Audio Crystallization (`pi-H3 4-Step` + Base Audio Pivot at `σ = 0.75`):**
   * Run Step 1 of 4-step `pi-H3` (`σ = 1.0 → 0.75`) to establish framing while motion is still fluid; pause video at `σ_v = 0.75`, run `8–10` fast FP8-KV-cached Base-H3 audio steps (`~15s`) to crystallize crisp rhythm/notes EARLY, then finish Steps 2–4 jointly with the crystallized audio steering the hands!

**A/V Sync Measurement Note:** When benchmarking Candidates A/B/C on `guitar_studio` and `dialog_cafe`, add an **A/V onset cross-correlation metric** (peak lag + correlation between audio spectral-flux onset envelope and optical-flow hand/mouth acceleration envelope) alongside `audio_meter_v2` so we measure sync quantitatively, not just by eye!

### Update (`2026-12-04 00:10 EST`): Low-Res Draft Negative Result & Audio MFSR / Super-Res Synthesis
* **Low-Res Draft (`512×288` Base-20 → 720p `pi-H3`) Tested & Rejected by Dylan:**
  * While `03_Draft512_to_piH3_4st_Spark20_d070` (`~59s`) boosted A/V onset sync (`sync0 = +0.181, peak = +0.283 @ +1f` vs Video-First `0.009 @ -6f`), **both visual sharpness (`v_sharp 29.4` vs `108–155`) and audio richness (`AB_PQ 6.13` vs `7.08–7.48`) took too much of a hit** — confirming H3 needs **native 720p context throughout**!
* **Native-720p Front-Loaded Interleaved Audio-Lead (`h3_interleaved_sync.py`):**
  * Built standalone custom node `H3InterleavedAudioLeadSampler` (zero edits to `ComfyUI-MAINodes`) running FP8-KV-cached Base-H3 audio pivots INSIDE a native 720p `pi-H3 1.5` (`4-step` / `2-step` + `Spark 20%`) loop, trajectory-locking `x_a(σ) = (1 - σ)(z_a_crystal * audio_scale) + σ ε_a` on the exact `ModelSamplingAV` flow geodesic!
* **Audio Analog of Pixel-Shift & Thrown-Away De-RoPE Sub-Frames ("Audio MFSR"):**
  1. **Half-Hop Audio Pixel-Shift + 1D Screened Poisson / Overlap-Add:** Shift decoded stereo audio by `+H_a/2` (half an Audio-VAE token stride), fast Audio-VAE encode + `3–4` FP8-KV-cached Base-H3 audio steps (`~6s`), unshift, and blend across `sample % H_a == 0` boundaries (`sin²(π n / H_a)`) to eliminate periodic Audio-VAE frame-boundary clicks/buzz.
  2. **Phase-Coherence-Gated Complex STFT Burst Fusion (Audio MFSR):** Run 2 low-denoise (`d = 0.20`, `~6s` each) Base-H3 audio micro-passes on the exact same frozen video K/V; coherent harmonics stay in-phase (`cos(Δφ) > 0.7`) while stochastic 6–16 kHz diffusion fizz cancels out.
  3. **De-RoPE Oversampled Audio & Varispeed Bandwidth Super-Res:** Inside `H3AudioSmear` (2×–4× stretched bursts), H3 allocates 2×–4× more audio tokens to fast transients/consonants; harvesting that extra temporal resolution (or varispeed 0.5×→1× on percussion/SFX) lifts HF rolloff & sharpens transients.


---

## 9. Final Completed Overnight Results (`2026-12-04 01:15 EST`)

### A. GPU 0 Audio & Sparsity Oracle (`100% DONE — 360/360` Native-720p Clips, Strictly Paired `N = 20` Wilcoxon)
Both `h3-overnight-gpu0.service` and `h3-overnight-gpu1.service` stopped cleanly (`56 GiB` host RAM free). Full report: `/mnt/weights/ai/datasets/h3_motion_clock_phase2/overnight_v2/gpu0_audio_oracle/OVERNIGHT_AUDIO_ORACLE_REPORT.md` & `results_gpu0_oracle.json`.

* **Proven Free `1.82×` Speedup (`02_base_25st_spark20`, `258s` vs `471s` Dense):** Statistically indistinguishable across all 5 audio metrics on `N = 20` (`AB_PQ p = 0.70`, `F0Jit p = 0.50`, `PraatHNR p = 0.30`, `Comb p = 0.93`, `StereoMid p = 0.26`).
* **SolAttn Attention Sinks & Block Probe (`N = 20`):**
  * Turning Sol sinks OFF (`13` vs `05`) severely collapses stereo coherence (`med 0.787 → 0.568, mean Δ = -0.130, p < 0.0001 ***`).
  * Restoring `SolAttnBlockProbe` dense blocks (`32, 34–35, 38–43` in `12` vs `05`) significantly lifts `PraatHNR` (`+0.70 dB, p = 0.030 *`).
* **`pi-H3 1.5` 2-Step + Video-First → Base-H3 Audio Post-Pass (`14/15/16`, `63–84s` cold / `~54–56s` warm, `N = 20`):**
  * `14` (`d = 0.65`): cuts `F0` pitch wobble `-5.87c` (`med 15.1c → 6.7c, p < 0.0001 ***`), lifts `PraatHNR +1.23 dB` (`p = 0.0056 **`).
  * `15` (`d = 1.00`): cuts `F0` pitch wobble `-6.62c` (`p = 0.0001 ***`).
  * `16` (`Spark20 + d = 0.65`, `63s`): cuts `F0` `-5.36c` (`p = 0.0003 ***`), lifts `PraatHNR +1.18 dB` (`p = 0.0123 *`), matches Base Dense `AB_PQ` (`p = 0.41`), `Comb` (`p = 0.25`), `Stereo` (`p = 0.45`).
* **`Pika 6-Step` Two Complementary Fixes (`N = 20`):**
  * `17_pika_6st_temprys_audtaper` (`141s`, zero extra cost over `135s` raw!): cuts `F0Jit` `-1.83c` (`p = 0.0073 **`), lifts `PraatHNR +1.31 dB` (`p = 0.0090 **`), trims `Comb` `-0.52` (`p = 0.0056 **`) — though still mono-narrow (`StM = 0.95`).
  * `18_pika_6st_postbase20_d065` (`176s`): kills `Comb` `-0.74` (`p = 0.0037 **`), un-collapses mono squeeze (`StM 0.947 → 0.836, p = 0.0001 ***`), lifts `AB_PQ` to `7.10`.

### B. Native-720p Front-Loaded Interleaved (`h3_interleaved_sync.py` + `clean_pin_audio` `t_a = 1.0`)
* **Warm timings on RTX 5090:** Raw `pi-H3 2-step + Spark 20% + DWD` = **`18.0s`** (`1280×704 × 124f`); Native-720p 2-Step Interleaved (`14st` mid-loop + `6st` polish) = **`54–56s`**.
* **Guitar (`s4242`):** `I4` (`56.1s`) & `I1` (`~73s` warm) hit **`AB_PQ = 7.07, PraatHNR = 6.4–6.6 dB` (nearly 2× Base Dense `3.6 dB` & 3.8× Post-Pass `1.7 dB`!), `Comb = 2.98, Sharp = 104–140`**, though `sync0` (`+0.028..+0.100`) still trails Base Dense (`+0.265`) — next sync test if desired is **Base-H3 high-sigma start (`σ = 1.0 → 0.72`) → `pi-H3` finish** (`I6`).
* **Dialog (`s4242`):** `D_I4` & `D_I5_CleanPin` (`54.1s` warm) both ran cleanly (`Sharp 276–283`, `peak sync +0.30 @ +1..2f`), with `PQ 6.16 / HNR 7.9 dB` vs Post-Pass `PQ 7.01 / HNR 10.1 dB` (suggesting bumping final polish from `6st d=0.35` → `10st d=0.50` for dialogue).
* **Rain Run Foley (`non_diegetic_music: N/A`):** Adding official H3 structured `overall_soundscape:` + `non_diegetic_music: N/A` completely eliminated hallucinated BGM (`HNR = -5.2 to -7.2 dB`), and `R_NoMusic_I4_2st_Interleaved` (`56.1s`) locked **`Sync0 = +0.165 @ 0f`** (>2× Raw's `+0.080 @ +3f`).
* **Full-Brightness 3-Way Discord Pack (12 clips, all `<9.4 MB`):** `/mnt/weights/ai/datasets/h3_motion_clock_phase2/overnight_v2/gpu0_audio_oracle/reels_hf_discord/side_by_side_3way_with_gold/`.

### C. `pi-H3 1.5` Adapter VRAM Anatomy & Measured SVD Rank Spectrum
* `pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors` (`2.192 GB`) patches in-place onto ONE Base-H3 backbone (no dual-model VRAM juggling):
  * `blocks 0..45`: already a **`390 MB` Rank-64 LoRA** (`out_proj, fc1, fc2` only — **`r=32` keeps `93.4–98.4%`** energy -> `195 MB`).
  * `50 × adaln_proj + final_layer`: **`79 MB`**.
  * `blocks 46..49`: **`1.08 GB` INT8 full replacements (`~2.16 GB` dequantized `"set"` patches)** — empirical SVD of $\Delta W = W_{\text{piH3}} - W_{\text{base}}$ shows `b49` (`28.7%` Δ) is **`92.4%` Rank-8 / `96.3%` Rank-64** (`~34 MB` at `r=64`), meaning the DiT adapter patch footprint could shrink **`~2.6 GB → ~308 MB` (~8.5× smaller)**!
  * `dwd_pixel_refiner`: **`642 MB`** (8-layer ViT pixel head tapping `blocks.49`, replaces 36-layer Video VAE).
  * `Pika 6-Step` (`1.96 GB`, `r=128`): **`r=32` keeps `95.8–97.4%`** (`~490 MB`, 4× smaller).

### D. Dylan's Permanent Comparison Video & HUD Rules (`2026-12-04`)
* **Standard 3-Way AV Comparison Format (MANDATORY for all AV comparison videos):**
  * **Panel 1 (LEFT, Amber):** `pi-H3 1.5 2-Step Raw` (fast baseline)
  * **Panel 2 (CENTER, Green):** Candidate method being evaluated
  * **Panel 3 (RIGHT, Gold):** `GOLD Base-H3 25-Step`
  * **100% untouched full brightness** (NO dimming/fade on inactive panels; active border + lit header + `AUDIO ON` / `MUTED` pills only), lossless-FLAC audio loudness-matched `-16 LUFS`, `<9.5 MB` for Discord.
* **Stage-2 DeRoPE Videos:** Always show live per-frame upper-right `Temporal: 1x Base → 2x/3x Ramp → 4x Burst` pill HUD on `*_kept.mp4` world-clock clips.
