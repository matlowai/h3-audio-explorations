# Consolidated Audio Codebase (`code/`)

All existing MiniMax-H3 audio meters, ComfyUI custom nodes, mechanistic interpretability probes, and experiment runners consolidated from across `/mnt/work` and `/mnt/weights`. Exact original paths are recorded in [`../results/PROVENANCE_INDEX.json`](../results/PROVENANCE_INDEX.json).

> **External node reference (not copied here):** [`Adudeguyman/ComfyUI-H3-AudioRefine`](https://github.com/Adudeguyman/ComfyUI-H3-AudioRefine) is installed locally at `/mnt/work/ai/apps/ComfyUI/custom_nodes/ComfyUI-H3-AudioRefine` (`nodes.py`, `frozen_cache.py`, `TECHNICAL.md`) and implements `H3FrozenVideoCache` for cached audio-only refinement passes.

---

## 1. Meters & Signal Forensics (`code/meters/`)

| File | Role | Calibration Status |
| :--- | :--- | :--- |
| `audio_meter_v2.py` | **Primary calibrated meter** (`-23 LUFS` pre-AAC FLAC): Meta `audiobox_aesthetics` (`PQ/CE/PC/CU`), Praat Boersma HNR, sub-cent parabolic `f0_jit_cents`, ToneSNR-gated IEEE THD%, comb cepstral peak, band-wise `StCorrM`, harsh `2–5 kHz`, fizz `6–16 kHz`, `BW95`, PSR, `click_spike_ratio`. | **Calibrated:** Gate 1 **11/11 PASS**; Gate 2 (`N=20`) `f0_jit_cents` `p=0.0004`. |
| `h3_av_metrics.py` | Native 720p Part-2 A/V metric suite (`SpecSNR`, `HNR`, `WinTHD`, `Ref SI-SNR`, `Harsh`, `Fizz`, `BW95`, `Comb`, `StCorrM`, `Click` + video PSNR/SSIM/Laplacian/Jerk). | Active (`2026-12-14` Part-2 bakeoff). |
| `driftmeter/meter.py` & `test_meter.py` | Long-form audio continuation drift meter (`seam()`, `chain()`, and `breath_events` >110 ms low-arousal emotion discriminator). | Synthetic-verified (`17` unit tests). |
| `driftmeter/transient_probe.py` | Impulse/attack/crest probe used to quantify Phase Vocoder vs WSOLA transient blunting in `H3AudioRecover`. | Active DSP tool. |
| `driftmeter/av_alignment_probe.py` | Cross-correlates video hold-maps against audio onset envelopes. | Active DSP tool. |
| `foley_onset_baseline.py` | Exact 80 Hz spectral-flux foley onset detector with 2,000-draw circular-shift null test vs `H3JerkOracle`. | Active DSP tool (`2026-08-20`). |
| `legacy/audio_quality_meter_v1_deprecated.py` | **DEPRECATED v1 meter** (Dec 1, 2026). Preserved strictly for forensics against the Dec 2 peer audit. | **Invalidated** (see `docs/KNOWN_TRAPS_AND_AUDITS.md`). |

---

## 2. Custom ComfyUI Audio Nodes (`code/comfy_nodes/`)

| File | Key Nodes / Mechanisms |
| :--- | :--- |
| `h3_av_lab.py` | `H3PostVideoAudioPass` (frozen-video Base-20 audio polish/ADR), `H3TempRYS`, `H3AudioTaper`, `H3SparkAttn`, `H3SolAttn`, `SolAttnBlockProbe`. |
| `h3_interleaved_sync.py` | `H3InterleavedAudioLeadSampler` (Split Step-0 audio-lead pivot) & `H3MultiRateAudioSubstepSampler` (`15+15`, `30+20`, `8+8+8+12` continuous Base audio sub-steps; see `hypotheses/01_turbo_audio_quality.md` for the two known speed/timestep fixes). |
| `h3_mech_interventions.py` | `H3AudioLatentFilter` (40 Hz bilateral 3-gram filter), `H3SyncHeadBooster` (universal `A←V` / `V←A` head gain scaling), `H3BaseTail46Patch` (hybrid `b46–49` Base swap), and `H3HiddenLinearPatch` (OOD `b48–49` affine/Procrustes probe). |

---

## 3. Mechanistic Interpretability Probes (`code/mech_interp/`)

| File | What It Measures |
| :--- | :--- |
| `run_mech_interp_xray.py` & `analyze_mech_interp_atlas.py` | 50×56 Universal A↔V Sync Head Atlas (`r=0.926` `A←V`, `r=0.880` `V←A`), per-block `pi-H3` vs Base audio CKA (`B36–49` cliff), OOD Plato's Key on `h_aud[b]`, and 40 Hz audio latent N-gram `R²`. |
| `run_mech_interventions_lab.py` | Single-seed screen (`I0–I9e`), 3-seed causal ablation (`N=12`/arm), and `action_blade_rain` SFX gate. |
| `probe_fp4_audio_segments.py` | Real-tensor offline `kvfp4s` FP4 attention probe (`S=28,931`, K vs V ablation) that led to the `exact_av_rows` fix. |
| `run_wave2_audio_xray.py` | 50-block Pika LoRA `qkv_aud` / `fc1_aud` weight & activation divergence scan. |
| `run_wave8b_track3_gate.py` | Block-32 hidden-state RYS vs `(h_base - h_pika)` cosine diagnostic (`mean cos = -0.4034`, proving why scalar RYS fights audio). |

---

## 4. Experiment Runners (`code/runners/`)

| File | Experiment |
| :--- | :--- |
| `overnight_gpu0_audio_oracle.py` | Full `N=20` (18 arms × 20 clips = 360 native 720p FLACs) Audio & Sparsity Oracle Lab. |
| `run_multirate_av_shootout.py` | Multi-Rate ODE shootout (`15+15`, `30+20`, `8+8+8+12`) on `guitar_studio` & `dialog_cafe`. |
| `run_native720_interleaved_lab.py` & `run_dialog_rain_interleaved_gpu1.py` | Native 720p interleaved audio-lead & `non_diegetic_music: N/A` foley/dialogue sync labs. |
| `run_guitar_sync_lab.py` | 512×288 low-res Base-20 draft → 720p `pi-H3` bidirectional sync test (rejected for sharpness/richness drop). |
| `overnight_v3_single_gpu.py` | Hybrid high-sigma Base→`pi-H3`, SVD-slimmed `pi-H3` (`keepb49`), 40 Hz boundary click audit, and Complex STFT Audio MFSR. |
| `run_wave8a_audio_sampler_lab.py` & `build_pika_spectral_loras.py` | Historical Dec 1 sampler/taper/spectral-SVD LoRA tests (evaluate any re-runs with `audio_meter_v2.py`!). |

---

## Running Environments (Blackforge)

- **Calibrated Audio Metering (`audio_meter_v2.py`):** `/mnt/weights/ai/datasets/h3_motion_clock_phase2/eval_venv/bin/python` (includes `audiobox_aesthetics`, `parselmouth`, `pyloudnorm`, `scipy`, `soundfile`).
- **PyTorch / Musubi-Tuner H3 Inference & Probing:** `PYTHONPATH=/mnt/work/AI/musubi-tuner/src /mnt/work/AI/musubi-tuner/.venv/bin/python`
- **ComfyUI / Custom Nodes:** `/mnt/work/ai/venvs/comfyui-cu132/bin/python`
