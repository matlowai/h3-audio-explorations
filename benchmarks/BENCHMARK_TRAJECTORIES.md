# Benchmark Trajectories (`benchmarks/BENCHMARK_TRAJECTORIES.md`)

Six repeatable benchmark tracks governing all future experiments in `matlowai/h3-audio-explorations`. Every track defines its **exact dataset/strata**, **controls**, **primary metrics**, **runtime tier**, and **success gate**.

---

## Trajectory 1 — Low-Step Turbo Audio Recovery (`T1`) & First 8-Arm Repair Bakeoff
* **Target:** `pi-H3 1.5 (2st/4st)`, `AnyFlow 2.0 (4st)`, `Pika Flex (6st)`, `LightX2V (4st/5st)`.
* **Dataset:** Standard `N = 20` native 720p (`1280×704 × 124f`) 4-stratum suite (`5` seeds × `{dialog_cafe, broadway_vocal, guitar_studio, action_blade_rain}`), pre-AAC lossless `32 kHz` FLAC normalized to `-23 LUFS` — expanded with **[PRISM-Bench](https://arxiv.org/abs/2609.04867) visibility stratification** (*visible on-screen vs. off-screen vs. mixed sources*), plus a fast `32×32` triage mirror (`~15 s` for 20 clips).
* **Controls:** Raw Turbo baseline (floor), `Base 25st + Spark 20%` (Gold oracle), `PostVideoAudioPass d=0.65` (known `+40 s` ADR baseline).

### Immediate Priority — First 8-Arm Audio Repair Baseline Bakeoff *(Locked Video, Seed, Checkpoint & Initial Turbo Audio)*
Before training new adapters, establish the exact speed-vs-quality Pareto across existing repair & caching mechanisms on identical locked inputs:

| Arm | Method | External / Local Reference | Notes & Controls |
| :--- | :--- | :--- | :--- |
| **`A`** | Raw 4-Step Turbo | Local baseline (`AnyFlow2` / `pi-H3` / `LightX2V`) | Unrepaired floor |
| **`B`** | `H3PostVideoAudioPass` (`Base 20st`, `d=0.65`) | `code/comfy_nodes/h3_av_lab.py` | Known `+40 s` ADR baseline |
| **`C`** | `Adudeguyman/ComfyUI-H3-AudioRefine` (uncached) | [ComfyUI-H3-AudioRefine](https://github.com/Adudeguyman/ComfyUI-H3-AudioRefine) | Native mask exact reference |
| **`D`** | `AudioRefine` + `H3FrozenVideoCache` (`hidden`/`int4`) | [frozen_cache.py](https://github.com/Adudeguyman/ComfyUI-H3-AudioRefine/blob/main/TECHNICAL.md) | Cached video context (`~5.7×`/step reported) |
| **`E`** | `xyzDist` Half-Res Video Latent (`0.5×`, `75%` fewer video tokens) | [re-gen_audio.json](https://github.com/xyzDist/ComfyUI_Share_Files/blob/main/re-gen_audio.json) | *Add clean pixel-downscaled `VAE.encode` sub-control (`E2`) to test our `Exp 69` `bilinear(z)` off-manifold lesson!* |
| **`F`** | Quarter-Res Video Latent (`0.25×`) + Selective Mouth/Hand ROI (`F2`) | `H27` | Tests uniform vs. causal-ROI visual context compression |
| **`G`** | `Alex240z` 4-Take Audio Reroll (`reroll_audio_only`) | [ComfyUI-Multi-Take-Audio](https://github.com/Alex240z/ComfyUI-Multi-Take-Audio) | Exact LSE split-attention multi-take + auto-select (`H38`) |
| **`H`** | **`Alex240z` Multi-Take + `AudioRefine` Frozen Cache *(New!)*** | `H26` / `H37` | Combined shared-cache multi-take architecture |

* **Primary Metrics:** Wall time, peak VRAM & host RAM, `AB_PQ`, `PraatHNR`, `F0Jit_c`, `shimmer`, `CombPk`, `StCorrM`, `BW95`, `Click`, **Zwicker Roughness/Sharpness**, **NISQA** & **DNSMOS (`SIG/BAK`)**, **WER/CER**, **40 Hz click ratio**, `Sync0`, `Vid PSNR/Lap`, and human blind A/B check.
* **Gate:** Must improve harmonic strata (`F0Jit`, `HNR`, `CombPk`, `StCorrM`) **without** breaking `action_blade_rain` (`ΔAB_PQ ≥ -0.15`), without drifting video, and at a strict Pareto win in wall time vs `PostVideoAudioPass`.

---

## Trajectory 2 — Electroacoustic Distortion & Codec Bench (`T2`)
* **Target:** H3 `DAC + BigVGAN` Audio VAE (`FP32` vs `BF16`), sparse/quantized attention (`Spark`, `Sol`, `SLA`, `Sage`, `kvfp4s`), caching (`LiteCa`, `H3FrozenVideoCache`), and Turbo/fine-tuned DiTs.
* **Dataset:** `SYNTHETIC_VAE_AND_DIT_TEST_BENCH.md` stimuli `S1–S10` (`32 kHz` float64 deterministic WAVs).
* **Primary Metrics:** Order-resolved **THD (`H2/H3` vs `H4–H10`)**, **THD+N**, **SMPTE `60+7k` IMD%**, **32k-CCIF `11+12k` IMD%**, **32-Tone Multitone `MTDR` (dB)**, **Klippel Rub & Buzz**, **GedLee $G_m$**, **40 Hz stride sidebands**, **Farina ESS frequency/phase/CSD `-30 dB` decay**, **True Peak `dBTP`**, **Crest/PSR**, and **L/R stereo crosstalk (dB)**.
* **Gate:** Fast `<60 s` regression check for every new audio model, VAE tweak, quantization kernel, or sampler change.

---

## Trajectory 3 — Audio Characteristic Separation (`T3`)
* **Target:** Hypotheses `H3.1`, `H2.1`, `H2.4`, `H4.1` (independent control of **background noise**, **room reverb**, **non-diegetic BGM**, **diegetic SFX**, and **foreground dialogue**).
* **Dataset (`32×32` fast + 720p verify, `N = 20`):**
  - 5 clean studio dialogues (test injecting/keeping noise, reverb, BGM cleanly at `0`),
  - 5 noisy/reverberant/cafe dialogues (test suppressing noise/reverb without hurting voice),
  - 5 action/foley scenes prone to BGM hallucination (test hard BGM kill without muting foley!),
  - 5 mixed dialogue + foley + music scenes (test independent stem balance).
* **Primary Metrics:** **DNSMOS P.835 (`SIG` vs `BAK` vs `OVRL`)**, **NISQA (`Noisiness`, `Coloration`, `Discontinuity`)**, **Demucs/SepFormer stem energy ratios (`dB` vocal / BGM / residual)**, **MTF/STI** (reverb clarity), **ASR WER**, **ECAPA speaker retention**, and **720p `Vid PSNR`**.
* **Gate:** Target attribute shifts **`≥ 8–12 dB`** (or `≥ 0.5` DNSMOS `BAK` / NISQA axis) while non-target axes stay locked (`ΔWER ≤ 0.02`, `ECAPA ≥ 0.90`, `Vid PSNR > 40 dB`).

---

## Trajectory 4 — Reference Audio Exact Match vs. Voice Timbre Influence (`T4`) & Leakage Gate (`H57`)
* **Target:** Hypotheses `H3.2`, `H3.3`, `H3.4`, `H3.5`, `H4.1`, `H45`, `H47`, `H57` on `ref2va` / `FLVA-AudioRef` (`ref_audio_0..2`).
* **Dataset (`32×32`, `N = 28` paired cells):**
  - **Cell A (Clean Timbre + Opposite Emotion Prompt):** Neutral clean ref → Rage / Contempt / Exhaustion / Tender prompt (tests emotion freedom vs identity lock; closes `H3.5`).
  - **Cell B (Dirty/Noisy/Reverberant Ref + Clean Studio Prompt):** Noisy cafe / heavy-reverb / BGM-contaminated ref → Clean dry studio booth prompt (tests **anti-leakage**: copy voice timbre ONLY, drop reference background noise & room).
  - **Cell C (Exact Match Ladder, `γ ∈ [0.0, 0.25, 0.50, 0.75, 1.0]`):** Sweep smooth interpolation from prompt-only → timbre-only → full acoustic/environment match (using exact-waveform bypass when verbatim audio output is desired).
  - **Cell D (Inverted Environment-Only Ref):** Copy room/ambience from ref onto a *different* prompted speaker.
  - **Cell E (`H57` Reference Speech Leakage, Dialogue Repetition & Utilization Stress Test):** Informed by [MiniMax-AI/MiniMax-H3#95](https://github.com/MiniMax-AI/MiniMax-H3/issues/95) and [AcademiaSD](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-MiniMax-H3) — pass speech references containing distinct spoken phrases under both declared and undeclared text-encoder payloads, explicitly scoring: (1) **reference-phrase n-gram leakage** into target speech, (2) **unsolicited / repeated target phrases**, and (3) **reference utilization vs. reconstruction gap** (distinguishing an accurately reconstructed reference from one the generator actually uses!).
* **Primary Metrics:** `ECAPA-TDNN` / `WavLM` speaker cosine (to ref), `DNSMOS BAK` & `NISQA Noisiness` (noise bleed), `RT60`/MTF (reverb bleed), `driftmeter.breath_events` & F0/tilt distance (prompted emotion adherence), `WER/CER`, **reference n-gram leak rate**, **phrase repetition rate**, voiced duration (zero `0.06 s` collapse), and **PEAQ / ViSQOL / Zimtohrli** (at `γ = 1.0` exact-match endpoint).
* **Gate:** Strict Pareto domination over stock `voice_identity_only` and `voice_timbre_and_performance` — maintaining `≥ 90%` of raw speaker cosine while slashing noise/reverb bleed, `0%` collapse, and `0%` reference word leakage.

---

## Trajectory 5 — Bidirectional A/V Foley & Lip-Sync (`T5`)
* **Target:** `H1.2` (interleaved cached multi-rate), `H2.2` (sync-head gain & Audio-RoPE micro-offset), `H4.3` (`B00–04 + B25–34` `V→A` engine).
* **Dataset (`N = 12` native 720p clips):** 4 punctate foley impacts (`bottlebreak`, `windowcrash`, `droneimpact`, `katana_clash`), 4 close-up English dialogue clips, 4 musical performance clips (`guitar_studio`, `broadway_vocal`, `drummer`, `piano`).
* **Controls:** Stock Dense Base 25st, one-way `PostVideoAudioPass` ADR, wrong-clip video swap, and `±5` latent video time-shift check (`Exp D`).
* **Primary Metrics:** `Sync0` (0-frame onset correlation), **impact peak lag error (`ms`)**, **lip-sync AV offset / LSE-C** (when folded in from external repos), `audio_meter_v2`, and visual sharpness.
* **Gate:** Impact lag error `< ±40 ms` (`±1` video frame) while matching Base audio quality.

---

## Trajectory 6 — Continuous Steering Monotonicity vs. Visual-Drift Pareto (`T6`)
* **Target:** `H2.1` (2D depth H3 audio basins & `<500 KB` contrastive LoRA sliders), `H2.3` (`cProjCos` audio reranking), `H2.4` (hidden acoustic prefix).
* **Dataset:** `10` unseen prompts × locked seed × `5` slider points (`s ∈ {-1.0, -0.5, 0.0, +0.5, +1.0}`).
* **Primary Metrics:** Per-axis **Spearman monotonicity `ρ`** against target acoustic feature, **cross-axis leakage matrix** (steering warmth shouldn't spike clicks or collapse stereo), **`Vid DINO` / `PSNR` drift**, and `AB_PQ` floor.
* **Gate:** `|ρ| ≥ 0.85` on target acoustic axis, `Vid DINO < 3.0` (`Vid PSNR > 35 dB` for audio-only dials), `ΔAB_PQ ≥ -0.25`.
