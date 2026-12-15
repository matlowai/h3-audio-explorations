# Acknowledgements, Prior Art & Standards (`THANKS.md`)

`h3-audio-explorations` builds on open-source MiniMax-H3 audio/video tooling, diffusion acceleration papers, electroacoustic measurement standards, and sibling research repositories.

---

## Community MiniMax-H3 & Acceleration Projects

- **[`Adudeguyman/ComfyUI-H3-AudioRefine`](https://github.com/Adudeguyman/ComfyUI-H3-AudioRefine)** (v1.0.2, `frozen_cache.py` & `TECHNICAL.md`)
  - Pioneered frozen-video per-block caching (`H3FrozenVideoCache`, `hidden`/`kv` modes, `int4`/`fp8`/`bf16`, `VRAM`/`RAM`/`disk`, `refresh_interval`) via ComfyUI's stock `blocks_replace["dit"]` hook for audio-only refinement passes on MiniMax-H3 (~`5.7×` faster cached refinement steps on RTX 5090). Directly informs our interleaved cached-video multi-rate audio hypotheses (`hypotheses/01_turbo_audio_quality.md`).
- **[`samynhn/LiteCa`](https://github.com/samynhn/LiteCa)** (*LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration*, [arXiv:2612.06318](https://arxiv.org/abs/2612.06318))
  - Low-rank AdaLN gate factorization + Test-Time Correction (`TTC`) cutting MiniMax-H3 feature-cache memory `10–19.6 GiB → 0.84 GiB`. Directly motivates our **Modality-Split LiteCa** (caching 16k video tokens while running ~400 audio tokens uncached or at tighter anchor spacing).
- **[`alisson-anjos`](https://github.com/alisson-anjos)** (`ComfyUI-H3-Text-Encoders`, `TARA-H3`, `LatentFlow`, `ComfyUI-Molmo2-H3`, `Henge`)
  - Forward Plato's Key / `pk_lora` engineering notes, `Qwen3-VL-32B` Token-0 sink forensics (`rms ≈ 224`), shared temporal RoPE alignment (`TARA-H3`), and multi-GPU `pytorch_block_parallel` training on MiniMax-H3 & LTX-2.5 AV (`LatentFlow`).
- **MiniMax (`MiniMax-H3`), LightX2V / ModelTC, AnyFlow 2.0, Pika H3 Flex, `pi-H3 1.5`, LTX-2.5, Spark-Attn, Sol-Attn, SageAttention**
  - Underlying open-weight AV DiT models, distillation adapters, and attention kernels measured across this repository.

---

## Audio VAE, Codec & Perceptual Evaluation Ecosystem

- **MiniMax-H3 Audio VAE Lineage** (documented in `musubi-tuner/src/musubi_tuner/minimax_h3/audio_vae.py`):
  - **Descript Audio Codec (DAC)** encoder lineage (MIT), **NVIDIA BigVGAN / HiFi-GAN** decoder lineage (`Snake1d` / `SnakeBeta`, MIT), and **`junjun3518/alias-free-torch` / `julius`** Kaiser-windowed sinc anti-aliased resampling (Apache-2.0 / MIT).
- **Perceptual & Neural Audio Quality Toolkits:**
  - **Meta `audiobox_aesthetics`** (`PQ`, `CE`, `PC`, `CU` unified speech/music/SFX aesthetics)
  - **Praat / Parselmouth** (Boersma HNR & sub-cent F0 autocorrelation)
  - **UTMOS** (UTokyo-SaruLab), **NISQA** (Gabriel Mittag et al. — Noisiness, Coloration, Discontinuity, Loudness), **DNSMOS** (Microsoft P.808 / P.835 `SIG`/`BAK`/`OVRL`), **ViSQOL** (Google), **FAD** (Fréchet Audio Distance), **CLAP** (LAION), **ECAPA-TDNN / WavLM** speaker verification, and **Qwen3-ASR / Nemotron 3.5 Transcribe**.

---

## Electroacoustic, Loudspeaker & Broadcast Standards Referenced

- **IEC 60268-5** (*Sound system equipment – Part 5: Loudspeakers* — harmonic & two-tone / multitone nonlinear distortion)
- **SMPTE RP120 / DIN 45403 / CCIF (ITU-R O.41 / IEC 60268-3)** (standard two-tone IMD test protocols)
- **Klippel GmbH (Wolfgang Klippel)** (multitone distortion, Doppler/motor nonlinearities, and high-order impulsive **Rub & Buzz** QC analysis)
- **Earl Geddes & Lidia Lee** (**GedLee Metric $G_m$** — psychoacoustically weighted high-order nonlinear distortion)
- **Angelo Farina** (**Exponential Sine Sweep (ESS)** simultaneous linear impulse response + separated harmonic distortion orders & Cumulative Spectral Decay)
- **ITU-R BS.1770-4 / EBU R128 / ATSC A/85** (K-weighted integrated loudness `LUFS`, Loudness Range `LRA`, `dBTP` True Peak / inter-sample peaks)
- **ITU-R BS.1387 (PEAQ)** (Perceptual Evaluation of Audio Quality — Objective Difference Grade `ODG` & masking models)
- **Eberhard Zwicker & Hugo Fastl** (Bark critical-band loudness, **Roughness** in asper, **Sharpness** in acum)

---

## `matlowai` Sibling Research Repositories

- **`matlowai/musubi-tuner`** (`experiment/h3-clock-smear`): `audio_meter_v2.py`, GPU 0 `N=20` Audio/Sparsity Oracle Lab, 50×56 Universal Sync Head Atlas, mechanistic interventions, 3-seed causal ablation + SFX gate, and `minimax_h3` PyTorch model/VAE implementation.
- **`matlowai/DeTangle` & `DeltaScope`**: Closed-form conditional A-side LoRA surgery, Executor Re-Key (`32/32 → 0/39` spread), `Exp 6` H3 3-modality AdaLN MI, `Exp 10` `463 KB` zero-hook Kohya LoRAs (`53.6×` silencing), `Exp 29A/51B` Redirection-not-Negation, `Exp 43/44` LTX-2.5 `3.52 dB` locked-seed audio basin dial, `Exp 68/84/87/88` `4.1 MiB` `H3MiniJerkGuide v2`, `Exp 71` Dual-Shift Tail, and `Exp 84` binary `0/1` `NestedTensor` mask contract.
- **`matlowai/h3-platos-key`**: Stage 1B `B30/35` reverse Q-Former (`N=420`), `Exp A` `cProjCos` counterfactual verifier (`10/10` `orig_vs_blank`), `Exp D` bimodal `V→A` causal block X-Ray (`B00–04` & `B25–34`) + `±5` latent video time-shift sync, Part-2 720p acceleration bakeoff (AnyFlow 2.0, LiteCa, Spark, Sol, SLA), and Stage 2 `V→A` cross-model bridge roadmap.
- **`matlowai/ComfyUI-MAINodes`**, **`matlowai/ComfyUI-Dials`**, **`matlowai/ComfyUI-H3-Probe`**, **`matlowai/ComfyUI-AudioCPP`**, **`matlowai/flipbook`**, **`matlowai/kvdeck`**, **`h3-longform`** (`driftmeter`), **`ComfyUI-ModelCatalog`** (`h3-voice-lab`, `h3-radio-drama`, `sol_sa3` FP4 diagnosis), and **`embodied-run/village-zero-tts-bakeoff`**.
