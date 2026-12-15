# Acknowledgements, Prior Art & Standards (`THANKS.md`)

`h3-audio-explorations` builds on open-source MiniMax-H3 audio/video tooling, diffusion acceleration papers, electroacoustic measurement standards, and sibling research repositories.

---

## Community MiniMax-H3, Audio & Acceleration Projects

- **[`Alex240z`](https://github.com/Alex240z)** ([`ComfyUI-Multi-Take-Audio`](https://github.com/Alex240z/ComfyUI-Multi-Take-Audio), [`ComfyUI-SpectralHybridSampler`](https://github.com/Alex240z/ComfyUI-SpectralHybridSampler), [`H3-ImageSigmaFix`](https://github.com/Alex240z/H3-ImageSigmaFix), [`ComfyUI-H3-ReTime`](https://github.com/Alex240z/ComfyUI-H3-ReTime), [`ComfyUI-SelfRefiningSamplerPlus`](https://github.com/Alex240z/ComfyUI-SelfRefiningSamplerPlus), [`ComfyUI-DualScheduledLoRA`](https://github.com/Alex240z/ComfyUI-DualScheduledLoRA))
  - Exact log-sum-exp (`LSE`) split-attention merging for multi-take stereo audio sharing one video trajectory, spectral hybrid sampling, decoupled conditioning vs. solver sigma, and zero-reset LoRA scheduling.
- **[`fblissjr` (Fred Bliss)](https://github.com/fblissjr)** ([`ComfyUI-h3-explorations`](https://github.com/fblissjr/ComfyUI-h3-explorations), [`ComfyUI-AudioLoopHelper`](https://github.com/fblissjr/ComfyUI-AudioLoopHelper), [`LTX-2.3-22b-IC-LoRA-Audio-Only-Context`](https://huggingface.co/fbjr/LTX-2.3-22b-IC-LoRA-Audio-Only-Context), [`LTX-2 audio fork`](https://github.com/fblissjr/LTX-2/tree/audio-guidance-iclora-vtv), [`sepaudio`](https://github.com/fblissjr/sepaudio), [`audio-loop-lab`](https://github.com/fblissjr/audio-loop-lab))
  - Independent causal AV attention-head discovery (confirming 4/6 forward `A←V`, 2/5 reverse `V←A`, and the shared `B23.H50` hub against our local atlas), `ClauseVolume` exact LSE conditioning gain, `AudioRefRouter` depth-split + dynamic reference release, `SoundCues` 40 Hz procedural motion control, and audio-only vs. cross-modal IC-LoRA comparisons.
- **[`Adudeguyman/ComfyUI-H3-AudioRefine`](https://github.com/Adudeguyman/ComfyUI-H3-AudioRefine)** (v1.0.2, `frozen_cache.py` & `TECHNICAL.md`)
  - Pioneered frozen-video per-block caching (`H3FrozenVideoCache`, `hidden`/`kv` modes, `int4`/`fp8`/`bf16`, `VRAM`/`RAM`/`disk`, `refresh_interval`) via ComfyUI's stock `blocks_replace["dit"]` hook for audio-only refinement passes on MiniMax-H3 (~`5.7×` faster cached refinement steps reported on RTX 5090).
- **[`CodyNing/Soundwich`](https://github.com/CodyNing/Soundwich)** ([MiniMax-H3 impl](https://github.com/CodyNing/Soundwich/tree/main/minimax-h3), [arXiv:2610.00691](https://arxiv.org/abs/2610.00691), Apache 2.0)
  - Training-free native multi-stem audio generation on MiniMax-H3 with sound/quiet activation carriers and SAM 3 entity routing.
- **[`samynhn/LiteCa`](https://github.com/samynhn/LiteCa)** ([arXiv:2612.06318](https://arxiv.org/abs/2612.06318)) & **Westlake AGI Lab (`AVCache`)** ([arXiv:2612.11383](https://arxiv.org/abs/2612.11383))
  - Low-rank AdaLN feature caching + `TTC` (`LiteCa`) and cross-modal audio-always / video-residual caching (`AVCache`).
- **Additional 2026 Audio-Video Research Papers & Repos:**
  - [`HKUST-LongGroup/UniAVC`](https://github.com/HKUST-LongGroup/UniAVC) ([arXiv:2610.24791](https://arxiv.org/abs/2610.24791)), [`AviadDahan/SepGen`](https://github.com/AviadDahan/SepGen) ([arXiv:2610.11361](https://arxiv.org/abs/2610.11361)), [*Where Does Timbre Hide?*](https://arxiv.org/abs/2610.29150), [*Distill Locally, Schedule Globally*](https://arxiv.org/abs/2609.36324), [*MosaicAudio*](https://aclanthology.org/2026.emnlp-main.1013/), [*Pitch-Class Steering via Latent Probes*](https://arxiv.org/abs/2609.04516), [`xiaomi-research/controlfoley`](https://github.com/xiaomi-research/controlfoley) ([arXiv:2604.15086](https://arxiv.org/abs/2604.15086)), [*NAVA*](https://arxiv.org/abs/2605.30073), [*AV-FlowEdit*](https://arxiv.org/abs/2610.13072), [*AudEdit / EchoEdit*](https://arxiv.org/abs/2606.15149), [*PRISM-Bench*](https://arxiv.org/abs/2609.04867), [`Fraunhofer-IIS/ODAQ`](https://github.com/Fraunhofer-IIS/ODAQ), [*Addressing Tonal Weaknesses in Neural Audio Codecs*](https://www.nature.com/articles/s41598-026-66022-1), [*AudioX-Turbo*](https://arxiv.org/abs/2606.12555), [*UNITE-AUDIO*](https://arxiv.org/abs/2609.28206), [*EchoCache*](https://arxiv.org/abs/2608.02474), [`Tencent-Hunyuan/AuK`](https://github.com/Tencent-Hunyuan/AuK), [`matanby/AVControl`](https://github.com/matanby/AVControl), and [`MM-Speech/AudioEditSurvey`](https://github.com/MM-Speech/AudioEditSurvey).
- **MiniMax-H3 Open-Source Audio Community Contributors:**
  - [`loading-awesome/MiniMax-H3-Swift`](https://github.com/loading-awesome/MiniMax-H3-Swift), [`xyzDist/ComfyUI_Share_Files`](https://github.com/xyzDist/ComfyUI_Share_Files/blob/main/re-gen_audio.json) + [`rockerBOO/h3-latent-upscaler`](https://github.com/rockerBOO/h3-latent-upscaler) + [`pepikir/minimax-h3-speedup`](https://github.com/pepikir/minimax-h3-speedup), [`rauldlnx10/comfyui-MinimaxH3-FLVA-AudioRef`](https://github.com/rauldlnx10/comfyui-MinimaxH3-FLVA-AudioRef), [`Deveraux-Parker/minimax-h3-voice-api`](https://github.com/Deveraux-Parker/minimax-h3-voice-api), [`Rinne414/ComfyUI-MiniMaxH3-Tools`](https://github.com/Rinne414/ComfyUI-MiniMaxH3-Tools), [`sam598/h3-audio-injection`](https://github.com/sam598/h3-audio-injection), [`pippirium/ComfyUI-MiniMaxH3Audio`](https://github.com/pippirium/ComfyUI-MiniMaxH3Audio), [`ddfffss/MINIMAX-H3-music-empirical`](https://github.com/ddfffss/MINIMAX-H3-music-empirical), [`deepbeepmeep/WanGP`](https://github.com/deepbeepmeep/WanGP), [`Nebuluss/H3-AudioRetake-studio`](https://github.com/Nebuluss/H3-AudioRetake-studio), [`NexusFred/ComfyUI-NexusTools`](https://github.com/NexusFred/ComfyUI-NexusTools), [`badgids/ComfyUI-H3-ExactAudioLock`](https://github.com/badgids/ComfyUI-H3-ExactAudioLock), [`Brioch/ComfyUI-MiniMaxH3-Preview`](https://github.com/Brioch/ComfyUI-MiniMaxH3-Preview), [`media-apps-org/ComfyUI-MiniMaxH3-Context-Loop-Enhanced`](https://github.com/media-apps-org/ComfyUI-MiniMaxH3-Context-Loop-Enhanced), [`panghea/ComfyUI-MiniMax-H3-Inpaint-Tools`](https://github.com/panghea/ComfyUI-MiniMax-H3-Inpaint-Tools), [`ethanfel/ComfyUI-MiniMax-H3-Guide`](https://github.com/ethanfel/ComfyUI-MiniMax-H3-Guide), and [`T8mars/comfyui-minimax-h3-audio-T8`](https://github.com/T8mars/comfyui-minimax-h3-audio-T8).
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
