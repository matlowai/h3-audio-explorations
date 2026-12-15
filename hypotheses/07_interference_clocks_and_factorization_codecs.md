# Track 7 Hypotheses — Sampler Clocks, Training Interference, Factorized Codecs & Corruption Counterfactuals (`H41`–`H58`)

Integrates our second deep-mining pass (`research/SOURCE_INDEX.md §3` & `research/synthesis/FOUR_AXIS_SAMPLER_AND_CORRUPTION_TRAINING.md`). Every entry is an **untested H3 experiment**.

---

## Stage-0 Numerical & Sampler Correctness

### `H43` — Native Audio Carry vs. Legacy Derivative Scaling vs. Official Dual-Clock Parity *(Immediate — Before Any Repair Training!)*
* **Sources:** [cicalooo/ComfyUI-ShiftClockSampler](https://github.com/cicalooo/ComfyUI-ShiftClockSampler) · [starsFriday/ComfyUI-MiniMax-H3-LegacySampling](https://github.com/starsFriday/ComfyUI-MiniMax-H3-LegacySampling)
* **Mechanism:** Compare official reference H3 inference, current ComfyUI `ModelSamplingAV` carry, legacy v0.30 derivative scaling, and independent dual-clock rectified-flow integration (`ShiftClockSampler`) at matched seeds/prompts — logging exact step-by-step `z_a(s)` latents and `32 kHz` lossless FLACs. Ensures we never train repair guides to compensate for avoidable numerical solver bugs!

### `H44` & `H58` — Four-Axis Decoupled Sampler State (`H44`) & Long-Form Semantic Mask Separation (`H58`)
* **Sources:** [xmarre/MiniMax-H3-Flow-Aligned-Regenerate](https://github.com/xmarre/MiniMax-H3-Flow-Aligned-Regenerate) · [xmarre/ComfyUI-H3-Continuum-Plus](https://github.com/xmarre/ComfyUI-H3-Continuum-Plus) · [seitanism/ComfyUI-H3-Motion-Context-MultiRef](https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef) · [filliptm/ComfyUI-FL-MiniMaxH3](https://github.com/filliptm/ComfyUI-FL-MiniMaxH3)
* **Mechanism:** Independently control `(Integration σ, Conditioning σ, Fractional Update Mask, Binary Context Mask)` (`FOUR_AXIS_SAMPLER_AND_CORRUPTION_TRAINING.md §2`). Retains `16`-tick (`400 ms`) smooth numerical overlap while keeping H3's internal `denoise_mask_conds` strictly binary — curing both `Exp 84` golden runes and long-form continuation gibberish/repeated dialogue (`H58`).

---

## Catastrophic Interference & Modality-Constrained Audio Training

### `H41` — Reproduce `AcademiaSD` Audio-Only LoRA Video Collapse & Repair via `DeTangle` *(Very High)*
* **Source:** [AcademiaSD/AcademiaSD_LoRAlab-MiniMax-H3](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-MiniMax-H3) (+ `Fizgig` `B34–49` late-block observation).
* **Mechanism:** Controlled 6-arm fixed-rank comparison: (1) Full-50 audio-only LoRA (reproduce collapse), (2) Audio + diverse video anchors, (3) `B34–49` late-block LoRA, (4) Audio-only dedicated projections + AdaLN `row 2`, (5) Post-training `DeTangle` A-side surgery orthogonal to $G_{\text{vid+txt}}$ (`H41`), and (6) Online orthogonal gradient projection (`H42`).

### `H42` — Online Video-Orthogonal Gradient Constraints During Audio LoRA Training *(Very High)*
* **Mechanism:** Precompute video+text activation covariance $G_{\text{vid+txt}}$ across diverse clips once; during audio LoRA training, project shared-layer weight gradients into the approximate null space of $G_{\text{vid+txt}}$ every optimizer step — testing whether high-fidelity voice/foley/music LoRAs can train cleanly with **zero unrelated video anchor clips**.

---

## Measurement-Defined Acoustic Factorization & Disentangled Reference Mods

### `H45` — Disentangled Acoustic RefMods *(Independent Identity, Prosody & Environment)* *(Very High)*
* **Sources:** [MiniMaxH3Mod](https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod) · [H3RefMods](https://github.com/JaredTherriault/ComfyUI-H3RefMods) · [Reference-Library](https://github.com/nikaskeba/ComfyUI-Minimax-H3-Reference-Library) · [RefMods-Lab](https://github.com/entert-ai/ComfyUI-H3-RefMods-Lab) · [ND-H3-RefLoaders](https://github.com/neural-dreamer/ComfyUI-ND-H3-RefLoaders) · [Adudeguyman REFMODS.md](https://github.com/Adudeguyman/ComfyUI-Fantastic-MiniMaxH3-PromptBuilder/blob/main/REFMODS.md) · [DAIEN-TTS (`arXiv:2608.03011`)](https://arxiv.org/abs/2608.03011)
* **Mechanism:** Upgrade monolithic saved reference latents into **four orthogonal reusable RefMod slots** (`voice_identity`, `prosody/delivery`, `room_environment`, `acoustic_texture`) backed by `H15`/`H46` subspace projections — and track **reference reconstruction vs. actual text-encoder-declared utilization** (flagging `AcademiaSD`'s ignored-ref pitfall!).

### `H46` — `MSRCodec`-Supervised H3 Representation Probes *(Very High)*
* **Sources:** [herbertLJY/MSRCodec](https://github.com/herbertLJY/MSRCodec) (Interspeech 2026) · [francescobrigante/SAGE](https://github.com/francescobrigante/SAGE) · [discrete-speech/DSA-Tokenizer](https://github.com/discrete-speech/DSA-Tokenizer) · [kaistmm/AdaptVC](https://github.com/kaistmm/AdaptVC) · [AsakaTigar/ATRIE](https://github.com/AsakaTigar/ATRIE)
* **Mechanism:** Don't replace H3's VAE — use `MSRCodec`'s 4 factorized streams (**Semantic, Timbre, Prosody, Residual**) and `SAGE`'s semantic stereo representations as **external probe teachers** across H3's 50 blocks × `σ_a` to map exactly where H3 already separates what was said, who said it, how it was said, and fine acoustic texture!

### `H47` — Query-Selective Acoustic Reference Extraction (`Point-and-Play`) *(High)*
* **Source:** [User-tian/Point-and-Play](https://github.com/User-tian/Point-and-Play)
* **Mechanism:** Use cue-gated statistics pooling over a mixed reference recording + semantic query (e.g., *"the woman's voice"*, *"the diesel engine"*, *"the cello"*, *"the reverberant room without speech"*) to extract a selective acoustic conditioning representation rather than dumping the entire mixed WAV into `<Audio 1>`.

### `H48` — Acoustic-Only Semantic Conditioning Bridge (`T8` + `h3-platos-key`) *(High)*
* **Sources:** [T8 Semantic Bridge Trainer](https://github.com/T8mars/MinimaxH3_Semantic_Bridge_Trainer-T8) · [SEMANTIC_BRIDGE_EXP.md](https://github.com/T8mars/comfyui-minimax-h3-audio-T8/blob/main/docs/SEMANTIC_BRIDGE_EXP.md) · [HF Weights](https://huggingface.co/speach1sdef178/MiniMax-H3-Semantic-Bridge)
* **Mechanism:** Compare Original vs. BUNNY vs. native conditioning at matched seeds on *actual generated audio*, and test training an **acoustic-only conditioning-space bridge** (orthogonal to visual prompt directions) that enriches `Qwen3-VL` Layer-50 tokens with acoustic control without disturbing visual generation.

### `H53` — `Plug-and-Steer` Latent Source-Selection Matrix $f' = (I + gW)f$ *(High)*
* **Source:** [kaistmm/Plug-and-Steer](https://github.com/kaistmm/Plug-and-Steer) (Interspeech 2026)
* **Mechanism:** Learn a compact residual linear transformation $f' = (I + gW)f$ inside frozen H3 blocks (with gain $g$ driven by visual lip/action cues or user sliders) that selects which competing acoustic source (`Soundwich` branch or latent speaker) is expressed — uniting `Plug-and-Steer` with `Dials` and `DeTangle`.

### `H54` & `H56` — Stereo Mid-Side Latent Atlas (`H54`) & Spatial Trajectory Conditioning (`H56`)
* **`H54` (High):** Because H3's Audio VAE encodes L and R **independently with shared weights** (`[B, 32, 2, A]`), explicitly map Mid `(z_L + z_R)/2` vs. Side `(z_L - z_R)/2` latent interventions to separate **stereo codec reconstruction** from **DiT stereo generation** (targeting Pika's mono collapse and `Sol`/`SLA` stereo decoherence directly in M/S latent space!).
* **`H56` (Exploratory — 4D Scene Bridge):** Port [lingfengyao/PhysWave](https://github.com/lingfengyao/PhysWave)'s physics-guided 3D sound-source trajectory conditioning into H3 audio conditioning for spatially moving sources in future 4D scene generation.

---

## Deliberate Synthetic Corruption Counterfactuals, Bounded Dials & Confidence Infill

### `H49` & `H50` — Synthetic Corruption Counterfactual Training (`H49`) & Psychoacoustically Bounded Dials (`H50`)
* **Sources:** [henricksmedia/shimmer](https://github.com/henricksmedia/shimmer) ([SHIMMER-RESEARCH.md](https://github.com/henricksmedia/shimmer/blob/main/docs/SHIMMER-RESEARCH.md), [STEP6-FIXES.md](https://github.com/henricksmedia/shimmer/blob/main/docs/STEP6-FIXES.md)) · [ollisulopuisto/earshot](https://github.com/ollisulopuisto/earshot) · `FOUR_AXIS_SAMPLER_AND_CORRUPTION_TRAINING.md §5`.
* **Mechanism:** Generate thousands of paired `(Clean, Calibrated Defect)` audio latents (comb, wobble, mono, THD, IMD, shimmer, whistles, sibilance, boxy mids, reverb leakage, clicks) at near-zero compute to build artifact-specific repair `Dials` and pretrain `H3MiniAudioGuide` specialists (`H49`), capping repair gain with a **psychoacoustic legitimate-signal removal bound** (`H50`) and validating on real Turbo failures.

### `H51` — Asymmetric Acoustic-Pathway Attention Precision (`StripeAttn` / `Sol³` / `keboqi`) *(High)*
* **Sources:** [StripeAttn (`arXiv:2612.12344`)](https://arxiv.org/abs/2612.12344) · [FofGofx/sol3](https://github.com/FofGofx/sol3) · [Tencent-Hunyuan/Prism](https://github.com/Tencent-Hunyuan/Prism) · [veda-sparse/Veda-on-ComfyUI](https://github.com/veda-sparse/Veda-on-ComfyUI) · [KingGore/ComfyUI_sol-attn_Blackwell](https://github.com/KingGore/ComfyUI_sol-attn_Blackwell) · [keboqi/minimax-h3](https://github.com/keboqi/minimax-h3)
* **Mechanism:** Keep `A→A`, `Ref→A`, `V→A` (and causal `A→V` articulation heads) at full BF16/FP32 dense precision while aggressively sparsifying/quantizing `V→V` (`95%` of tokens).

### `H52` & `H55` — External Restoration Teacher (`SonicMaster`, `H52`) & Confidence-Gated TF Infill (`SpectraMend`, `H55`)
* **`H52` (High — [AMAAI-Lab/SonicMaster](https://github.com/AMAAI-Lab/SonicMaster), ICML 2026):** Use `SonicMaster` to propose restored audio targets from degraded H3 renders, **strictly rejecting any hallucinated/content-altered candidates** via `WER`/`ECAPA`/`SI-SDR` gates before distilling verified improvements into `H3MiniAudioGuide`.
* **`H55` (Very High — [lionelfragniere/SpectraMend](https://github.com/lionelfragniere/SpectraMend)):** Detect degraded time-frequency regions with `H22`/`H35` confidence maps and blend regenerated audio **only** where confidence is low, keeping clean audio bit-faithful.

### `H57` — Reference Speech Leakage & Dialogue Repetition Benchmark *(Very High)*
* **Sources:** [MiniMax-AI/MiniMax-H3#95](https://github.com/MiniMax-AI/MiniMax-H3/issues/95) · [AcademiaSD](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-MiniMax-H3) · our `h3-voice-lab` babble/containment measurements.
* **Mechanism:** Add an explicit **Reference Leakage & Repetition Stress Suite** inside `benchmarks/BENCHMARK_TRAJECTORIES.md` (`T4`) measuring (1) exact n-gram leakage of *reference* words into target speech, (2) unsolicited/repeated target phrases, and (3) reference utilization rate vs. reconstruction fidelity.
