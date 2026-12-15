# MiniMax-H3 Audio Architecture & Measured Internal Mechanisms

Verified architectural details read directly from `musubi-tuner/src/musubi_tuner/minimax_h3/{model.py,audio_vae.py,packing.py,generation_inputs.py}`, `ComfyUI-H3-AudioRefine/TECHNICAL.md`, and our empirical probes.

---

## 1. Audio VAE Codec (`audio_vae.py`)

* **Lineage:** Descript Audio Codec (**DAC**) encoder (`Snake1d` activations) + NVIDIA **BigVGAN** decoder (`SnakeBeta` + anti-aliased Kaiser-windowed sinc `Activation1d`, `up_ratio = down_ratio = 2`, `kernel_size = 12`).
* **Sample Rate & Stride:** **`32,000 Hz` stereo** (Nyquist = **`16,000 Hz`**), total temporal downsampling stride `(2, 4, 4, 5, 5) = 800 samples` → **`40 Hz` latent frame rate** (`25 ms/latent frame`).
* **Latent Tensor Shape:** `[B, 32, 2, A]` — `32` channels × `2` stereo channels (`L/R` encoded separately, packed as `2 * A` tokens in the DiT!).
* **Convolutional Receptive Field Consequence:** Because the DAC/BigVGAN conv stack spans wide temporal neighborhoods, **dropping/repeating latent frames breaks transients and vocoder continuity** (`transient_probe.py`); temporal retiming must stay in waveform space (or run inside the DiT).
* **Known Codec Artifacts:**
  * `+10 to +17 dB` noise-floor step at `t ≈ 20 ms` (`t=0` Audio-VAE edge).
  * Subtle **40 Hz latent boundary click lattice** (`Base 25st = 1.141`, `pi-H3 2st = 1.191`, `Pika 6st = 1.288`, `N=8` clips/arm).

---

## 2. Single-Stream Packed DiT Architecture (`model.py`, `packing.py`)

MiniMax-H3 is a **50-block Pre-Norm single-stream DiT** (`hidden_size = 5376`, `ffn_hidden_size = 14336`, `56` attention heads × `head_dim = 128` → **`7168`-wide projected `Q/K/V`**):

```text
Packed sequence (full bidirectional self-attention, no cross-attention split):
[ text (Qwen3-VL-32B L50 -> condition_proj 5120->5376 -> 2-layer TokenRefiner)
| visual_condition & audio_condition (ref_audio_0..2 via audio_patch_proj 32->5376)
| target_audio (2 * A tokens, ~400 tokens for 5s = ~1–2.5% of 720p sequence!)
| target_video (~16,000–37,000 tokens at 720p/768p) ]
```

* **Audio Input / Output Projections:** `audio_patch_proj = nn.Linear(32, 5376)` (FP32); `FinalLayer` projects `5376 → 32` separately for audio vs `24` for video.
* **3-Modality AdaLN (`AdalnProj`):** Each of the 50 blocks outputs `6 * 5376 * 3` modulation parameters (`shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp`) indexed by disjoint segment rows:
  * `row 0` = video, `row 1` = text, **`row 2` = audio**.
  * Pruned checkpoints replace the sinusoidal embedder with a `[1025, 8]` FP32 lookup table (or load-time rank-$r$ SVD basis) — the exact weight-side dual of **LiteCa's** temporal low-rank AdaLN property!
* **Dual-Clock Sigma Schedule (`ModelSamplingAV`):**
  * Video uses `shift_video = 12.0`; Audio uses `shift_audio = 3.0` (`audio_scale = 4.0`).
  * **Crucial low-step consequence:** On a 4-step schedule (`base_σ = [1.0, 0.75, 0.50, 0.25, 0.0]`):
    * Video sigmas (`s=12`): `[1.0, 0.973, 0.923, 0.800, 0.0]`
    * Audio sigmas (`s=3`): **`[1.0, 0.900, 0.750, 0.500, 0.0]`** — jumping straight from **`σ_a = 0.500 → 0.0`** in a single step (and **`0.750 → 0.0`** in 2-step `pi-H3`), skipping the entire `σ_a ∈ [0.45 → 0.05]` formant/transient/stereo-phase refinement zone!
* **Reference Audio Conditioning (`ref_audio_0..2`):**
  * Encoded with `encode_audio_mode(audio_vae, waveform)` into `[32, 2, A_ref]` and appended as `audio_condition` segments (`audio_condition_clean = 1.0`, dedicated RoPE offsets) inside the exact same single-stream attention.

---

## 3. Empirical Functional Map Across the 50 Blocks

Synthesizing all probes (`SolAttnBlockProbe`, 50×56 Sync Head Atlas, `pi-H3` CKA, `Exp 6` AdaLN MI, `Exp D` `V→A` swaps, `h3-platos-key` `txt_readout`):

| Block Band | Measured Role in MiniMax-H3 Audio & Cross-Modal Coupling |
| :--- | :--- |
| **`B00–B04`** | **Primary Early `V→A` Causal Coupling Peak** (`Exp D` video-swap audio `rel_L2 = 0.3154`, highest of any 5-block window). Low sparsity sensitivity (`B01–03` safe to sparsify for video, but audio rows must remain protected). |
| **`B05–B24`** | Moderate continuous `V→A` coupling (`0.11–0.16`), early sync heads (`b11.h51`, **`b18.h02` = #1 `A←V` head `0.710`**, `b19.h33`, `b22.h22`, `b23.h50`, `b24.h29`). `pi-H3` audio stays aligned (`CKA 0.95–1.00`). |
| **`B25–B35`** | **Secondary Mid-Network `V→A` Peak + Semantic Platonic Peak** (`Exp D` `B25–29 = 0.2097`, `B30–34 = 0.1796`; `txt_readout` peaks at `B30–35`; universal sync heads `b27.h01`, `b28.h27`, `b32.h31`, `b32.h16`). |
| **`B36–B44`** | **Audio Distillation Divergence & Attention Sparsity Hotspot** (`pi-H3` audio CKA starts plunging at `B36`; `SolAttnBlockProbe` worst sparsity hotspot `B39–42`; Turbo LoRAs collapse to `PR 1.00–1.02` & peak Step-1 video AdaLN kick at `B43–44`; `txt_readout` collapses at `B40`; `b36.h54` is the last major `A←V` sync head). |
| **`B45–B49`** | **Pure Modality-Specific Acoustic Rendering & Synthesis Tail** (`Exp D` `V→A` drops to **`0.0141`**; `pi-H3` audio `relL2` peaks at `0.91` in `B47` and `kvfp4s` audio error peaks at `b47 = 1.01e-1`; rank-compressing `b46–49` breaks rain audio, whereas keeping `b49` intact preserves audio quality). |

---

## 4. Native Masked-Inpaint & Frozen-Video Cache Mechanics

* **Native Binary `0/1` Masked Inpaint (`comfy/model_base.py:2440-2456`):** Passing a binary `0.0 / 1.0` `NestedTensor` `noise_mask` sets `0.0` tokens to clean `VISUAL_COND_TIMESTEP = 0.999` (unmodified by `scale_latent_inpaint`) and blends them back bit-identically at the end.
* **Frozen-Video Caching (`Adudeguyman/ComfyUI-H3-AudioRefine`):** Because `0.0` frozen video tokens occupy 97–99% of the sequence yet never change their inputs across audio-only refinement steps, caching per-block post-norm `hidden` (`5376`, `int4`/`fp8`/`bf16`) or post-RoPE `kv` (`14336`) via `blocks_replace["dit"]` cuts refinement step compute **`~5.7×`** (`20.7s → 3.6s/step` on RTX 5090), with optional `refresh_interval` rebuilds to reopen the `V←A` edge.
* **Why `H3MultiRateAudioSubstepSampler` (`code/comfy_nodes/h3_interleaved_sync.py`) Was Slow (`57–157s`):** It did *not* cache frozen video states across audio sub-steps, reloaded full adapter weights per segment, and tagged blurry Step-0 `z_v_est` as `VISUAL_COND_TIMESTEP` instead of honest `t_v = 1 − σ_v`.
