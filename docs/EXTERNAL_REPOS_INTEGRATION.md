# External Repositories Integration Ledger

Staging tracker for external audio, codec, source-separation, evaluation, and diffusion repositories to be folded into `matlowai/h3-audio-explorations`.

---

## Already Surveyed Local / Referenced External Repos

| Repository | Local Path / URL | Capability Relevant to H3 Audio | Status |
| :--- | :--- | :--- | :--- |
| **`Adudeguyman/ComfyUI-H3-AudioRefine`** | `/mnt/work/ai/apps/ComfyUI/custom_nodes/ComfyUI-H3-AudioRefine` | Per-block `H3FrozenVideoCache` (`hidden`/`kv`, `int4`/`fp8`/`bf16`, `refresh_interval`) accelerating audio-only refinement `~5.7×`/step. | **Audited (`2026-12-14`)** — target base for interleaved cached-video multi-rate prototype (`H1.2`). |
| **`samynhn/LiteCa`** | [arXiv:2612.06318](https://arxiv.org/abs/2612.06318) | Low-rank AdaLN feature caching + `TTC` (`10–19.6 GiB → 0.84 GiB`). | **Benchmarked in Part 2 (`2026-12-14`)** — motivates Modality-Split LiteCa (`H1.2`). |
| **`alisson-anjos/TARA-H3` & `LatentFlow`** | GitHub (`alisson-anjos`) | Shared temporal RoPE alignment, fused attention kernels, multi-GPU `pytorch_block_parallel` H3/LTX-2.5 training. | **Referenced** — candidate training harness for `H4.1` audio-only fine-tuning. |

---

## Planned Intake Slots (Ready for Incoming Repos)

When Dylan points us at each new external repository, we log it under one of these integration lanes and apply the **4-step intake rubric** below:

1. **Lane A — Evaluation, Distortion & Perceptual Meters:** (e.g., neural MOS `UTMOS`/`NISQA`/`DNSMOS`/`ViSQOL`, `PEAQ`, psychoacoustic Zwicker roughness/sharpness, Klippel/IEC IMD & THD analyzers, `ComfyUI-AudioCPP`).
2. **Lane B — Source Separation & Attribute Decomposition:** (e.g., stem/dialogue/BGM/SFX/noise/reverb separators, room-impulse / dereverberation models, speaker/timbre encoders `ECAPA`/`WavLM`/prosody extractors) — used both as **ground-truth evaluators** and as **data/target builders** for H3 attribute separation & timbre disentanglement (`hypotheses/03_attribute_separation_and_ref_timbre.md`).
3. **Lane C — Audio Generation, Voice/Timbre Transfer & Conditioning Techniques:** (e.g., zero-shot timbre adapters, flow-matching audio models, reference-audio control papers, audio LoRA / ControlNet / IP-Adapter equivalents).
4. **Lane D — Acceleration, Caching & Fine-Tuning Frameworks:** (e.g., cached-video solvers, distillation / consistency / secant-velocity trainers, audio-VAE fine-tuners or vocoder upgrades).

---

## 4-Step External Repo Intake Rubric

For every external repo added here:
1. **License & Attribution:** Verify license and log credit in `THANKS.md` (never vendor third-party code without clear provenance/license compliance).
2. **Mechanism Mapping:** Map exact tensor shapes, sample rates (`32 kHz` native vs `16/24/44.1/48 kHz` resampling!), latent rates (`40 Hz` vs codec rate), and hook points to MiniMax-H3 (`docs/ARCHITECTURE_AND_MECHANISMS.md`).
3. **Zero-Cost Falsifier First:** Identify the cheapest `≤30 min` GPU or CPU-DSP probe that tests whether the method actually helps H3 audio without breaking our 4-stratum gate (Dialogue, Singing, Music, Broadband SFX) or drifting video.
4. **Promote or Park:** Either promote into `code/` + `benchmarks/` / `hypotheses/` with exact numbers, or record an honest negative in `docs/KNOWN_TRAPS_AND_AUDITS.md`.
