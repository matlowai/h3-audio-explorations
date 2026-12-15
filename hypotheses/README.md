# Forward Hypotheses & Exploration Ledger (`hypotheses/`)

All active, **untested** research hypotheses organized across four workstreams. Every hypothesis states its **empirical grounding** (what prior measurements motivated it), **exact mechanism**, **rough compute/engineering cost**, and **pre-registered falsifier** (including our mandatory 4-stratum SFX gate and video-drift check).

---

## Master Priority Scorecard (`2026-12-14`, 1–10 Scale)

Weights follow the cross-project rubric (`25% Impact + 25% Discrimination + 20% Evidence + 15% Leverage + 15% Affordability`, and Cost-Sensitive `20% / 15% / 15% / 10% / 40%`):

| ID | Hypothesis | Track | Imp | Disc | Evid | Lev | Aff | **Research** | **Cost-Sens.** | Est. First-Test Cost |
| :--- | :--- | :--- |---:|---:|---:|---:|---:|---:|---:| :--- |
| **`H1.3`** | **Audio `Dual-Shift Tail` + `M_audio` Unclamp + 50-Blk Audio PR Atlas** | Quality | 8 | 10 | 8 | 9 | 10 | **8.95** | **9.20** | ~45 min GPU, 0 training |
| **`H1.1`** | **`H3MiniAudioGuide` (`~2–4 MiB` Bottleneck-64 at `B36/42/48`, `+0.05s`)** | Quality | 10 | 9 | 8 | 10 | 8 | **9.05** | **8.65** | ~1.5 GPU-hr + 5 min fit |
| **`H3.2`** | **Ref-Audio Exact Match vs. Timbre-Only Routing (Block/Head & Step Gating)** | Separation/Ref | 10 | 9 | 7 | 10 | 8 | **8.85** | **8.55** | ~1 GPU-hr (`32×32` fast!) |
| **`H2.1`** | **H3 2D-Depth Audio Basins (`Exp 44` Port) + `<500 KB` Contrastive Audio LoRAs** | Steering | 9 | 9 | 8 | 9 | 8 | **8.65** | **8.45** | ~45 min GPU |
| **`H3.3`** | **Voiced-Only / Time-Shuffled `ref_audio` Latent Conditioning** | Separation/Ref | 9 | 9 | 6 | 9 | 9 | **8.40** | **8.60** | ~30 min GPU (`32×32`!) |
| **`H2.3`** | **Audio-Stream `cProjCos` Counterfactual Judge + Audio Reverse Q-Former** | Steering | 8 | 10 | 8 | 8 | 9 | **8.65** | **8.80** | ~25 min GPU |
| **`H1.2`** | **Interleaved Cached-Video Multi-Rate (`H3FrozenVideoCache` + Modality-Split LiteCa)** | Quality | 9 | 8 | 8 | 9 | 7 | **8.25** | **7.90** | ~3–4 hr code + 30 min GPU |
| **`H3.5`** | **Jacobian Emotion-vs-Identity Ref2VA Test (`breath_events` + ECAPA)** | Separation/Ref | 7 | 10 | 8 | 8 | 10 | **8.55** | **8.90** | ~15 min GPU (`32×32`) |
| **`H1.4`** | **Zero-Hook `<500 KB` `DeTangle` Audio-Only Orthogonal Redirector** | Quality | 9 | 8 | 7 | 9 | 7 | **8.05** | **7.75** | ~1 GPU-hr |
| **`H2.2`** | **Universal Sync-Head (`A←V`/`V←A`) Coupling Dial + Audio-RoPE Micro-Offset** | Steering | 8 | 9 | 8 | 8 | 9 | **8.40** | **8.65** | ~30 min GPU |
| **`H3.1`** | **Attribute Separation Subspaces (Noise / Room / BGM / SFX / Voice)** | Separation/Ref | 10 | 8 | 6 | 10 | 6 | **8.10** | **7.50** | ~1–2 GPU-hr (`32×32`) |
| **`H3.4`** | **Whitened-SVD / `DeTangle` Timbre-vs-Room/Noise Reference Projection** | Separation/Ref | 9 | 8 | 6 | 9 | 7 | **7.90** | **7.65** | ~1 GPU-hr (`32×32`) |
| **`H1.5`** | **Reverse-Time Programmatic Binary `0/1` Audio Surgical Infill** | Quality | 8 | 8 | 7 | 8 | 7 | **7.65** | **7.45** | ~1–2 hr code + 20 min GPU |
| **`H2.4`** | ***"Same Words, Different Acoustic Computation"*** (Hidden `Qwen3-VL` Prefix) | Steering | 7 | 8 | 6 | 7 | 9 | **7.35** | **7.85** | ~20 min GPU |
| **`H4.1`** | **Audio-Only LoRA Fine-Tuning + Post-Hoc `DeTangle` Video-Null-Space Excision** | Fine-Tuning | 10 | 8 | 7 | 10 | 5 | **8.15** | **7.25** | ~3–6 GPU-hr |
| **`H4.2`** | **ATOS Repair-to-Distill Loop + Audio Secant Velocity LoRA (`Exp 61` Port)** | Fine-Tuning | 9 | 8 | 6 | 9 | 5 | **7.55** | **6.85** | ~4–8 GPU-hr |
| **`H4.3`** | **Minimal-Block (`B00–04 + B25–34`) `V→A` Cross-Model Foley/ADR Engine** | Cross-Model | 10 | 8 | 6 | 10 | 5 | **7.95** | **7.15** | ~1 day once Stage 1B lands |

---

## Folder Index

- [`01_turbo_audio_quality.md`](01_turbo_audio_quality.md) — `H1.1` through `H1.5`: making 2–6 step turbo audio match 25-step Base H3 at minimal runtime cost.
- [`02_audio_steering_and_control.md`](02_audio_steering_and_control.md) — `H2.1` through `H2.4`: direct continuous acoustic dials, sync-head sliders, `cProjCos` verification, and hidden conditioning.
- [`03_attribute_separation_and_ref_timbre.md`](03_attribute_separation_and_ref_timbre.md) — `H3.1` through `H3.5`: separating background noise / room / BGM / dialogue / SFX and controlling reference-audio exact match vs. voice timbre influence directly.
- [`04_finetuning_and_cross_model.md`](04_finetuning_and_cross_model.md) — `H4.1` through `H4.3`: audio-only fine-tuning without video drift, repair-to-distill, and cross-model `V→A` audio grafting.

---

## Promotion Protocol (Before Any Hypothesis Becomes a Default)

1. **Test on `32×32` first when pure-audio** (speech/timbre/separation/codec — `~2.5 s` Base / `0.7 s` Turbo per 5s clip!), then validate on **native 720p `1280×704`** for A/V sync and video preservation.
2. **Pass the 4-Stratum Gate (`N ≥ 20`):** Dialogue, Singing, Music, and Broadband/Transient SFX (plus synthetic electroacoustic bench in `benchmarks/` when touching codec/vocoder/low-step schedules).
3. **Verify ears + numbers:** Never promote solely on offline cosine or single-metric improvement (`docs/KNOWN_TRAPS_AND_AUDITS.md` #11).
