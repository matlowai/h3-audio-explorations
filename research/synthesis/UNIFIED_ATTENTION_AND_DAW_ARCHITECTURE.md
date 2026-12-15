# Unified Attention Partition Engine & H3 Acoustic Director Architecture

> **Core Thesis:** Rather than accumulating a dozen incompatible ComfyUI attention/model monkeypatches, the converging mechanisms across our own probes (`DeTangle`, `Dials`, `h3-platos-key`, Universal Sync Heads), **Alex240z's `ComfyUI-Multi-Take-Audio`**, **Fred Bliss's `ComfyUI-h3-explorations`**, **Adudeguyman's `ComfyUI-H3-AudioRefine`**, **`Soundwich`**, and **`AVCache`** reduce to **one shared architectural primitive**: a **policy-driven Exact LSE Attention Partition Engine** paired with a **block-selective Video Context Cache** and **modality-aware acoustic adapters**.

---

## 1. The Mathematical Unifier: Exact Log-Sum-Exp (`LSE`) Split Attention

Both [Alex240z/ComfyUI-Multi-Take-Audio](https://github.com/Alex240z/ComfyUI-Multi-Take-Audio/blob/main/multi_take_audio_patch.py#L394-L552) and [fblissjr/ComfyUI-h3-explorations](https://github.com/fblissjr/ComfyUI-h3-explorations/blob/main/steering/lse_surgery.py) independently converged on exact softmax-preserving partitioned attention inside MiniMax-H3's single-stream transformer:

1. **Multi-Stream Exact Merge (Alex240z):** Compute attention over shared context $(O_c, L_c)$ and private/take context $(O_a, L_a)$ separately (where $L$ is the per-query attention log-sum-exp normalizer returned by Flash/SDPA kernels), then merge exactly:
   $$O = \frac{e^{L_c}\, O_c + e^{L_a}\, O_a}{e^{L_c} + e^{L_a}}$$
2. **Continuous Conditioning Gain (`ClauseVolume`, Fred Bliss):** To continuously dial any subset of keys $s$ (a prompt clause, `non_diegetic_music`, a reference audio segment, or visual sync tokens) by scalar gain $m \ge 0$ (`m=0` hard mute, `m=1` native, `m>1` amplify) relative to all other keys $o$:
   $$\alpha = \operatorname{sigmoid}\!\big(L_s + \log m - L_o\big), \qquad O = (1 - \alpha)\, O_o + \alpha\, O_s$$

### Why This Solves Five Problems in One Engine (`H37`)
Because $O$ and $L$ are composable across arbitrary disjoint key partitions $\{K_1, K_2, \dots, K_P\}$ with per-partition, per-block, per-head, and per-sigma gain policy $m_p(b, h, \sigma)$:

| Capability | Policy Inside the Unified Attention Partition Engine |
| :--- | :--- |
| **Exact `AVCache` / `AudioRefine` on Single-Stream H3** | Partition keys into `video_cached` + `audio_live` + `text/ref` — preserving exact softmax normalization without corrupting shared attention weights (`H1.2`, `H26`, `H30`). |
| **Multi-Take & Best-of-`N` Audio (`Alex240z`)** | Run `N` independent audio takes (`take_0_coupled` or `all_unidirectional`) sharing one video context `(O_v, L_v)`, ranked automatically by `audio_meter_v2` + `cProjCos` (`H26`, `H38`). |
| **Native Multi-Stem Generation (`Soundwich` + Multi-Take)** | Give Dialogue, Foley, Ambience, and Music separate audio rows with shared video context, SAM 3 entity routing, and sound/quiet activation carriers or contrastive `Dials` (`H11`, `H39`). |
| **Surgical Sync-Head Control (`MatlowAI` ∩ `Fred Bliss`)** | Apply directional gain `m_AV` on the verified `A←V` hub heads (`B18.H02, B23.H50, B28.H27, B36.H54`) and `m_VA` on `V←A` articulation heads (`B22.H22, B32.H16, ...`) (`H2.2`, `H25`). |
| **Reference-Audio Timbre vs. Exact-Match Routing (`AudioRefRouter` + `ClauseVolume`)** | Route `ref_audio` keys by block depth, head subset, and sigma schedule — including physically dropping timing/melody tokens mid-sampling while retaining voice timbre tokens (`H3.2`, `H31`, `H32`). |

---

## 2. Block-Selective Video Context Policy (Guided by `Exp D` + `AVCache` + `MiniMax-H3-Swift`)

Instead of caching or refreshing all 50 H3 blocks identically (like stock `H3FrozenVideoCache` at `9.7 GB` `int4` hidden), exploit our measured bimodal `Exp D` `V→A` causality curve (`results/2026-12_platos_key_and_part2/exp_d_audio_xray_timeshift.json`) as an **experimental starting policy**:

| H3 Block Band | Measured `Exp D` `V→A` `rel_L2` | Starting Experimental Caching & Refresh Treatment *(Untested Policy)* |
| :--- | ---: | :--- |
| **`B00–B04`** | **`0.3154`** *(Peak #1)* | Frequent cross-modal refresh; protect audio queries & `V→A` coupling. |
| **`B05–B24`** | `0.110–0.158` | Cached video hidden/KV or `AVCache` residual; refresh on `EchoCache` / audio-veto events (`B18.H02`, `B23.H50` priority). |
| **`B25–B34`** | **`0.210 / 0.180`** *(Peak #2)* | High-priority synchronization refresh (`B28.H27`, `B32.H31`, `B22.H22`, `B32.H16`, `B30–35` Platonic peak). |
| **`B35–B44`** | `0.107 → 0.065` | Fresh audio computation every step; aggressive video caching (keep `B36.H54` protected; watch `Sol` `B39–42` hotspot). |
| **`B45–B49`** | **`0.0141`** *(Near-zero `V→A`)* | Test largely independent audio-only computation (minimal/zero video refresh!). |

**Plus Audio Cache Veto (`MiniMax-H3-Swift`):** Never let aggregate token deltas decide cache reuse (video is 97.5% of tokens). Track an explicit **audio-stream drift threshold** (`lip-sync 0.664 → 0.783` in `MiniMax-H3-Swift`).

---

## 3. Long-Term Vision: The "H3 Acoustic Director" (Internal Generative DAW)

Everything in this repository converges toward an **internal generative DAW** where controls operate *inside* MiniMax-H3's denoising trajectory (and post-hoc without regenerating video):

```text
[ Conditioning Compiler ]
  Text clauses (ClauseVolume) · Multi-refs (AudioRefRouter + NAVA per-character)
  Rolling latent voice memory (voice-api + DeTangle) · 40 Hz SoundCues motion clock
        │
        ▼
[ Unified Exact-LSE Attention Partition Engine (H37) ]
  Shared Video Context (H3FrozenVideoCache / AVCache residuals / Selective ROI compression)
  Independent 2D (σ_v, σ_a) Audio Trajectories (UniAVC + Shortest-Path Schedules + SigmaFix)
  Multi-Take & Multi-Stem Rows (Alex240z + Soundwich + SepGen estimated-clean branch)
        │
        ▼
[ Acoustic Steering, Separation & Specialist Repair Layer ]
  DSP-Supervised DeTangle Zero-Hook LoRAs (<500 KB) · Closed-Loop Latent-Probe Dials
  MosaicAudio Specialist MiniAudioGuides (Harmonic / Transient / Speech / Spatial / Broadband / Sync)
  AV-FlowEdit / EchoEdit Difference-Flow Surgical Retakes
        │
        ▼
[ Automated Evaluation & Selection Gate ]
  audio_meter_v3 (Electroacoustic IMD/THD/ESS/Zwicker + PRISM-Bench 4-Stratum + cProjCos)
        │
        ▼
[ Final Output Mix ]
  Dialogue · Foley · Ambience · Music (Exact-Waveform Bypass whenever verbatim source preservation is requested!)
```

> **Exact-Waveform Bypass Rule:** Whenever the user wants *verbatim preservation* of an existing recording (dialogue track, music stem, SFX), condition H3's video on the encoded reference audio during generation, **but bypass generative audio reconstruction and mux the original untouched waveform** at export. Use generative conditioning (`timbre-only`, `delivery`, `room-ambience`, `style`) where transformation is desired.
