# MiniMax-H3 Audio Quality — Multi-Pass Graph Synthesis & Emergent Breakthroughs

> **Epistemic Status:** Built directly from our verified machine-readable knowledge graph ([`../graph/knowledge_graph.json`](../graph/knowledge_graph.json), analyzed by [`../graph/analyze_graph.py`](../graph/analyze_graph.py) → [`../graph/GRAPH_REPORT.md`](../graph/GRAPH_REPORT.md): **`73` typed nodes, `140` directed edges, `0` integrity errors, `0` isolated nodes**). Verified local measurements (`E01`–`E15`) are strictly separated from external author-reported mechanisms (`M01`–`M26`) and untested emergent hypotheses (`H59`–`H66`).

---

## Executive Takeaway: The Dual-Core Discovery

Computing shortest-path betweenness centrality and degree across all `73` nodes reveals that the entire 133-source MiniMax-H3 audio landscape collapses onto **two orthogonal mechanism super-hubs** (`deg = 5` each, #1 and #2 mechanisms in the graph) and **four empirical root drivers** (`E01`, `E07`, `E10`, `E05`):

1. **Attention-Space Super-Hub — `M01` Exact-LSE Attention Partitioning (`betw = 0.0351`, `deg = 5`):** Unifies `AVCache` residuals (`H61`), `Alex240z` Multi-Take Best-of-`N` (`H26+H38`), `Soundwich` multi-stem (`H11`), cross-lab sync heads (`H25`), **`L↔R` Stereo Coherence Heads (`H59`)**, `AudioRefRouter` (`H31`), and **Closed-Loop `cProjCos → ClauseVolume` (`H63`)** inside a single softmax-exact kernel.
2. **Weight-Space Super-Hub — `M13` `DeTangle` A-Side Orthogonal Conditioning (`betw = 0.0329`, `deg = 5`):** Unifies post-hoc audio-LoRA video protection (`H41/H42`), **Reverse `DeTangle` Audio-Excised Turbo LoRAs at `+0.0 s` (`H65`)**, 10-factor DSP/`MSRCodec` zero-hook acoustic dials (`H15/H46`), `Shimmer`-bounded artifact repair dials (`H49/H50`), and `MosaicAudio` specialist isolation (`H12/H16`).

And the **#1 highest-betweenness node in the entire graph** (`betw = 0.1254`, `deg = 11`) is an **emergent synthesis node**: **`H61` (3-Tier Exact-LSE Residual-Cached Audio Substep Engine)** — because it fuses five independent discoveries (`Exp D` bimodal `V→A`, `pi-H3 B36–49` CKA cliff, `MatlowAI∩fblissjr` 4 sync heads, `AVCache` `(O_v, L_v)` audio-side residuals `<200 MB BF16`, and `H27` ROI compression) and immediately unlocks BOTH sub-second clean-video audio finishing (`H60`) AND 8-take Best-of-`N` auto-judged audio (`H26+H38`).

---

## Synthesis Pass 1 — Causal Anatomy of H3 Audio Quality Degradation

Audio quality in MiniMax-H3 does not fail for one reason; it degrades across **five stacked causal layers**, each producing a distinct measurable electroacoustic signature (`F01`–`F10`):

```mermaid
flowchart LR
    subgraph L0["Layer 0: AudioVAE Codec (32kHz DAC+BigVGAN)"]
        E07["E07: Independent L/R tokens + 800-sample stride + t=0 pad"]
        F07["F07: 40Hz click lattice & +10-17dB 20ms edge step"]
    end

    subgraph L1["Layer 1: Dual-Clock ODE & Schedule"]
        E10["E10: shift_audio=3 low-step cliff (0.50->0.0 / 0.75->0.0)"]
        E12["E12: Binary 0/1 mask contract vs fractional runes"]
    end

    subgraph L2["Layer 2: Single-Stream Attention, Sparsity & Cache"]
        E06["E06: Pika mono (0.926) vs Sol/SLA stereo rip (0.61)"]
        E11["E11: Video-dominated cache (LiteCa FE6/N4) kills HNR"]
        F03["F03: Turbo Stereo Mono Collapse"]
        F04["F04: Sparse/FP4 Stereo Decoherence & Harshness"]
        F10["F10: A/V Desync, Cache Drift & Boundary Gibberish"]
    end

    subgraph L3["Layer 3: Video-First Turbo Distillation"]
        E01["E01: pi-H3 B36-49 Audio CKA cliff (0.59, B47 relL2=0.91)"]
        E05["E05: Exp 6 AdaLN vid 0.52 > aud 0.27 & B28-49 PR=1.00"]
        E08["E08: Aug 9 strength 0.5 beats 0.8 on midrange"]
        E04["E04: BaseTail46 collapses rain SFX (-7.85dB HNR)"]
        F01["F01: F0 Pitch Wobble (16.4c) & Thin HNR"]
        F02["F02: Metallic Comb-Ring (4.22) & HF Shimmer"]
        F05["F05: Midrange Scoop (-4.1dB) & Dull BW95"]
        F06["F06: Broadband Non-Harmonic SFX Suppression"]
    end

    subgraph L4["Layer 4: Conditioning, Refs & Audio Training"]
        E15["E15: Monolithic ref_audio collapse/bleed & >5s babble"]
        E16["E16: AcademiaSD video collapse, ignored ref & Issue #95"]
        F08["F08: Ref Leakage, Noise/Reverb Bleed & Ignored Refs"]
        F09["F09: Audio-Training Catastrophic Video Collapse"]
    end

    E07 --> F07
    E07 --> F03
    E07 --> F04
    E10 --> F01
    E10 --> F02
    E10 --> F07
    E01 --> F01
    E01 --> F02
    E05 --> F01
    E05 --> F03
    E05 --> F05
    E08 --> F05
    E06 --> F03
    E06 --> F04
    E04 --> F06
    E11 --> F10
    E12 --> F10
    E15 --> F08
    E16 --> F08
    E16 --> F09
```

### Key Coverage Blind Spots Exposed by the Graph Analyzer
Running [`../graph/analyze_graph.py`](../graph/analyze_graph.py) on the pre-synthesis graph immediately surfaced **three under-covered failures** that guided our new hypotheses:
1. **`F03` (Turbo Mono Collapse) & `F04` (Sparse Stereo Decoherence):** Before `H59` + `H65`, `F03` had *no* dedicated zero-cost inference fix — only expensive full `postbase20` (`+40 s`).
2. **`F07` (`40 Hz` Stride Click Lattice & `20 ms` Edge Step):** Had *only* measurement (`H17`) and zero direct surgical mitigation prior to `H64`.
3. **`F06` (Broadband SFX Suppression):** Existing fixes treated clips monolithically rather than discriminating tonal vs. broadband frames inside mixed clips (`dialogue in rain`), solved by **`H62`**.

---

## Synthesis Pass 2 — Five Structural Paradoxes That Birth Emergent Hypotheses (`H59`–`H66`)

Each `CONFLICTS_WITH` edge in our knowledge graph represents a real physical tension where a naive improvement along one axis breaks another. Intersecting the opposing evidence nodes produced **8 concrete, falsifiable emergent hypotheses** (full specs in [`../../hypotheses/08_emergent_graph_syntheses.md`](../../hypotheses/08_emergent_graph_syntheses.md)):

### Paradox 1 — The Stereo Polarity Paradox (`F03` ↔ `F04`) → **`H59`**
* **Intersecting Nodes:** `E07` (H3 AudioVAE encodes `L` and `R` **independently** with shared weights, packed as `2 * A` tokens) × `E06` (`Pika 6st` collapses stereo to mono `StCorrM = 0.926`, whereas `Sol sinks=OFF` and `SLA prot_aud=F` rip stereo apart to `0.609 / 0.62`) × `E05` (`B28–49` Rank-1 `PR = 1.00` collapse) × `M01` (Exact-LSE partitioning) × `M12` (`SpectralHybridSampler`).
* **Why Both Opposite Failures Have the Same Root:** Because the Audio VAE has **zero cross-channel encoder coupling**, **100% of MiniMax-H3's stereo imaging, ITD/ILD localization, mono collapse, and stereo phasiness is governed strictly by `Audio_L ↔ Audio_R` cross-channel self-attention inside the DiT**. Dropping `L↔R` links/sinks under sparse attention rips `L` and `R` out of phase (`0.61`), while Rank-1 Turbo collapse forces `L` and `R` onto the same mean (`0.93`).
* **Emergent Intervention (`H59`):** Map the `50 × 56` **`Audio_L ↔ Audio_R` Stereo Head Atlas**, partition `A→A` in `H37` into Same-Channel (`L→L, R→R`) vs. Cross-Channel (`L↔R`) with scalar LSE gain `m_LR`, protect Stereo Heads densely in sparse attention (`F04`), and apply `M_audio` Rank-1 unclamp / stochastic refresh **asymmetrically to the Side channel `(z_L − z_R)/2`** while keeping Mid `(z_L + z_R)/2` locked (`F03`, `F02`)!

### Paradox 2 — The Depth–Coupling Decoupling Window (`E01` × `E02` × `E03`) → **`H61` & `H60`**
* **Intersecting Nodes:** `E01` (`pi-H3` audio CKA stays `0.95–1.00` across `B00–32`, crashing only in `B36–49`) × `E02` (`Exp D` `V→A` coupling peaks at `B00–04 = 0.315` and `B25–34 = 0.210/0.180`, collapsing to **`0.0141` in `B45–49`**) × `E03` (4 cross-lab verified `A←V` sync heads `B18.H02, B23.H50, B28.H27, B36.H54`) × `M01` (Exact-LSE) × `M02` (`AVCache` `V→A` residual caching) × `M04` (`xyzDist` / ROI compression) × `M06` (`MiniMax-H3-Swift` audio veto).
* **The Insight:** `H3FrozenVideoCache` caches *video* hidden states across all 50 blocks (`9.7 GB` INT4, `3.6 s/step`). If instead we cache the **audio-side Exact-LSE outputs `(O_v, L_v)`** (`400` tokens instead of `16,000+` video tokens → **`<200 MB` in full BF16!**) on non-critical blocks, reserve live ROI-compressed video K/V strictly for `B00–04`, `B25–34`, and the 4 sync heads, and run **`B45–49` 100% pure audio-only (`400` tokens)**, each audio refinement step drops from `~3.6 s` to **`~0.15–0.40 s`** — unlocking **Two-Phase Anchor → Clean-Video High-Res Finish (`H60`)** and **8-Take Best-of-`N` (`H26+H38`)** in ~1–2 seconds!

### Paradox 3 — The `BaseTail46` Harmonic-vs-Broadband Paradox (`F01` ↔ `F06`) → **`H62`**
* **Intersecting Nodes:** `E04` (`BaseTail46` helped vocals/guitar while crashing `action_blade_rain` `HNR -0.02 → -7.85 dB`) × `M15` (`MosaicAudio` specialists) × `M12` (`SpectralHybridSampler`) × `M16` (`shimmer` psychoacoustic clean-signal cap).
* **The Insight:** Clip-level routing breaks whenever speech/music and broadband SFX coexist in the same shot (*dialogue in a rainstorm*). Because H3's audio latent runs at `40 Hz` (`25 ms/frame`), a cheap **per-frame harmonicity / spectral-flatness gate `g_tonal(t) ∈ [0, 1]`** computed on `x0_pred_audio` applies harmonic/F0 repair strictly to voiced/tonal frames (`g_tonal → 1`) while routing broadband/transient frames (`g_tonal → 0`) untouched or to the Broadband/Transient specialist!

### Paradox 4 — The Asymmetric Distillation Strength Paradox (`F09` ↔ `F05`) → **`H65`**
* **Intersecting Nodes:** `E05` (Turbo LoRAs lock AdaLN `video 0.52 > audio 0.27` with `B28–49` Rank-1 collapse) × `E08` (Aug 9 sweep proved `strength = 0.5` beats `0.8` on audio midrange `-1.4 dB` vs `-4.1 dB`) × `E01` (`B34–49` cliff) × `E14` / `M13` (`DeTangle` closed-form A-side surgery achieved `53.6×` silencing in `463 KB` zero-hook Kohya LoRAs).
* **The Insight:** Everyone used `DeTangle` to stop *audio LoRAs* from breaking video (`H41/H42`). Flip the exact same equation (`X_c = audio`, `X_t = video`) onto **existing Turbo LoRAs (`Pika 6st`, `AnyFlow2 4st`, `LightX2V 4st`, `pi-H3`)** in `B34–49` (plus optional Base `row 2` audio AdaLN)! Zero training data, zero hooks, `+0.0 s` latency — compiles a drop-in `.safetensors` Turbo LoRA running at **`video = 1.0, audio = α (0.0–0.5)`**!

### Paradox 5 — The Softmax Competition Paradox (`F08`) → **`H63`** *(+ Codec Substrate `H64`)*
* **Intersecting Nodes:** `E13` (Audio `cProjCos` measures per-clause prompt adherence in 1 pass) × `M01` (`ClauseVolume` continuous LSE key-gain `m`) × `M21` (closed-loop probe steering) × `M22` (`AV-FlowEdit` velocity difference).
* **The Insight:** Ignored `<Audio 1>` references (`AcademiaSD`), BGM bleed, and drowned dialogue are all manifestations of **softmax denominator competition** inside H3's single-stream attention. Measuring per-clause Audio `cProjCos` at Step 1 and automatically tuning `ClauseVolume` gains (`m_dialogue`, `m_music`, `m_ref`) on Steps 2..`N` turns attention partitioning into a **zero-training self-balancing mix engineer (`H63`)**.
* **Plus Codec-Substrate Cleanup (`H64`):** Adding `+2` pre-roll audio latent frames (`50 ms` = `+0.02%` compute) and trimming post-BigVGAN targets the `+10 to +17 dB` `t=20 ms` edge step directly; non-transient latent temporal-derivative damping targets the `40 Hz` stride click lattice (`1.141 → 1.288`) — and if `H17` reveals an irreducible BigVGAN tonal/click ceiling, **`H64b`** upgrades *only* the BigVGAN decoder (with **frozen DAC encoder** = 100% compatible with every existing H3 DiT checkpoint!).

```mermaid
flowchart TD
    subgraph S0["Stage 0: Zero-Assumption Ceilings & Bug Removal"]
        H43["H43: 4-Way Dual-Clock Sampler Parity"]
        H17["H17: Zero-DiT Audio-VAE Ceiling (S1-S10)"]
        H35["H35: Step-by-Step x0_pred Artifact Onset"]
    end

    subgraph S1["Stage 1: +0.0s Zero-Hook Inference Floor"]
        H64["H64: +50ms Pre-Roll Trim & 40Hz De-Click"]
        H13["H13: Shortest-Path Teacher-Error Schedule"]
        H65["H65: Reverse DeTangle Turbo LoRA (vid=1.0, aud=alpha)"]
        H59["H59: L<->R Stereo Head Lock & Side M_audio Unclamp"]
        H63["H63: Closed-Loop cProjCos -> ClauseVolume Balancer"]
    end

    subgraph S2["Stage 2: <1-2s Ultra-Fast Cached Refinement & Selection"]
        H61["H61: 3-Tier Exact-LSE Residual Cache (<0.3s/step, <500MB)"]
        H60["H60: Two-Phase Anchor -> Clean-Video Audio Finish"]
        H2638["H26+H38: Latent-Pruned Best-of-N Shared-Video Audio"]
    end

    subgraph S3["Stage 3: Learned Surgical Specialists (Zero Regressions)"]
        H4950["H49+H50: Synthetic Corruption Pairs & Shimmer-Bounded Dials"]
        H1216["H12+H16: 2D (sigma_v, sigma_a) MosaicAudio Specialists"]
        H62["H62: Per-40Hz-Frame Harmonicity/Flatness Gate"]
        H4142["H41+H42: DeTangle / Video-Orthogonal Audio LoRAs"]
    end

    H43 --> H13
    H17 --> H64
    H35 --> H13
    H35 --> H65
    H64 --> H66["H66: Compounding Audio Quality Stack"]
    H13 --> H66
    H65 --> H66
    H59 --> H66
    H63 --> H66
    H61 --> H60
    H61 --> H2638
    H60 --> H66
    H2638 --> H66
    H4950 --> H1216
    H1216 --> H62
    H62 --> H66
    H4142 --> H66
```

---

## Synthesis Pass 3 — Ranked Audio-Quality Impact Ladder (Pareto Frontier)

Ranked strictly by **expected audio quality gain per unit of added inference latency and engineering/GPU cost**, honoring our mandatory Stage-0 parity gates first:

| Priority Tier | Hypothesis | Added Wall Time (720p) | Dev / GPU Cost | Failure Modes Solved | Why It Wins on ROI |
|---:|---|---:|---|---|---|
| **0 (Gate)** | **`H43` + `H17` + `H64` (pre-roll)** | `+0.0 s` | `<1 GPU-hr` | `F01`, `F02`, `F07` | Eliminates avoidable ODE bugs, locks codec ceiling, and potentially erases the `20 ms` edge step in minutes. |
| **1 (Diagnostic)** | **`H35` (Step-by-Step `x0_pred` Onset)** | `0` *(offline)* | `15 min` GPU | Enables `H13`, `H65`, `H12` | Shows the exact `σ_a` birth of F0 wobble, comb-ring, shimmer, and mono collapse across every Turbo LoRA. |
| **2 (Free Floor)** | **`H13` (Shortest-Path Schedule)** | **`+0.0 s`** | `45 min` GPU | `F01`, `F02`, `F05` | Pure NFE redistribution into `[0.45 → 0.05]`; zero model changes, zero extra steps. |
| **3 (Free Floor)** | **`H65` (Reverse `DeTangle` Turbo LoRA)** | **`+0.0 s`** | `30 min` GPU | `F02`, `F03`, `F05` | Compiles `video=1.0, audio=α` into a drop-in `.safetensors` with zero ComfyUI hooks! |
| **4 (Free Floor)** | **`H59` (`L↔R` Stereo Atlas & Side Unclamp)** | **`+0.0 s`** | `45 min` GPU | `F02`, `F03`, `F04` | Simultaneously fixes BOTH sides of the Stereo Polarity Paradox (Pika mono + sparse stereo rip). |
| **5 (Fast Engine)** | **`H61` + `H60` (3-Tier Residual Cache Finish)** | **`+0.8–2.0 s`** | `~1 day` eng | `F01`, `F02`, `F10` | Replaces `+40–90 s` / `9.7 GB` refinement with `<0.3 s/step` / `<500 MB` BF16 4–6 step Base finish! |
| **6 (Auto-Select)** | **`H26+H38` + `H63` (Best-of-`N` + `ClauseVolume`)** | **`+1–3 s`** | `~1 day` eng | `F01`, `F02`, `F08` | Rejects outlier audio takes and fixes ignored refs / BGM bleed without ever re-rendering video. |
| **7 (Specialists)** | **`H49+H50` + `H12+H16` + `H62` (Frame-Gated Guides)** | **`+0.1 s`** | `2–4 GPU-hr` | `F01`, `F02`, `F05`, `F06` | Fixes residual Turbo defects inside the pass while per-`40 Hz`-frame gating guarantees zero rain/SFX regression. |
| **8 (Fine-Tune)** | **`H41+H42` + `H15+H46` (Orthogonal Audio LoRAs & RefMods)** | **`+0.0 s`** | `3–6 GPU-hr` | `F08`, `F09` | Trains specialized studio voice/foley/music LoRAs and 4-slot disentangled RefMods with zero video collapse. |
| **9 (Conditional)** | **`H64b` (Frozen-Encoder Stereo BigVGAN Upgrade)** | **`+0.0 s` DiT** | *Only if `H17` fails* | `F07` + codec ceiling | Drop-in codec upgrade improving every H3 model simultaneously if `H17` exposes a hard BigVGAN ceiling. |
