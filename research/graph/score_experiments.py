#!/usr/bin/env python3
"""Score all MiniMax-H3 audio experiments (1-10) across six decision axes
and compute transparent Bang-for-Effort (ROI) rankings.

All scores are calibrated engineering triage priors (NOT measured outcomes),
grounded in local evidence (E01-E15), installed local code, and our 73-node
knowledge graph (knowledge_graph.json).

Axes (1-10, higher is always better):
  Q : Expected Audio Quality Gain (F0, HNR, Comb, Stereo, BW95, THD/IMD, SFX safety)
  C : Direct Control / Separation / Reference Timbre Value
  S : Inference Speed / Zero-Cost Elegance (10 = +0.0s / faster; 1 = very heavy)
  E : Ease & Low Dev/GPU Effort (10 = <30 min script, 0 training; 1 = multi-week)
  P : Grounding Confidence / Probability of Working (backed by local telemetry/code)
  U : Downstream Unlock / Information Value (Stage-0 gate, graph centrality, reuse)
"""

from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
REPORT_PATH = OUT_DIR / "EXPERIMENT_SCORECARD.md"
JSON_PATH = OUT_DIR / "experiment_scores.json"

# (id, title, bucket, latency, effort_str, Q, C, S, E, P, U, rationale)
EXPERIMENTS = [
    # --- Stage-0 Gates & Codec Floor ---
    (
        "H43",
        "4-Way Dual-Clock Sampler Parity Audit (Official vs Carry vs Legacy vs ShiftClock)",
        "Stage-0 Gate",
        "+0.0 s",
        "1-2 hr / <0.5 GPU-hr",
        8, 2, 10, 9, 8, 10,
        "Local DualClockSampler already installed; could eliminate ODE bugs before any training.",
    ),
    (
        "H17",
        "Zero-DiT Audio-VAE Electroacoustic Ceiling (S1-S10 + MOSS-Eval + zimtohrli)",
        "Stage-0 Gate",
        "+0.0 s",
        "30 min / ~1-2 GiB VRAM",
        6, 2, 10, 10, 10, 10,
        "Runs right now on ~2 GiB VRAM; separates irreducible DAC/BigVGAN limits from DiT.",
    ),
    (
        "H64a",
        "+50 ms Pre-Roll Audio Edge-Step Trim & 40 Hz Latent De-Click",
        "Codec / Zero-Cost",
        "+0.0 s (+0.02% tok)",
        "15 min / 0 training",
        7, 1, 10, 10, 8, 6,
        "Directly tests erasing measured +10 to +17 dB t=20ms edge step & 40Hz click lattice.",
    ),
    (
        "H35",
        "Step-by-Step x0_pred Audio Artifact-Onset Map (Brioch + Shimmer)",
        "Diagnostic",
        "0 (offline)",
        "30 min / 15m GPU",
        5, 2, 10, 10, 10, 9,
        "Shows exact sigma birth of F0 wobble, comb-ring, shimmer & mono collapse across distills.",
    ),
    # --- +0.0s Zero-Hook Inference Quality Wins ---
    (
        "H65",
        "Reverse DeTangle Audio-Excised Turbo LoRA (vid=1.0, aud=alpha, .safetensors)",
        "Zero-Cost Quality",
        "+0.0 s",
        "1-2 hr / 30m GPU",
        9, 4, 10, 8, 8, 9,
        "Bakes verified Aug-9 0.5-beats-0.8 & Exp-10 53.6x silencing into drop-in Turbo LoRA.",
    ),
    (
        "H13",
        "Shortest-Path Teacher-Error Audio Sigma Schedule (Distill Locally)",
        "Zero-Cost Quality",
        "+0.0 s",
        "1-2 hr / 45m GPU",
        8, 3, 10, 9, 8, 8,
        "Reallocates NFE into [0.45->0.05] formant/transient zone per stratum at zero extra time.",
    ),
    (
        "H1.3",
        "Audio Dual-Shift Tail + M_audio Unclamp + 5-Step Quality Graft Scoring",
        "Zero-Cost Quality",
        "+0.0 s",
        "1 hr / 45m GPU",
        7, 3, 10, 9, 8, 7,
        "Zero-training sweep directly ports verified Exp 71/4B/38 video wins to audio stream.",
    ),
    (
        "H59",
        "L<->R Cross-Channel Stereo Head Atlas & Asymmetric Mid/Side Unclamp",
        "Zero-Cost Quality",
        "+0.0 s",
        "2-3 hr / 45m GPU",
        8, 6, 10, 8, 7, 8,
        "Targets BOTH Pika mono collapse (0.926) and Sol/SLA stereo rip (0.61) at their shared root.",
    ),
    (
        "H29",
        "Decoupled Audio Conditioning Sigma vs Solver Sigma (ImageSigmaFix)",
        "Zero-Cost Quality",
        "+0.0 s",
        "2 hr / 30m GPU",
        6, 4, 10, 8, 6, 7,
        "Separates ODE step error from AdaLN timestep distortion; risky off-manifold if overpushed.",
    ),
    (
        "H51",
        "Asymmetric Acoustic-Pathway Attention Precision (StripeAttn / Sol3 / keboqi)",
        "Speed + Quality",
        "Faster (1.5-2.5x)",
        "1 day / 1 GPU-hr",
        7, 2, 10, 6, 9, 8,
        "Dense BF16/FP32 audio+sync + sparse 95% V->V protects stereo/HNR while accelerating 720p.",
    ),
    # --- Fast Cached Refinement & Selection ---
    (
        "H26_38",
        "8-Arm Repair Bakeoff & Cached Multi-Take Best-of-N Auto-Judged Audio",
        "Fast Refinement",
        "+2-6 s",
        "0.5-1 day / 1 GPU-hr",
        9, 5, 7, 8, 9, 9,
        "H3FrozenVideoCache already installed locally; Best-of-4 shared-video cuts outlier failure fast.",
    ),
    (
        "H61",
        "3-Tier Exact-LSE Residual-Cached Audio Substep Engine (<0.3s/step, <500MB)",
        "Fast Engine Hub",
        "+0.8-2.0 s",
        "1.5-2 days / 1 GPU-hr",
        9, 6, 9, 5, 7, 10,
        "#1 graph bridge hub (betw=0.1254); slashes cache VRAM ~20x & unlocks H60/H26+38/H63.",
    ),
    (
        "H60",
        "Two-Phase Audio-Anchor -> Clean-Video High-Res Finish Schedule",
        "Fast Refinement",
        "+1-3 s (w/ cache)",
        "0.5 day / 30m GPU",
        9, 4, 8, 7, 9, 8,
        "Backed directly by N=20 PostBase20 rescue (-5.9c F0, -0.74 Comb) minus 1-way ADR drift.",
    ),
    (
        "H27",
        "Selective Visual-Token Compression (xyzDist 0.5x vs Pixel-DS vs Mouth/Hand ROI)",
        "Fast Refinement",
        "+2-5 s",
        "0.5 day / 45m GPU",
        7, 3, 8, 8, 8, 7,
        "75-85% fewer video tokens during audio regen; simple drop-in Arm E/F baseline vs cache.",
    ),
    (
        "H30",
        "Modality-Split LiteCa + Swift Audio Cache Veto & Exp-D Block Refresh",
        "Speed + Quality",
        "Faster (1.9-2.3x)",
        "1 day / 45m GPU",
        7, 2, 9, 7, 9, 7,
        "Directly cures Part-2 LiteCa FE6/N4 Katana HNR crash (+2.7->-3.0 dB) for Base 25st.",
    ),
    (
        "H62",
        "Per-40Hz-Frame Harmonicity/Flatness-Gated Repair Blending",
        "Zero-Regression Gate",
        "+0.05 s",
        "3 hr / 30m GPU",
        8, 5, 9, 8, 8, 8,
        "Solves BaseTail46 rain collapse even inside mixed dialogue-in-rain clips; trivial STFT gate.",
    ),
    (
        "H28_36",
        "Audio Decoder Jacobian Atlas (H36) + Spectral Hybrid Sampling (H28)",
        "Fast Refinement",
        "+0.1 s",
        "1 day / 1 GPU-hr",
        7, 4, 9, 6, 6, 7,
        "Maps 32-ch latent basis -> acoustic bands; deterministic envelope + stochastic residual.",
    ),
    # --- Trained Lightweight Repair Guides & Corruption Counterfactuals ---
    (
        "H1.1",
        "H3MiniAudioGuide (~2-4 MiB Bottleneck-64 Residual, B36/42/48)",
        "Learned Repair",
        "+0.05 s",
        "1 day / 1.5 GPU-hr",
        9, 3, 10, 6, 8, 8,
        "Directly ports Exp 68/88 MiniJerkGuide (4 MiB, +0.3s) onto 40x smaller audio token stream.",
    ),
    (
        "H49_50",
        "Deliberate Synthetic DSP Corruption Counterfactuals + Shimmer Removal Cap",
        "Learned Repair",
        "+0.0 s (Dial)",
        "1 day / 1 GPU-hr",
        8, 6, 10, 7, 8, 9,
        "Zero expensive 720p rollouts to generate 1000s of exact (clean, defect) repair pairs.",
    ),
    (
        "H12_16",
        "2D (sigma_v, sigma_a) MosaicAudio Specialist MiniAudioGuides (6 Specialists)",
        "Learned Repair",
        "+0.1 s",
        "2-3 days / 4 GPU-hr",
        10, 6, 9, 4, 7, 9,
        "Highest quality ceiling inside Turbo + substeps with zero speech-vs-SFX tradeoff.",
    ),
    (
        "H52",
        "External Restoration Teacher (SonicMaster) Gated Distillation",
        "Learned Repair",
        "+0.1 s",
        "2 days / 3 GPU-hr",
        7, 3, 9, 4, 6, 5,
        "Useful complement to Base-25st teacher, but requires strict anti-hallucination gating.",
    ),
    (
        "H1.5_55",
        "Binary 0/1 Surgical Audio Infill + SpectraMend Confidence-Weighted TF Blend",
        "Surgical Edit",
        "+2-5 s (flagged)",
        "1 day / 1 GPU-hr",
        8, 7, 7, 6, 8, 7,
        "Fixes localized mangled words/notes without touching clean spans; Exp 84 mask solved.",
    ),
    # --- Steering, Reference Disentanglement & Multi-Stem Control ---
    (
        "H3.5",
        "Jacobian Ref2VA Emotion-vs-Identity Leak Measurement (32x32)",
        "Ref Control Gate",
        "0 (diagnostic)",
        "20 min / 15m GPU",
        4, 7, 10, 10, 10, 8,
        "15-min 32x32 experiment quantifying exact prosody leak in stock ref2va today.",
    ),
    (
        "H3.3",
        "Voiced-Only, Time-Shuffled & Mono-Prototype ref_audio Conditioning",
        "Ref Timbre Control",
        "+0.0 s (faster)",
        "1 hr / 30m GPU",
        6, 9, 10, 9, 8, 8,
        "Zero-training tensor transform before audio_patch_proj stripping room/noise/cadence.",
    ),
    (
        "H25",
        "5-Arm Cross-Lab Sync-Head Validation (MatlowAI cap fblissjr, B23.H50 Hub)",
        "Sync & Control",
        "+0.0 s",
        "2-3 hr / 1 GPU-hr",
        6, 8, 10, 8, 9, 9,
        "p<1e-9 independent overlap on 4 A<-V heads + B23.H50; unlocks surgical lip-sync & mute.",
    ),
    (
        "H2.3",
        "Audio-Stream cProjCos Counterfactual Judge & Audio Reverse Q-Former",
        "Control & Judge",
        "+0.3 s",
        "3 hr / 1 GPU-hr",
        6, 8, 8, 8, 9, 9,
        "Exp A hit 10/10 on video; enables automated Best-of-N judging & clause attribution.",
    ),
    (
        "H63",
        "Closed-Loop Audio cProjCos -> ClauseVolume Softmax Auto-Balancer",
        "Control & Quality",
        "+0.5 s (cached)",
        "1 day / 1 GPU-hr",
        7, 9, 8, 6, 7, 8,
        "Fixes ignored <Audio 1> refs, BGM drown-out, and dialogue balance in one zero-train pass.",
    ),
    (
        "H15_46",
        "10-Factor DSP Factorization Lab + MSRCodec Probes -> <500KB Dials & 4-Slot RefMods",
        "Separation & Timbre",
        "+0.0 s (LoRA)",
        "1.5 days / 2 GPU-hr",
        7, 10, 10, 6, 8, 10,
        "Cleanest supervision for noise/room/BGM/timbre/prosody separation; zero-hook sliders.",
    ),
    (
        "H31_32",
        "AudioRefRouter Depth-Split Release + ClauseVolume Continuous Prompt Sliders",
        "Ref & Clause Control",
        "+0.1 s",
        "1 day / 1 GPU-hr",
        6, 9, 9, 7, 8, 8,
        "Existing fblissjr H3 reference code; continuous m_dialogue/m_music/m_ref + melody drop.",
    ),
    (
        "H37",
        "Unified Exact-LSE Attention Partition Engine (H3 Core Infrastructure)",
        "Core Architecture",
        "+0.05 s",
        "2-3 days / 1 GPU-hr",
        7, 9, 9, 4, 9, 10,
        "Replaces conflicting monkeypatches; single foundation for H61/H26/H11/H31/H32/H59/H63.",
    ),
    (
        "H11_39",
        "Native Multi-Stem Generation (Soundwich + Multi-Take + AVCache Residuals)",
        "Multi-Stem DAW",
        "+3-8 s",
        "2-3 days / 2 GPU-hr",
        7, 10, 6, 4, 8, 9,
        "Soundwich already supports H3; combining with cached video brings native stems to 1 GPU.",
    ),
    (
        "H20",
        "AV-FlowEdit / EchoEdit Spectrally Selective Difference-Flow Editing",
        "Surgical Edit",
        "+2-4 s",
        "1.5 days / 1 GPU-hr",
        7, 9, 7, 5, 7, 7,
        "Inversion-free room/SFX/delivery swaps without discarding untouched dialogue.",
    ),
    (
        "H14_24",
        "Closed-Loop Latent-Probe Acoustic Dials (H14) & Probe-to-LoRA Compilation (H24)",
        "Closed-Loop Control",
        "+0.2 s / +0.0 s",
        "2-3 days / 3 GPU-hr",
        7, 9, 8, 4, 7, 8,
        "Turns Dials into calibrated knobs (target LUFS/F0/StCorr/DRR) instead of blind strengths.",
    ),
    (
        "H18_47",
        "Per-Character Identity Routing (NAVA) & Query-Selective Ref (Point-and-Play)",
        "Multi-Speaker Ref",
        "+0.2 s",
        "2-3 days / 2 GPU-hr",
        5, 9, 8, 4, 7, 7,
        "Solves multi-character voice binding and extracting one source timbre from a mixed clip.",
    ),
    (
        "H44_58",
        "4-Axis Decoupled Sampler (Integration/Cond Sigma + Fractional/Binary Mask)",
        "Long-Form / Infill",
        "+0.0 s",
        "1.5 days / 1 GPU-hr",
        7, 8, 10, 6, 9, 9,
        "Fixes Exp 84 runes & long-form boundary gibberish via xmarre + SigmaFix contract.",
    ),
    # --- Fine-Tuning & Long-Term Architecture ---
    (
        "H41_42",
        "AcademiaSD Audio-LoRA Video-Collapse Cure (DeTangle Excision & Orthogonal Gradients)",
        "Audio Fine-Tuning",
        "+0.0 s",
        "2 days / 3-4 GPU-hr",
        8, 9, 10, 5, 8, 9,
        "Unlocks training studio voice/foley/music H3 LoRAs with zero video collapse or anchors.",
    ),
    (
        "H64b",
        "Frozen-Encoder Stereo-Aware BigVGAN Decoder Upgrade (Gated on H17)",
        "Codec Upgrade",
        "+0.0 s DiT",
        "3-4 days / 6 GPU-hr",
        8, 3, 10, 3, 7, 9,
        "ONLY if H17 reveals a BigVGAN ceiling: drop-in upgrade for EVERY H3 checkpoint.",
    ),
    (
        "H19_56",
        "SepGen Estimated-Clean Stem Branch (H19) & PhysWave 4D Trajectory Audio (H56)",
        "Long-Term R&D",
        "+1-3 s",
        "1-2 weeks / 10+ GPU-hr",
        6, 10, 7, 2, 6, 8,
        "True pre-mix stem separation & 3D spatial source trajectories for future 4D scenes.",
    ),
]


def score_row(row: tuple) -> dict:
    eid, title, bucket, lat, eff, q, c, s, e, p, u, rat = row
    # 1. Pure Audio-Quality Bang-for-Effort (1-10)
    aq_roi = 0.34 * q + 0.14 * s + 0.24 * e + 0.16 * p + 0.12 * u
    # 2. Control & Disentanglement Bang-for-Effort (1-10)
    ctrl_roi = 0.34 * c + 0.14 * q + 0.14 * s + 0.20 * e + 0.18 * p
    # 3. Balanced Overall ROI (1-10)
    total_roi = 0.25 * q + 0.17 * c + 0.14 * s + 0.20 * e + 0.14 * p + 0.10 * u
    # 4. Asymmetric Bang/Effort Leverage Ratio (Value*Confidence / EffortCost)
    effort_cost = 11 - e  # 1 (easiest) to 10 (hardest)
    aq_leverage = ((0.55 * q + 0.25 * u + 0.20 * s) * (p / 10.0)) / effort_cost
    return {
        "id": eid,
        "title": title,
        "bucket": bucket,
        "latency": lat,
        "effort": eff,
        "Q": q,
        "C": c,
        "S": s,
        "E": e,
        "P": p,
        "U": u,
        "aq_roi": round(aq_roi, 2),
        "ctrl_roi": round(ctrl_roi, 2),
        "total_roi": round(total_roi, 2),
        "aq_leverage": round(aq_leverage, 2),
        "rationale": rat,
    }


def main() -> None:
    scored = [score_row(r) for r in EXPERIMENTS]
    by_aq = sorted(scored, key=lambda x: (x["aq_roi"], x["aq_leverage"]), reverse=True)
    by_ctrl = sorted(scored, key=lambda x: (x["ctrl_roi"], x["C"]), reverse=True)
    by_lev = sorted(scored, key=lambda x: (x["aq_leverage"], x["aq_roi"]), reverse=True)

    JSON_PATH.write_text(json.dumps(scored, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# MiniMax-H3 Audio Experiments — Multi-Criteria 1–10 ROI Scorecard",
        "",
        "> **Epistemic Note:** All 1–10 ratings below are **calibrated engineering triage priors** (not measured experimental outcomes), generated reproducibly by [`score_experiments.py`](score_experiments.py) from local telemetry (`E01–E15`), locally installed node inventory, and our 73-node knowledge graph ([`GRAPH_REPORT.md`](GRAPH_REPORT.md)).",
        "",
        "## Scoring Rubric (1–10, Higher = Better)",
        "",
        "| Code | Axis | Definition |",
        "| :--- | :--- | :--- |",
        "| **`Q`** | **Audio Quality Gain** | Expected perceptual & electroacoustic improvement (`F0Jit`, `HNR`, `CombPk`, `StCorrM`, `BW95`, `THD/IMD`, zero SFX regression). |",
        "| **`C`** | **Control & Separation** | Direct acoustic steering, timbre-vs-exact-match, noise/room/BGM separation, sync, or multi-stem control. |",
        "| **`S`** | **Speed / Zero-Cost Elegance** | `10` = `+0.0 s` / zero hooks / faster; `8` = `<1–2 s`; `5` = `+3–8 s`; `1` = very heavy overhead. |",
        "| **`E`** | **Ease / Low Effort** | `10` = `<30 min` script, 0 training, code on disk; `7` = half-day / `<1 GPU-hr`; `4` = 2–3 days / `3–4 GPU-hr`; `2` = multi-week. |",
        "| **`P`** | **Confidence (Prob. Works)** | `9–10` = directly backed by verified local H3 data/code; `7–8` = strong paper/cross-model proof; `5–6` = exploratory/off-manifold risk. |",
        "| **`U`** | **Downstream Unlock** | Stage-0 bug elimination, graph betweenness centrality, or architectural reuse across other tracks. |",
        "",
        "**Formulas:**",
        "- **`AQ_ROI` (Audio Quality Bang-for-Effort):** `0.34*Q + 0.14*S + 0.24*E + 0.16*P + 0.12*U`",
        "- **`Leverage` (Asymmetric Bang / Effort Cost):** `((0.55*Q + 0.25*U + 0.20*S) * (P/10)) / (11 - E)`",
        "- **`CTRL_ROI` (Control & Timbre Bang-for-Effort):** `0.34*C + 0.14*Q + 0.14*S + 0.20*E + 0.18*P`",
        "",
        "---",
        "",
        "## 1. Top 15 — Audio Quality Bang-for-Effort (`AQ_ROI`)",
        "",
        "| Rank | ID | Experiment | `Q` | `C` | `S` | `E` | `P` | `U` | **`AQ_ROI`** | **Lev** | Latency | Effort |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for i, r in enumerate(by_aq[:15], 1):
        lines.append(
            f"| {i} | **`{r['id']}`** | {r['title']} | {r['Q']} | {r['C']} | {r['S']} | {r['E']} | {r['P']} | {r['U']} | **{r['aq_roi']:.2f}** | `{r['aq_leverage']:.2f}` | {r['latency']} | {r['effort']} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Top 10 — Asymmetric Lottery Tickets (Highest Value ÷ Effort Cost)",
        "",
        "Experiments you can finish in **15 minutes to 2 hours** that immediately eliminate hidden traps or deliver `+0.0 s` permanent gains:",
        "",
        "| Rank | ID | Experiment | `Q` | `E` | `P` | `U` | **Leverage** | Why Do This Immediately |",
        "|---:|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for i, r in enumerate(by_lev[:10], 1):
        lines.append(
            f"| {i} | **`{r['id']}`** | {r['title']} | {r['Q']} | {r['E']} | {r['P']} | {r['U']} | **{r['aq_leverage']:.2f}** | {r['rationale']} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 3. Top 10 — Audio Control, Timbre & Separation Bang-for-Effort (`CTRL_ROI`)",
        "",
        "| Rank | ID | Experiment | `C` | `Q` | `S` | `E` | `P` | **`CTRL_ROI`** | Rationale |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for i, r in enumerate(by_ctrl[:10], 1):
        lines.append(
            f"| {i} | **`{r['id']}`** | {r['title']} | {r['C']} | {r['Q']} | {r['S']} | {r['E']} | {r['P']} | **{r['ctrl_roi']:.2f}** | {r['rationale']} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 4. Complete Scored Ledger (All 38 Distinct Experiments)",
        "",
        "| ID | Bucket | `Q` | `C` | `S` | `E` | `P` | `U` | `AQ_ROI` | `CTRL_ROI` | `TOTAL` | `Lev` | Experiment |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in sorted(scored, key=lambda x: x["total_roi"], reverse=True):
        lines.append(
            f"| **`{r['id']}`** | {r['bucket']} | {r['Q']} | {r['C']} | {r['S']} | {r['E']} | {r['P']} | {r['U']} | {r['aq_roi']:.2f} | {r['ctrl_roi']:.2f} | **{r['total_roi']:.2f}** | {r['aq_leverage']:.2f} | {r['title']} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 5. Optimal 3-Day Highest-ROI Sprint Plan (Maximizing Audio Quality First)",
        "",
        "1. **Sprint Block A (~2 hours, zero training, runs mostly even while GPU 1 is busy):** `H17` (Audio-VAE Ceiling, ~2 GiB VRAM) + `H64a` (`+50 ms` pre-roll edge-step trim) + `H3.5` (`15 min` `32×32` ref2va emotion leak) + `H3.3` (`30 min` `32×32` voiced-only/shuffled `ref_audio`).",
        "2. **Sprint Block B (~3 hours once 1 GPU is free, `+0.0 s` permanent Turbo floor):** `H43` (4-way Dual-Clock parity) → `H35` (`15 min` step-by-step `x0_pred` onset filmstrip) → **`H65` (Reverse `DeTangle` Audio-Excised Turbo LoRA `vid=1.0, aud=α`)** + **`H13` (Shortest-Path Audio Schedule)** + **`H59` (`L↔R` Stereo Head Atlas & Side Unclamp)**.",
        "3. **Sprint Block C (Day 2–3, sub-second high-res finish & zero SFX regression):** `H26+H38` (8-Arm Bakeoff using already-installed `ComfyUI-H3-AudioRefine`) → **`H61` + `H60`** (3-tier `<0.3 s/step` Exact-LSE residual cache + Two-Phase Clean Finish) + **`H62`** (Per-`40 Hz`-frame harmonicity gate so rain/SFX never degrades) → **`H1.1`/`H12+H16`** (2D Specialist `H3MiniAudioGuide`s trained with `H49+H50` synthetic corruption pairs).",
        "",
    ]

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print(f"Scored {len(scored)} experiments -> {REPORT_PATH.name} & {JSON_PATH.name}")
    print("\n=== TOP 10 AUDIO QUALITY BANG-FOR-EFFORT (AQ_ROI) ===")
    for i, r in enumerate(by_aq[:10], 1):
        print(f"  {i:2d}. {r['id']:7s} AQ_ROI={r['aq_roi']:4.2f} Lev={r['aq_leverage']:4.2f} [Q{r['Q']} C{r['C']} S{r['S']} E{r['E']} P{r['P']} U{r['U']}] | {r['title']}")
    print("\n=== TOP 8 CONTROL / TIMBRE BANG-FOR-EFFORT (CTRL_ROI) ===")
    for i, r in enumerate(by_ctrl[:8], 1):
        print(f"  {i:2d}. {r['id']:7s} CTRL={r['ctrl_roi']:4.2f} [C{r['C']} Q{r['Q']} S{r['S']} E{r['E']} P{r['P']}] | {r['title']}")


if __name__ == "__main__":
    main()
