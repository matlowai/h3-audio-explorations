#!/usr/bin/env python3
"""Wave 8B (GPU 0): Track 3 Closed-Form Per-Channel, Per-Modality RYS Communication Gate (DeTangle v0.3 §7.8).

Phase 1: Capture matched Base-H3 (25st) vs Pika+TempRYS (6st) block-32 hidden states on 4 calibration prompts.
Phase 2: Fit 24 KB closed-form per-channel ridge gates (g_vid[D], g_aud[D]) in <1s on CPU (ZERO backprop).
Phase 3: Evaluate OOD generalization on 6 prompts (4 seen + 2 strictly held-out: dialog_emotional, guitar_riff)
         x 2 seeds (20260923 + unseen seed 7771) against Stock Pika & Uniform Scalar TempRYS!
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_autonomous_waves36 import (
    PIKA_SIGMAS, PIKA_STOCK, PROMPTS, build_sequential_reel, find_latest_mp4, score_full,
)

ROOT = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/wave8b_track3_gate")
WIDTH, HEIGHT, LENGTH = 864, 480, 124
CAL_PROMPTS = ["action_rooftop", "broadway_woman", "singing_bowl_bell", "piano_tuning_fork"]
HELD_OUT_PROMPTS = ["dialog_emotional", "guitar_riff"]
ALL_PROMPTS = CAL_PROMPTS + HELD_OUT_PROMPTS
SEEDS = [20260923, 7771]
SVD_NOMLP = "pika_spectral/pika_svd_b12_23_nomlp.safetensors"


def build_wf(prompt_text: str, seed: int, prefix: str, *, base25: bool = False,
             pika_lora: str = PIKA_STOCK, lab: dict | None = None) -> dict:
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3/minimax_h3_video_vae_fp16.safetensors"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3/minimax_h3_audio_vae_fp32.safetensors"}},
        "10": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt_text, "width": WIDTH, "height": HEIGHT, "length": LENGTH}},
        "21": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
    }
    if base25:
        model_ref = ["1", 0]
        wf["20"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        wf["23"] = {"class_type": "BasicScheduler", "inputs": {"model": model_ref, "scheduler": "simple", "steps": 25, "denoise": 1.0}}
        sampler_ref = ["20", 0]
    else:
        wf["5"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": pika_lora, "strength_model": 1.0}}
        model_ref = ["5", 0]
        wf["20"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "lcm"}}
        wf["23"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": PIKA_SIGMAS}}
        sampler_ref = ["20", 0]

    if lab:
        defaults = dict(
            sampler=sampler_ref,
            rys_mode="off", rys_start=16, rys_end=32,
            rys_alpha_vid=0.0, rys_alpha_aud=0.0, rys_min_sigma=0.75, rys_max_sigma=0.99,
            audio_shield_strength=0.0, shield_scope="all",
            shield_min_sigma=0.75, shield_max_sigma=1.01, shield_lora_path="",
            audio_loop_passes=0, audio_loop_alpha=0.25,
            audio_loop_start=16, audio_loop_end=36,
            audio_loop_min_sigma=0.75, audio_loop_max_sigma=1.01,
            audio_loop_attn_only=False, xray_path="", shield_start=0, shield_end=50,
            rys_gate_path="", gate_capture_path="",
        )
        defaults.update(lab)
        wf["25"] = {"class_type": "H3AVStage1Lab", "inputs": defaults}
        sampler_ref = ["25", 0]

    wf["22"] = {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": ["10", 0]}}
    wf["30"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["21", 0], "guider": ["22", 0], "sampler": sampler_ref, "sigmas": ["23", 0], "latent_image": ["10", 1]}}
    wf["31"] = {"class_type": "VAEDecode", "inputs": {"samples": ["30", 0], "vae": ["3", 0]}}
    wf["32"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["30", 0], "vae": ["4", 0]}}
    wf["40"] = {"class_type": "CreateVideo", "inputs": {"images": ["31", 0], "audio": ["32", 0], "fps": 24}}
    wf["41"] = {"class_type": "MAIVideoOutVideo", "inputs": {"video": ["40", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}}
    return wf


def submit_and_wait(url: str, wf: dict, timeout_s: int = 900) -> float:
    t0 = time.time()
    req = urllib.request.Request(
        f"{url}/prompt",
        data=json.dumps({"prompt": wf}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        pid = json.loads(r.read())["prompt_id"]
    while True:
        with urllib.request.urlopen(f"{url}/history/{pid}", timeout=30) as r:
            h = json.loads(r.read())
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI error: {st}")
            return time.time() - t0
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"Timeout waiting for {pid}")
        time.sleep(2.0)


def fit_closed_form_gates(cap_dir: Path, gate_dir: Path) -> dict:
    """Solve closed-form per-channel ridge regression g_d = sum(x*y) / (sum(x^2) + lam) on CPU in <1s."""
    gate_dir.mkdir(parents=True, exist_ok=True)
    num_v = den_v = normy_v = None
    num_a = den_a = normy_a = None
    matched_steps = 0

    for pk in CAL_PROMPTS:
        b_recs = torch.load(cap_dir / f"base_{pk}.pt", map_location="cpu", weights_only=True)
        p_recs = torch.load(cap_dir / f"pika_{pk}.pt", map_location="cpu", weights_only=True)
        for pr in p_recs:
            sp = pr["sigma"]
            # Match nearest Base sigma within 0.03
            best_b = min(b_recs, key=lambda br: abs(br["sigma"] - sp))
            if abs(best_b["sigma"] - sp) > 0.04:
                continue
            matched_steps += 1
            if "h_vtemp" in pr and "dv" in pr and "h_vtemp" in best_b:
                n = min(pr["h_vtemp"].shape[0], best_b["h_vtemp"].shape[0])
                xv = pr["dv"][:n].float()
                yv = (best_b["h_vtemp"][:n].float() - pr["h_vtemp"][:n].float())
                nv = (xv * yv).sum(dim=0)
                dv2 = (xv * xv).sum(dim=0)
                yv2 = (yv * yv).sum(dim=0)
                num_v = nv if num_v is None else (num_v + nv)
                den_v = dv2 if den_v is None else (den_v + dv2)
                normy_v = yv2 if normy_v is None else (normy_v + yv2)
            if "h_aud" in pr and "da" in pr and "h_aud" in best_b:
                n = min(pr["h_aud"].shape[0], best_b["h_aud"].shape[0])
                xa = pr["da"][:n].float()
                ya = (best_b["h_aud"][:n].float() - pr["h_aud"][:n].float())
                na = (xa * ya).sum(dim=0)
                da2 = (xa * xa).sum(dim=0)
                ya2 = (ya * ya).sum(dim=0)
                num_a = na if num_a is None else (num_a + na)
                den_a = da2 if den_a is None else (den_a + da2)
                normy_a = ya2 if normy_a is None else (normy_a + ya2)

    assert num_v is not None and num_a is not None, "No matched Base/Pika capture steps!"
    num_v = torch.nan_to_num(num_v, nan=0.0, posinf=0.0, neginf=0.0)
    den_v = torch.nan_to_num(den_v, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    normy_v = torch.nan_to_num(normy_v, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    num_a = torch.nan_to_num(num_a, nan=0.0, posinf=0.0, neginf=0.0)
    den_a = torch.nan_to_num(den_a, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    normy_a = torch.nan_to_num(normy_a, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)

    cos_v = torch.nan_to_num(num_v / (torch.sqrt(den_v * normy_v) + 1e-8), nan=0.0)
    cos_a = torch.nan_to_num(num_a / (torch.sqrt(den_a * normy_a) + 1e-8), nan=0.0)

    lam_v = 0.25 * float(den_v.median().item()) + 1e-6
    lam_a = 0.25 * float(den_a.median().item()) + 1e-6
    g_v_raw = torch.nan_to_num(num_v / (den_v + lam_v), nan=0.0)
    g_a_raw = torch.nan_to_num(num_a / (den_a + lam_a), nan=0.0)

    # 1. Exact non-negative ridge gate [0.0, 0.60]
    g_v_nn = g_v_raw.clamp(0.0, 0.60)
    g_a_nn = g_a_raw.clamp(0.0, 0.60)
    torch.save({"g_vid": g_v_nn, "g_aud": g_a_nn}, gate_dir / "gate_nonneg_raw.pt")

    # 2. Mean-matched selective channel gate (exact same mean gain 0.25 vid / 0.20 aud as uniform scalar!)
    g_v_n25 = (g_v_nn * (0.25 / (float(g_v_nn.mean().item()) + 1e-8))).clamp(0.0, 0.75)
    g_a_n20 = (g_a_nn * (0.20 / (float(g_a_nn.mean().item()) + 1e-8))).clamp(0.0, 0.65)
    torch.save({"g_vid": g_v_n25, "g_aud": g_a_n20}, gate_dir / "gate_nonneg_norm25.pt")

    # 3. Signed ridge gate [-0.20, 0.60] (cancels anti-correlated Pika channels!)
    g_v_sgn = g_v_raw.clamp(-0.20, 0.60)
    g_a_sgn = g_a_raw.clamp(-0.20, 0.60)
    torch.save({"g_vid": g_v_sgn, "g_aud": g_a_sgn}, gate_dir / "gate_signed_raw.pt")

    diag = {
        "matched_steps": matched_steps,
        "dim": int(num_v.numel()),
        "vid_frac_pos_cos": round(float((cos_v > 0).float().mean().item()), 4),
        "vid_mean_cos": round(float(cos_v.mean().item()), 4),
        "vid_p90_cos": round(float(torch.quantile(cos_v, 0.9).item()), 4),
        "vid_p10_cos": round(float(torch.quantile(cos_v, 0.1).item()), 4),
        "vid_g_nn_mean": round(float(g_v_nn.mean().item()), 4),
        "vid_g_nn_max": round(float(g_v_nn.max().item()), 4),
        "aud_frac_pos_cos": round(float((cos_a > 0).float().mean().item()), 4),
        "aud_mean_cos": round(float(cos_a.mean().item()), 4),
        "aud_p90_cos": round(float(torch.quantile(cos_a, 0.9).item()), 4),
        "aud_p10_cos": round(float(torch.quantile(cos_a, 0.1).item()), 4),
        "aud_g_nn_mean": round(float(g_a_nn.mean().item()), 4),
        "aud_g_nn_max": round(float(g_a_nn.max().item()), 4),
    }
    (gate_dir / "gate_diagnostics.json").write_text(json.dumps(diag, indent=2))
    print("[TRACK3 FIT]", json.dumps(diag), flush=True)
    return diag


def write_report(results: dict, diag: dict, arms: list[dict]):
    lines = ["# Wave 8B: Track 3 Closed-Form Per-Channel RYS Gate (DeTangle v0.3 §7.8)\n"]
    lines.append("## Closed-Form Channel Alignment Diagnostics (4 Calibration Prompts, Block 32)\n")
    lines.append(f"- Matched `(prompt, sigma)` steps: **{diag['matched_steps']}**, hidden dim `D = {diag['dim']}` (**24 KB** total gate size)")
    lines.append(
        f"- **Video-Temporal `Δh_rys` vs `(h_base - h_pika)`:** `{diag['vid_frac_pos_cos']*100:.1f}%` positive channels, "
        f"mean cos `{diag['vid_mean_cos']:+.4f}` (`p10={diag['vid_p10_cos']:+.3f}`, `p90={diag['vid_p90_cos']:+.3f}`), "
        f"ridge non-neg mean `{diag['vid_g_nn_mean']:.3f}`"
    )
    lines.append(
        f"- **Audio `Δh_rys` vs `(h_base - h_pika)`:** `{diag['aud_frac_pos_cos']*100:.1f}%` positive channels, "
        f"mean cos `{diag['aud_mean_cos']:+.4f}` (`p10={diag['aud_p10_cos']:+.3f}`, `p90={diag['aud_p90_cos']:+.3f}`), "
        f"ridge non-neg mean `{diag['aud_g_nn_mean']:.3f}`\n"
    )

    def _table(title: str, subset_keys: list[str]):
        lines.append(f"## {title}\n")
        lines.append("| Arm | N | Time | `dy_hf` | `jerk` | `sharp` | `HNR_dB` | `Purity` | `F0_jit` | `HF_fizz` | `AV_r` |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for arm in arms:
            aid = arm["id"]
            rows = [results[k][aid] for k in subset_keys if k in results and aid in results[k]]
            if not rows:
                continue
            m = lambda f: sum(r.get(f, 0.0) for r in rows) / len(rows)
            lines.append(
                f"| `{aid}` | {len(rows)} | {m('elapsed_s'):.1f}s | {m('v_dy_hf'):.3f} | {m('v_jerk'):.3f} | "
                f"{m('v_sharp'):.1f} | {m('hnr_db'):.2f} | {m('thd_purity'):.3f} | {m('f0_jit_c'):.1f}c | "
                f"{m('hf_fizz_db'):.1f} | {m('av_sync_r'):+.3f} |"
            )
        lines.append("")

    all_keys = [f"{pk}__s{s}" for s in SEEDS for pk in ALL_PROMPTS]
    ood_prompt_keys = [f"{pk}__s{s}" for s in SEEDS for pk in HELD_OUT_PROMPTS]
    ood_seed_keys = [f"{pk}__s7771" for pk in ALL_PROMPTS]
    _table("All 6 Prompts × 2 Seeds (12 clips/arm)", all_keys)
    _table("Strictly Held-Out Unseen Prompts (`dialog_emotional`, `guitar_riff`, 4 clips/arm)", ood_prompt_keys)
    _table("Strictly Held-Out Unseen Seed (`s7771`, 6 clips/arm)", ood_seed_keys)

    (ROOT / "TRACK3_REPORT.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8199")
    args = ap.parse_args()

    cap_dir = ROOT / "captures"
    gate_dir = ROOT / "gates"
    clips_dir = ROOT / "clips"
    reels_dir = ROOT / "reels"
    for d in (cap_dir, gate_dir, clips_dir, reels_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Phase 1: Capture matched Base vs Pika+TempRYS hidden states on 4 calibration prompts
    for pk in CAL_PROMPTS:
        ptxt = PROMPTS[pk]
        b_pt = cap_dir / f"base_{pk}.pt"
        if not b_pt.exists():
            print(f"[CAP] Base 25st {pk} ...", flush=True)
            wf = build_wf(
                ptxt, 20260923, f"w8b_cap_base_{pk}", base25=True,
                lab=dict(rys_mode="off", rys_start=16, rys_end=32, rys_min_sigma=0.75, rys_max_sigma=0.99,
                         gate_capture_path=str(b_pt)),
            )
            dt = submit_and_wait(args.url, wf)
            print(f"[CAP] Base 25st {pk} done ({dt:.1f}s)", flush=True)
        p_pt = cap_dir / f"pika_{pk}.pt"
        if not p_pt.exists():
            print(f"[CAP] Pika+TempRYS {pk} ...", flush=True)
            wf = build_wf(
                ptxt, 20260923, f"w8b_cap_pika_{pk}", base25=False,
                lab=dict(rys_mode="temporal_only", rys_start=16, rys_end=32,
                         rys_alpha_vid=0.25, rys_alpha_aud=0.20, rys_min_sigma=0.75, rys_max_sigma=0.99,
                         gate_capture_path=str(p_pt)),
            )
            dt = submit_and_wait(args.url, wf)
            print(f"[CAP] Pika+TempRYS {pk} done ({dt:.1f}s)", flush=True)

    # Phase 2: Closed-form per-channel ridge fit (<1s on CPU!)
    diag = fit_closed_form_gates(cap_dir, gate_dir)

    arms = [
        {"id": "01_stock_pika", "label": "Stock Pika 6st"},
        {
            "id": "02_scalar_temprys_025_020",
            "label": "Uniform Scalar TempRYS (0.25 / 0.20)",
            "lab": dict(rys_mode="temporal_only", rys_start=16, rys_end=32,
                        rys_alpha_vid=0.25, rys_alpha_aud=0.20, rys_min_sigma=0.75, rys_max_sigma=0.99),
        },
        {
            "id": "03_track3_gate_nonneg_norm25",
            "label": "Track 3 24KB Channel Gate (Mean-Matched 0.25/0.20)",
            "lab": dict(rys_mode="temporal_only", rys_start=16, rys_end=32,
                        rys_alpha_vid=1.0, rys_alpha_aud=1.0, rys_min_sigma=0.75, rys_max_sigma=0.99,
                        rys_gate_path=str(gate_dir / "gate_nonneg_norm25.pt")),
        },
        {
            "id": "04_track3_gate_nonneg_raw",
            "label": "Track 3 24KB Ridge Gate NonNeg [0,0.6]",
            "lab": dict(rys_mode="temporal_only", rys_start=16, rys_end=32,
                        rys_alpha_vid=1.0, rys_alpha_aud=1.0, rys_min_sigma=0.75, rys_max_sigma=0.99,
                        rys_gate_path=str(gate_dir / "gate_nonneg_raw.pt")),
        },
        {
            "id": "05_track3_gate_signed_raw",
            "label": "Track 3 24KB Ridge Gate Signed [-0.2,0.6]",
            "lab": dict(rys_mode="temporal_only", rys_start=16, rys_end=32,
                        rys_alpha_vid=1.0, rys_alpha_aud=1.0, rys_min_sigma=0.75, rys_max_sigma=0.99,
                        rys_gate_path=str(gate_dir / "gate_signed_raw.pt")),
        },
        {
            "id": "06_track3_gate_plus_svd_nomlp",
            "label": "Track 3 Gate + Drop-In SVD NoMLP",
            "pika_lora": SVD_NOMLP,
            "lab": dict(rys_mode="temporal_only", rys_start=16, rys_end=32,
                        rys_alpha_vid=1.0, rys_alpha_aud=1.0, rys_min_sigma=0.75, rys_max_sigma=0.99,
                        rys_gate_path=str(gate_dir / "gate_nonneg_norm25.pt")),
        },
    ]

    res_path = ROOT / "results_wave8b.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}

    for seed in SEEDS:
        for pk in ALL_PROMPTS:
            key = f"{pk}__s{seed}"
            results.setdefault(key, {})
            reel_items = []
            for arm in arms:
                aid = arm["id"]
                dst = clips_dir / f"{key}__{aid}.mp4"
                if aid in results[key] and dst.exists():
                    print(f"[SKIP] {key}/{aid}")
                    reel_items.append((arm["label"], dst))
                    continue
                prefix = f"w8b_{key}_{aid}"
                wf = build_wf(
                    PROMPTS[pk], seed, prefix, base25=False,
                    pika_lora=arm.get("pika_lora", PIKA_STOCK), lab=arm.get("lab"),
                )
                print(f"[RUN]  W8B {key} / {aid} ...", flush=True)
                elapsed = submit_and_wait(args.url, wf)
                src = find_latest_mp4(prefix)
                shutil.copy2(src, dst)
                sc = score_full(dst)
                sc["elapsed_s"] = round(elapsed, 1)
                sc["mp4"] = str(dst)
                results[key][aid] = sc
                res_path.write_text(json.dumps(results, indent=2))
                write_report(results, diag, arms)
                print(
                    f"[DONE] W8B {key}/{aid} ({elapsed:.1f}s): dy={sc['v_dy_hf']:.3f} jerk={sc['v_jerk']:.3f} "
                    f"sharp={sc['v_sharp']:.1f} | HNR={sc['hnr_db']:.2f}dB Pur={sc['thd_purity']:.3f} "
                    f"Jit={sc['f0_jit_c']:.1f}c AV={sc['av_sync_r']:+.3f}",
                    flush=True,
                )
                reel_items.append((arm["label"], dst))
            if seed == 20260923:
                reel_out = reels_dir / f"{pk}_track3_gate_sequential.mp4"
                build_sequential_reel(reel_items, reel_out, f"Track 3 Gate: {pk}")
                print(f"[REEL] {reel_out}", flush=True)

    write_report(results, diag, arms)
    print(f"WAVE 8B COMPLETE -> {ROOT / 'TRACK3_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
