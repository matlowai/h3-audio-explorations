#!/usr/bin/env python3
"""Wave 8A (GPU 1): Stage-1 Sampler/Hybrid Solver Lab + Fixed H3PostVideoAudioPass v2 + 440Hz Test Tone.

Directly tests:
  1. Pure Base H3 25-step ground truth (also reference for Mel-Cosine similarity + 440Hz test-tone THD).
  2. Pika 6-step native `lcm` vs pure `euler` vs `Hybrid lcm4->euler2` vs `Audio-Only Euler2` vs `LCM tapered noise`.
  3. Fixed `H3PostVideoAudioPass v2` (exact `t_v` fresh text + cached frozen video K/V):
     - Full generation (`denoise=1.0`, 20 Base Euler steps, `CFG=1.0` matching Base 25st)
     - Audio-to-Audio partial denoise (`denoise=0.65`, 20 steps, `CFG=1.0`) preserving Pika's A/V sync!
     - Audio-to-Audio gentle CFG (`denoise=0.70`, 16 steps, `CFG=1.35`)
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_autonomous_waves36 as raw36
from audio_quality_meter import load_audio_f32, log_mel_profile, score_audio_quality
from run_autonomous_waves36 import (
    PIKA_SIGMAS, PIKA_STOCK, build_sequential_reel, find_latest_mp4, score_full,
)

ROOT = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/wave8a_audio_sampler_lab")
WIDTH, HEIGHT, LENGTH = 864, 480, 124
SEED = 20260923

PROMPTS = {
    "test_tone_440hz": (
        "Static studio shot of an oscilloscope screen glowing with a smooth clean green sine wave "
        "next to a silver 440 Hz tuning fork vibrating steadily on a wooden desk, emitting a pure "
        "steady continuous 440 Hz concert A sine test tone with zero background noise, no speech, no music."
    ),
    "singing_bowl_bell": (
        "Close-up of a hand gently striking a gleaming bronze Tibetan singing bowl with a wooden "
        "mallet on a dark wood table in soft candlelight; a pure crystalline bell chime rings out "
        "and sustains smoothly with shimmering harmonic overtones in a quiet room."
    ),
    "piano_tuning_fork": (
        "Close-up of a pianist's hands striking a single resonant middle-C octave chord on a polished "
        "black concert grand piano in a quiet wood-paneled recital hall, holding the sustain pedal "
        "as the pure clear piano tone rings out and decays naturally with zero background chatter."
    ),
    "broadway_woman": (
        "Medium shot of a pretty young woman in her mid-20s in a sparkling emerald sequined gown "
        "standing center stage under a warm golden Broadway spotlight, singing a soaring melodic "
        "showtune chorus with radiant emotion and expressive vibrato while a rich theater orchestra "
        "swells cleanly beneath her voice, crisp cinema camera."
    ),
    "dialog_emotional": (
        "Intimate close-up of a young woman sitting by a rain-streaked cafe window at dusk, tearful "
        "eyes glistening as she speaks softly and urgently to the camera with raw emotional "
        "vulnerability: 'I waited three years for you to tell me the truth, and you still can't "
        "look me in the eyes.' Clear studio vocal intimacy, gentle rain pattering softly outside."
    ),
    "guitar_riff": (
        "Dynamic close-up of a guitarist's hands shredding a punchy blues-rock electric guitar riff "
        "on a sunburst Stratocaster under moody amber stage lights, crisp clean tube-amp crunch with "
        "tight rhythmic bends and shimmering sustain, zero crowd chatter."
    ),
}

ARMS = [
    {"id": "01_base_25st_ref", "label": "Base H3 25-step Ref (euler)", "base25": True},
    {"id": "02_pika_6st_lcm_stock", "label": "Stock Pika 6st (lcm)"},
    {"id": "03_pika_6st_euler", "label": "Pika 6st Pure Euler", "sampler": "euler"},
    {
        "id": "04_pika_hybrid_lcm4_euler2",
        "label": "Pika Hybrid LCM4->Euler2 (0s)",
        "hybrid": dict(switch_sigma=0.60, s_noise=1.0, s_noise_end=1.0, audio_only_euler=False),
    },
    {
        "id": "05_pika_audio_euler2",
        "label": "Pika Video-LCM + Audio-Euler2 (0s)",
        "hybrid": dict(switch_sigma=0.60, s_noise=1.0, s_noise_end=1.0, audio_only_euler=True),
    },
    {
        "id": "06_pika_lcm_taper04",
        "label": "Pika LCM Tapered Noise 1.0->0.4 (0s)",
        "hybrid": dict(switch_sigma=0.0, s_noise=1.0, s_noise_end=0.4, audio_only_euler=False),
    },
    {
        "id": "07_postbase_v2_20st_cfg10_d100",
        "label": "PostBase v2 20st CFG=1.0 d=1.0 (Exact t_v)",
        "post": dict(steps=20, denoise=1.0, cfg_scale=1.0, kv_cache_mode="fp8", kv_refresh_every=0),
    },
    {
        "id": "08_postbase_v2_20st_cfg10_d065",
        "label": "PostBase v2 A2A 20st CFG=1.0 d=0.65",
        "post": dict(steps=20, denoise=0.65, cfg_scale=1.0, kv_cache_mode="fp8", kv_refresh_every=0),
    },
    {
        "id": "09_postbase_v2_16st_cfg135_d070",
        "label": "PostBase v2 A2A 16st CFG=1.35 d=0.70",
        "post": dict(steps=16, denoise=0.70, cfg_scale=1.35, kv_cache_mode="fp8", kv_refresh_every=0),
    },
]


def measure_tone_thd(mp4_path: Path) -> dict:
    """Measure dominant spectral peak frequency (Hz), IEEE THD (%), and tonal SNR on sustained region."""
    try:
        sr = 44100
        y = load_audio_f32(mp4_path, sr=sr)
        if y.ndim > 1:
            y = y.mean(axis=1)
        # Focus on steady middle 60% (avoid start/end transient)
        n = len(y)
        seg = y[int(0.2 * n) : int(0.8 * n)]
        if len(seg) < 4096 or float(np.sqrt(np.mean(seg ** 2))) < 1e-4:
            return {"peak_hz": 0.0, "thd_pct": 100.0, "tone_snr_db": -20.0}
        win = np.hanning(len(seg))
        spec = np.abs(np.fft.rfft(seg * win)) ** 2
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
        # Restrict fundamental search to 80..2000 Hz
        mask = (freqs >= 80.0) & (freqs <= 2000.0)
        idx_rel = int(np.argmax(spec[mask]))
        f0 = float(freqs[mask][idx_rel])
        bw = max(12.0, 0.03 * f0)
        p_fund = float(spec[np.abs(freqs - f0) <= bw].sum())
        p_harm = 0.0
        for h in range(2, 10):
            fh = h * f0
            if fh < sr * 0.45:
                p_harm += float(spec[np.abs(freqs - fh) <= bw * 1.5].sum())
        p_tot = float(spec[(freqs >= 40.0) & (freqs <= 12000.0)].sum()) + 1e-12
        thd_pct = 100.0 * math.sqrt(max(p_harm, 0.0) / max(p_fund, 1e-12))
        p_noise = max(p_tot - p_fund - p_harm, 1e-12)
        tone_snr_db = 10.0 * math.log10(max(p_fund + p_harm, 1e-12) / p_noise)
        return {
            "peak_hz": round(f0, 1),
            "thd_pct": round(min(thd_pct, 999.0), 1),
            "tone_snr_db": round(tone_snr_db, 2),
        }
    except Exception:
        return {"peak_hz": 0.0, "thd_pct": 100.0, "tone_snr_db": -20.0}


def build_wf(prompt_text: str, arm: dict, prefix: str) -> dict:
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3/minimax_h3_video_vae_fp16.safetensors"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3/minimax_h3_audio_vae_fp32.safetensors"}},
        "10": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt_text, "width": WIDTH, "height": HEIGHT, "length": LENGTH}},
        "21": {"class_type": "RandomNoise", "inputs": {"noise_seed": SEED}},
    }

    if arm.get("base25"):
        model_ref = ["1", 0]
        wf["20"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        wf["23"] = {"class_type": "BasicScheduler", "inputs": {"model": model_ref, "scheduler": "simple", "steps": 25, "denoise": 1.0}}
        sampler_ref = ["20", 0]
    else:
        wf["5"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": PIKA_STOCK, "strength_model": 1.0}}
        model_ref = ["5", 0]
        wf["23"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": PIKA_SIGMAS}}
        if arm.get("hybrid"):
            wf["20"] = {"class_type": "H3HybridLCMEulerSampler", "inputs": arm["hybrid"]}
        else:
            wf["20"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": arm.get("sampler", "lcm")}}
        sampler_ref = ["20", 0]

    wf["22"] = {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": ["10", 0]}}
    wf["30"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["21", 0], "guider": ["22", 0], "sampler": sampler_ref, "sigmas": ["23", 0], "latent_image": ["10", 1]}}
    final_latent = ["30", 0]

    if arm.get("post"):
        p = arm["post"]
        wf["35"] = {
            "class_type": "H3PostVideoAudioPass",
            "inputs": {
                "model": ["1", 0],
                "conditioning": ["10", 0],
                "latent": ["30", 0],
                "steps": p["steps"],
                "denoise": p["denoise"],
                "cfg_scale": p["cfg_scale"],
                "seed": SEED,
                "kv_cache_mode": p.get("kv_cache_mode", "fp8"),
                "kv_refresh_every": p.get("kv_refresh_every", 0),
            },
        }
        final_latent = ["35", 0]

    wf["31"] = {"class_type": "VAEDecode", "inputs": {"samples": final_latent, "vae": ["3", 0]}}
    wf["32"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": final_latent, "vae": ["4", 0]}}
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


def write_report(results: dict):
    lines = ["# Wave 8A: Stage-1 Sampler/Hybrid Solver + Fixed PostBase v2 + 440Hz Test Tone (1 Seed/Prompt)\n"]
    # Overall mean across 6 prompts
    lines.append("## Mean Across All 6 Prompts (6 clips/arm)\n")
    lines.append("| Arm | Time | `dy_hf` | `jerk` | `sharp` | `HNR_dB` | `Purity` | `F0_jit` | `HF_fizz` | `SilFlr` | `AV_r` | `MelCosRef` |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in ARMS:
        aid = arm["id"]
        rows = [results[pk][aid] for pk in PROMPTS if pk in results and aid in results[pk]]
        if not rows:
            continue
        m = lambda k: sum(r.get(k, 0.0) for r in rows) / len(rows)
        lines.append(
            f"| `{aid}` | {m('elapsed_s'):.1f}s | {m('v_dy_hf'):.3f} | {m('v_jerk'):.3f} | {m('v_sharp'):.1f} | "
            f"{m('hnr_db'):.2f} | {m('thd_purity'):.3f} | {m('f0_jit_c'):.1f}c | {m('hf_fizz_db'):.1f} | "
            f"{m('sil_flr_db'):.1f} | {m('av_sync_r'):+.3f} | {m('mel_cos_ref'):.3f} |"
        )
    lines.append("")

    for pk in PROMPTS:
        if pk not in results:
            continue
        lines.append(f"## `{pk}`\n")
        if pk in ("test_tone_440hz", "singing_bowl_bell", "piano_tuning_fork"):
            lines.append("| Arm | Time | `Peak_Hz` | `THD_%` | `ToneSNR` | `HNR_dB` | `Purity` | `F0_jit` | `HF_fizz` | `AV_r` | `MelCosRef` |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for arm in ARMS:
                r = results[pk].get(arm["id"])
                if not r:
                    continue
                lines.append(
                    f"| `{arm['id']}` | {r['elapsed_s']:.1f}s | {r.get('peak_hz',0):.1f} | {r.get('thd_pct',0):.1f}% | "
                    f"{r.get('tone_snr_db',0):.1f} | {r['hnr_db']:.2f} | {r['thd_purity']:.3f} | {r['f0_jit_c']:.1f}c | "
                    f"{r['hf_fizz_db']:.1f} | {r['av_sync_r']:+.3f} | {r.get('mel_cos_ref',0):.3f} |"
                )
        else:
            lines.append("| Arm | Time | `dy_hf` | `jerk` | `sharp` | `HNR_dB` | `Purity` | `F0_jit` | `HF_fizz` | `AV_r` | `MelCosRef` |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for arm in ARMS:
                r = results[pk].get(arm["id"])
                if not r:
                    continue
                lines.append(
                    f"| `{arm['id']}` | {r['elapsed_s']:.1f}s | {r['v_dy_hf']:.3f} | {r['v_jerk']:.3f} | {r['v_sharp']:.1f} | "
                    f"{r['hnr_db']:.2f} | {r['thd_purity']:.3f} | {r['f0_jit_c']:.1f}c | {r['hf_fizz_db']:.1f} | "
                    f"{r['av_sync_r']:+.3f} | {r.get('mel_cos_ref',0):.3f} |"
                )
        lines.append("")

    (ROOT / "WAVE8A_REPORT.md").write_text("\n".join(lines))


def _to_mono(y: np.ndarray) -> np.ndarray:
    return y.mean(axis=1) if y.ndim > 1 else y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8200")
    args = ap.parse_args()

    clips_dir = ROOT / "clips"
    reels_dir = ROOT / "reels"
    clips_dir.mkdir(parents=True, exist_ok=True)
    reels_dir.mkdir(parents=True, exist_ok=True)

    res_path = ROOT / "results_wave8a.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}

    for pk, ptxt in PROMPTS.items():
        results.setdefault(pk, {})
        ref_mp4 = clips_dir / f"{pk}__01_base_25st_ref.mp4"
        ref_mel = log_mel_profile(_to_mono(load_audio_f32(ref_mp4, sr=44100))) if ref_mp4.exists() else None
        reel_items = []
        for arm in ARMS:
            aid = arm["id"]
            dst = clips_dir / f"{pk}__{aid}.mp4"
            if aid in results[pk] and dst.exists():
                print(f"[SKIP] {pk}/{aid}")
                reel_items.append((arm["label"], dst))
                continue
            if dst.exists() and aid not in results[pk]:
                print(f"[SCORE-EXISTING] {pk}/{aid}", flush=True)
                elapsed = 0.0
            else:
                prefix = f"w8a_{pk}_{aid}"
                wf = build_wf(ptxt, arm, prefix)
                print(f"[RUN]  W8A {pk} / {aid} ...", flush=True)
                elapsed = submit_and_wait(args.url, wf)
                src = find_latest_mp4(prefix)
                shutil.copy2(src, dst)
            sc = score_full(dst)
            if aid == "01_base_25st_ref":
                ref_mel = log_mel_profile(_to_mono(load_audio_f32(dst, sr=44100)))
                sc["mel_cos_ref"] = 1.0
            elif ref_mel is not None:
                aq = score_audio_quality(dst, ref_mel=ref_mel)
                sc["mel_cos_ref"] = aq.get("mel_cos_ref", 0.0)
            else:
                sc["mel_cos_ref"] = 0.0
            tone = measure_tone_thd(dst)
            sc.update(tone)
            sc["elapsed_s"] = round(elapsed, 1)
            sc["mp4"] = str(dst)
            results[pk][aid] = sc
            res_path.write_text(json.dumps(results, indent=2))
            write_report(results)
            print(
                f"[DONE] W8A {pk}/{aid} ({elapsed:.1f}s): dy={sc['v_dy_hf']:.3f} jerk={sc['v_jerk']:.3f} "
                f"sharp={sc['v_sharp']:.1f} | HNR={sc['hnr_db']:.2f}dB Pur={sc['thd_purity']:.3f} "
                f"Jit={sc['f0_jit_c']:.1f}c Fizz={sc['hf_fizz_db']:.1f} AV={sc['av_sync_r']:+.3f} "
                f"MelRef={sc.get('mel_cos_ref',0):.3f} | F0={tone['peak_hz']:.0f}Hz THD={tone['thd_pct']:.1f}%",
                flush=True,
            )
            reel_items.append((arm["label"], dst))

        reel_out = reels_dir / f"{pk}_wave8a_sequential.mp4"
        build_sequential_reel(reel_items, reel_out, f"Wave 8A: {pk}")
        print(f"[REEL] {reel_out}", flush=True)

    write_report(results)
    print(f"WAVE 8A COMPLETE -> {ROOT / 'WAVE8A_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
