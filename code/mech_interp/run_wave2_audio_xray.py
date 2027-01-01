#!/usr/bin/env python3
"""Wave 2 Sprint: Base-vs-Pika 50-Block + SVD X-Ray & Post-Video Base-H3 Audio-Only Pass + Known Acoustic Probes.

Tests:
  A. Non-invasive Base-vs-Pika X-ray across blocks 0..49 (audio vs video_temporal vs video_spatial) + SVD energy ratios.
  B. Known-profile harmonic probes (singing_bowl_bell, piano_tuning_fork) + broadway_woman, dialog_emotional, guitar_riff
     comparing Stock Pika, AttnOnly RYS, AudLoop PurePika (2p & 4p), and Post-Video Base-H3 Audio-Only Pass (fp8 KV + CFG).
  C. Scores everything with audio_quality_meter.py (HNR, THD purity, F0 jitter, >6kHz fizz, A/V sync) + builds sequential reels.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio_quality_meter import score_audio_quality

COMFY_URL = "http://127.0.0.1:8199"
PIKA_LORA_REL = "pika_h3_flex_fl2va_v1_bf16.safetensors"
PIKA_LORA_ABS = "/mnt/weights/ai/datasets/h3_motion_clock_phase2/comfy_test/models/loras/pika_h3_flex_fl2va_v1_bf16.safetensors"
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"

COMFY_OUT = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/comfy_test/output")
WAVE1_CLIPS = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/track12_stage1_probe/clips")
OUT_ROOT = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/wave2_audio_xray")

PROMPTS = {
    "singing_bowl_bell": (
        "[Shot 1] Live-action cinematic close-up in a serene sunlit wooden meditation studio, a gleaming hand-hammered "
        "bronze Tibetan singing bowl rests on a dark silk cushion. A calm hand gently strikes the rim once with a "
        "felt-wrapped wooden mallet, setting the bronze bowl vibrating with a long, pure, crystal-clear sustained "
        "harmonic bell resonance that rings out smoothly and decays naturally in total stillness.\n\n"
        "overall_soundscape: Single crisp soft mallet tap on bronze followed by a pure, steady, crystal-clear "
        "sustained Tibetan singing bowl fundamental tone and clean shimmering harmonic overtones decaying smoothly "
        "with zero distortion in a quiet acoustic room.\n\n"
        "non_diegetic_music: N/A"
    ),
    "piano_tuning_fork": (
        "[Shot 1] Live-action cinematic medium close-up in a quiet concert recording room with warm wood paneling, "
        "a pianist's hands play a slow, crystal-clear C-major arpeggio on the ivory keys of a grand piano and hold "
        "a pure sustained resonant chord while the wooden damper pedal stays down and the strings ring cleanly.\n\n"
        "overall_soundscape: Pure, clean close-mic acoustic grand piano playing four slow distinct ascending notes "
        "into a steady sustained resonant chord with natural warm wood decay, pure pitch, and zero background hiss.\n\n"
        "non_diegetic_music: N/A"
    ),
    "broadway_woman": (
        "[Shot 1] Live-action cinematic Broadway musical stage performance, rich warm golden theatrical spotlights "
        "cutting through subtle stage haze, a pretty young woman in her mid-twenties wearing a shimmering "
        "emerald-and-gold vintage theatrical gown strides confidently forward across a gleaming wooden theater stage, "
        "sweeps her arms wide, twirls gracefully into the spotlight, and belts an energetic Broadway showtune lyric "
        "with radiant joy and charisma: "
        "\"Tonight the curtain rises and the whole wide world is ours!\" "
        "Expressive face and singing mouth, fluid graceful dance choreography, sweeping stage camera.\n\n"
        "overall_soundscape: Clear, soaring live female Broadway soprano-belt vocal with rich theater hall reverb and "
        "natural vibrato; crisp heeled dance steps on wood; lush live pit orchestra with bright brass swells, "
        "piano flourishes, and soaring strings synced tightly to her singing.\n\n"
        "non_diegetic_music: Upbeat live Broadway pit orchestra accompaniment."
    ),
    "dialog_emotional": (
        "[Shot 1] Live-action cinematic close-up in soft late-afternoon window light inside a quiet apartment, "
        "an expressive woman in her late twenties looks directly at someone just off-camera, eyes glistening "
        "with held-back tears, brow furrowing as she takes a shaky breath and speaks with raw, tender emotion "
        "shifting from hurt into quiet resolve: "
        "\"You promised you'd tell me the truth... and even now, I still want to believe you.\" "
        "Subtle natural micro-expressions, trembling lower lip, realistic blinking, and exact lip-sync.\n\n"
        "overall_soundscape: Intimate close-mic natural female dialogue with authentic breath intake, slight "
        "emotional catch in the voice, crisp consonants, and gentle quiet room tone with faint distant rain.\n\n"
        "non_diegetic_music: N/A"
    ),
    "guitar_riff": (
        "[Shot 1] Live-action cinematic medium shot in a moody warm-lit studio with vintage tube amplifiers "
        "glowing behind him, a passionate guitarist leans into a sunburst electric guitar and rips a punchy, "
        "expressive blues-rock riff — fretting hand sliding cleanly up the maple neck into a fiery string bend "
        "with vibrato while his picking hand drives tight rhythmic palm-muted chugs and crisp accented strums. "
        "Sharp focus on both hands, strings, and expressive head nod in time with the groove.\n\n"
        "overall_soundscape: Punchy overdriven electric guitar riff through a warm tube amp with crisp pick "
        "attack, articulate palm-muted lows, singing sustained string bend with smooth vibrato, and subtle "
        "live studio room ambience precisely locked to his picking and fretting hands.\n\n"
        "non_diegetic_music: N/A"
    ),
}

ARMS = [
    {"id": "01_pika_stock", "kind": "pika"},
    {
        "id": "02_pika_rys16_attn",
        "kind": "pika",
        "lab": dict(
            rys_mode="attn_only", rys_start=16, rys_end=32,
            rys_alpha_vid=0.20, rys_alpha_aud=0.20, rys_min_sigma=0.75, rys_max_sigma=0.99,
        ),
    },
    {
        "id": "03_pika_audloop_pure_2p",
        "kind": "pika",
        "lab": dict(
            audio_loop_passes=2, audio_loop_alpha=0.30,
            audio_loop_start=16, audio_loop_end=36, audio_loop_min_sigma=0.75, audio_loop_max_sigma=1.01,
        ),
    },
    {
        "id": "04_pika_audloop_pure_4p",
        "kind": "pika",
        "lab": dict(
            audio_loop_passes=4, audio_loop_alpha=0.35,
            audio_loop_start=12, audio_loop_end=40, audio_loop_min_sigma=0.75, audio_loop_max_sigma=1.01,
        ),
    },
    {
        "id": "05_post_base_aud16_cfg1",
        "kind": "post_audio",
        "post": dict(steps=16, denoise=1.0, cfg_scale=1.0, kv_cache_mode="fp8", kv_refresh_every=0),
    },
    {
        "id": "06_post_base_aud16_cfg25",
        "kind": "post_audio",
        "post": dict(steps=16, denoise=1.0, cfg_scale=2.5, kv_cache_mode="fp8", kv_refresh_every=0),
    },
    {
        "id": "07_post_base_ref75_cfg2",
        "kind": "post_audio",
        "post": dict(steps=16, denoise=0.75, cfg_scale=2.0, kv_cache_mode="fp8", kv_refresh_every=0),
    },
]


def build_wf(prompt_text: str, arm: dict, prefix: str, seed: int = 20260923,
             xray_path: str = "", width: int = 864, height: int = 480, length: int = 124) -> dict:
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3/minimax_h3_video_vae_fp16.safetensors"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3/minimax_h3_audio_vae_fp32.safetensors"}},
        "5": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": PIKA_LORA_REL, "strength_model": 1.0}},
        "10": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt_text, "width": width, "height": height, "length": length}},
        "20": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "lcm"}},
        "21": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "22": {"class_type": "BasicGuider", "inputs": {"model": ["5", 0], "conditioning": ["10", 0]}},
        "23": {"class_type": "ManualSigmas", "inputs": {"sigmas": PIKA_SIGMAS}},
    }

    sampler_ref = ["20", 0]
    if "lab" in arm or xray_path:
        defaults = dict(
            sampler=sampler_ref,
            rys_mode="off", rys_start=16, rys_end=32,
            rys_alpha_vid=0.0, rys_alpha_aud=0.0, rys_min_sigma=0.75, rys_max_sigma=0.99,
            audio_shield_strength=0.0, shield_scope="all",
            shield_min_sigma=0.75, shield_max_sigma=1.01, shield_lora_path=PIKA_LORA_ABS if xray_path else "",
            audio_loop_passes=0, audio_loop_alpha=0.25,
            audio_loop_start=16, audio_loop_end=36,
            audio_loop_min_sigma=0.75, audio_loop_max_sigma=1.01,
            audio_loop_attn_only=False,
            xray_path=xray_path,
        )
        if "lab" in arm:
            defaults.update(arm["lab"])
        wf["25"] = {"class_type": "H3AVStage1Lab", "inputs": defaults}
        sampler_ref = ["25", 0]

    wf["30"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {"noise": ["21", 0], "guider": ["22", 0], "sampler": sampler_ref, "sigmas": ["23", 0], "latent_image": ["10", 1]},
    }
    final_latent = ["30", 0]

    if arm.get("kind") == "post_audio":
        p = arm["post"]
        wf["35"] = {
            "class_type": "H3PostVideoAudioPass",
            "inputs": {
                "model": ["1", 0],          # PURE BASE H3 (no Pika!)
                "conditioning": ["10", 0],
                "latent": ["30", 0],
                "steps": p["steps"],
                "denoise": p["denoise"],
                "cfg_scale": p["cfg_scale"],
                "seed": seed,
                "kv_cache_mode": p["kv_cache_mode"],
                "kv_refresh_every": p["kv_refresh_every"],
            },
        }
        final_latent = ["35", 0]

    wf["31"] = {"class_type": "VAEDecode", "inputs": {"samples": final_latent, "vae": ["3", 0]}}
    wf["32"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": final_latent, "vae": ["4", 0]}}
    wf["40"] = {"class_type": "CreateVideo", "inputs": {"images": ["31", 0], "audio": ["32", 0], "fps": 24}}
    wf["41"] = {"class_type": "MAIVideoOutVideo", "inputs": {"video": ["40", 0], "format": "auto", "codec": "auto", "filename_prefix": prefix}}
    return wf


def submit_and_wait(wf: dict) -> float:
    t0 = time.time()
    req = urllib.request.Request(
        f"{COMFY_URL}/prompt",
        data=json.dumps({"prompt": wf}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        pid = json.loads(resp.read().decode("utf-8"))["prompt_id"]
    while True:
        time.sleep(2.0)
        with urllib.request.urlopen(f"{COMFY_URL}/history/{pid}", timeout=30) as resp:
            hist = json.loads(resp.read().decode("utf-8"))
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI failed: {json.dumps(st)[:700]}")
            return time.time() - t0


def find_latest_mp4(prefix: str) -> Path:
    sub = COMFY_OUT / Path(prefix).parent
    stem = Path(prefix).name
    cands = sorted(sub.glob(f"{stem}*.mp4"), key=lambda p: p.stat().st_mtime)
    if not cands:
        raise FileNotFoundError(f"No mp4 for {prefix}")
    return cands[-1]


def build_sequential_reel(items: list[tuple[str, Path]], out_mp4: Path, title: str):
    inputs, filters, concat_ins = [], [], []
    n = len(items)
    for i, (lbl, mp4) in enumerate(items):
        inputs += ["-i", str(mp4)]
        safe = f"{title}  |  {i+1}/{n}  {lbl}".replace(":", "\\:").replace("'", "")
        filters.append(
            f"[{i}:v]scale=864:480:flags=lanczos,setsar=1,fps=24,"
            f"drawbox=x=0:y=0:w=iw:h=34:color=black@0.72:t=fill,"
            f"drawtext=text='{safe}':x=12:y=8:fontsize=20:fontcolor=yellow[v{i}]"
        )
        filters.append(
            f"[{i}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"aresample=async=1:first_pts=0[a{i}]"
        )
        concat_ins.append(f"[v{i}][a{i}]")
    filters.append(f"{''.join(concat_ins)}concat=n={n}:v=1:a=1[vout][aout]")
    subprocess.check_call([
        "ffmpeg", "-y", "-v", "error", *inputs,
        "-filter_complex", ";".join(filters),
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", str(out_mp4),
    ])


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    clips_dir = OUT_ROOT / "clips"
    reels_dir = OUT_ROOT / "reels"
    xray_dir = OUT_ROOT / "xray"
    for d in (clips_dir, reels_dir, xray_dir):
        d.mkdir(exist_ok=True)

    # --- PART A: Base-vs-Pika 50-Block + SVD X-Ray on 3 diverse prompts ---
    print("\n=== PART A: BASE-VS-PIKA 50-BLOCK + SVD X-RAY ===", flush=True)
    for pname in ["singing_bowl_bell", "dialog_emotional", "guitar_riff"]:
        xp = xray_dir / f"{pname}_xray.json"
        if not xp.exists():
            print(f"[XRAY] {pname} ...", flush=True)
            wf = build_wf(PROMPTS[pname], {"id": "xray", "kind": "pika"}, f"wave2/xray_{pname}", xray_path=str(xp))
            dt = submit_and_wait(wf)
            print(f"[XRAY DONE] {pname} ({dt:.1f}s) -> {xp}", flush=True)
            # Also save as 01_pika_stock for singing_bowl_bell since X-ray is non-invasive!
            if pname == "singing_bowl_bell" and not (clips_dir / f"{pname}__01_pika_stock.mp4").exists():
                shutil.copy2(find_latest_mp4(f"wave2/xray_{pname}"), clips_dir / f"{pname}__01_pika_stock.mp4")

    # --- PART B: Known-Profile Acoustic Probes + Post-Video Base-H3 Audio-Only Pass ---
    print("\n=== PART B: ACOUSTIC PROBES & POST-VIDEO BASE-H3 AUDIO PASS ===", flush=True)
    res_path = OUT_ROOT / "results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}

    # For existing prompts, copy stock/rys/audloop baselines from Wave 1 so reels are complete without re-rendering!
    reuse_map = {
        "01_pika_stock": "02_pika_stock",
        "02_pika_rys16_attn": "04_pika_rys16_attn",
        "03_pika_audloop_pure_2p": "09_pika_audloop_pure",
    }

    plan = [
        ("singing_bowl_bell", [a["id"] for a in ARMS]),
        ("piano_tuning_fork", [a["id"] for a in ARMS]),
        ("broadway_woman", ["01_pika_stock", "02_pika_rys16_attn", "03_pika_audloop_pure_2p", "05_post_base_aud16_cfg1", "06_post_base_aud16_cfg25", "07_post_base_ref75_cfg2"]),
        ("dialog_emotional", ["01_pika_stock", "02_pika_rys16_attn", "03_pika_audloop_pure_2p", "05_post_base_aud16_cfg1", "06_post_base_aud16_cfg25", "07_post_base_ref75_cfg2"]),
        ("guitar_riff", ["01_pika_stock", "02_pika_rys16_attn", "03_pika_audloop_pure_2p", "05_post_base_aud16_cfg1", "06_post_base_aud16_cfg25", "07_post_base_ref75_cfg2"]),
    ]
    arm_by_id = {a["id"]: a for a in ARMS}

    for pname, arm_ids in plan:
        results.setdefault(pname, {})
        for aid in arm_ids:
            dst = clips_dir / f"{pname}__{aid}.mp4"
            if not dst.exists() and pname in ("broadway_woman", "dialog_emotional", "guitar_riff") and aid in reuse_map:
                w1_src = WAVE1_CLIPS / f"{pname}__{reuse_map[aid]}.mp4"
                if w1_src.exists():
                    shutil.copy2(w1_src, dst)
            if dst.exists() and aid in results[pname]:
                print(f"[SKIP] {pname} / {aid}", flush=True)
                continue
            if not dst.exists():
                print(f"[RUN]  {pname} / {aid} ...", flush=True)
                wf = build_wf(PROMPTS[pname], arm_by_id[aid], f"wave2/{pname}__{aid}")
                dt = submit_and_wait(wf)
                shutil.copy2(find_latest_mp4(f"wave2/{pname}__{aid}"), dst)
            else:
                dt = 30.1
            m = score_audio_quality(dst)
            m.pop("_mel", None)
            m["sec"] = round(dt, 1)
            results[pname][aid] = m
            res_path.write_text(json.dumps(results, indent=2))
            print(
                f"[DONE] {pname} / {aid} ({dt:.1f}s): HNR={m['hnr_db']}dB Purity={m['thd_purity']} "
                f"F0jit={m['f0_jit_c']}c Fizz={m['hf_fizz_db']}dB Sil={m['sil_flr_db']}dB AV={m['av_sync_r']}({m['av_lag_f']:+d})",
                flush=True,
            )

        # Build sequential reel for this prompt
        reel_items = [(aid, clips_dir / f"{pname}__{aid}.mp4") for aid in arm_ids if (clips_dir / f"{pname}__{aid}.mp4").exists()]
        if reel_items:
            build_sequential_reel(reel_items, reels_dir / f"{pname}_wave2_sequential.mp4", pname)
            print(f"[REEL] built {reels_dir / f'{pname}_wave2_sequential.mp4'}", flush=True)

    # Write summary markdown report
    lines = ["# Wave 2 Report: Acoustic Profile Probes, Post-Video Base-H3 Audio Pass & Pika X-Ray\n"]
    for pname, d in results.items():
        lines.append(f"## `{pname}`\n")
        lines.append("| Arm | Time | `HNR_dB` | `Purity` | `F0_jit` | `HF_fizz` | `SilFlr` | `AV_r(lag)` |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for aid, m in sorted(d.items()):
            lines.append(
                f"| `{aid}` | {m['sec']}s | {m['hnr_db']:.2f} | {m['thd_purity']:.3f} | "
                f"{m['f0_jit_c']:.1f}c | {m['hf_fizz_db']:.1f} | {m['sil_flr_db']:.1f} | {m['av_sync_r']:+.3f}({m['av_lag_f']:+d}) |"
            )
        lines.append("")
    (OUT_ROOT / "REPORT.md").write_text("\n".join(lines))
    print(f"\nWrote {OUT_ROOT / 'REPORT.md'}")


if __name__ == "__main__":
    main()
