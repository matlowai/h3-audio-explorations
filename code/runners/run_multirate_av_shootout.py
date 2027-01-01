#!/usr/bin/env python3
"""run_multirate_av_shootout.py — Dual-GPU Warm-Timed Multi-Rate (15x-25x Audio) Shootout!

Runs on either GPU 0 (:8199, dialog_cafe) or GPU 1 (:8200, guitar_studio), with a throwaway
warmup pass BEFORE each model family (2-step vs 4-step) so EVERY arm records true warm wall-clock
seconds (plus internal ComfyUI prompt execution time)!

Arms (all native 1280x704 x 124f, Seed 4242):
  W0_Warm_Raw_2st_Spark20      : Stock pi-H3 2-step + Spark 20% + DWD (true warm time!)
  W1_Warm_PostPass_2st_20st    : Video-First 2st Spark20 -> Base-H3 20st d=0.65 Post-Pass (true warm time!)
  M1_2st_MultiRate_15_15       : True Continuous Multi-Rate ODE (15 + 15 = 30 Base-H3 audio steps = 15x!)
  M2_2st_HeavyInterleaved_30_20: Heavy Interleaved (30st mid-loop + 20st d=0.65 polish = 50 audio steps = 25x!)
  M3_4st_MultiRate_8_8_8_12    : 4-Step Continuous Multi-Rate ODE (8+8+8+12 = 36 Base-H3 audio steps, 4x co-evolution!)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audio_meter_v2 as am2
import overnight_gpu0_audio_oracle as g0
import run_guitar_sync_lab as gsl

GPU_CFG = {
    0: {"uuid": "GPU-76f67850-c3e0-14bc-1f21-50d0ed90a589", "unit": "h3-overnight-gpu0", "port": 8199, "oom": 900},
    1: {"uuid": "GPU-7ae0d428-642f-b85c-6a03-1f43e4b0e0f6", "unit": "h3-overnight-gpu1", "port": 8200, "oom": 950},
}

COMFY_DIR = Path("/mnt/work/ai/apps/ComfyUI")
COMFY_PY = "/mnt/work/ai/venvs/comfyui-cu132/bin/python"
COMFY_TEST = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/comfy_test")
COMFY_OUT = COMFY_TEST / "output"
ROOT_BASE = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/overnight_v2/multirate_av_shootout")


def mem_avail_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return 0.0


def stop_comfy(unit: str):
    subprocess.run(["systemctl", "--user", "stop", f"{unit}.service"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["systemctl", "--user", "reset-failed", f"{unit}.service"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)


def start_comfy(gpu_id: int) -> str:
    cfg = GPU_CFG[gpu_id]
    unit, port, uuid, oom = cfg["unit"], cfg["port"], cfg["uuid"], cfg["oom"]
    url = f"http://127.0.0.1:{port}"
    stop_comfy(unit)
    avail = mem_avail_gb()
    print(f"[GPU{gpu_id}-MR] MemAvailable = {avail:.1f} GiB", flush=True)
    if avail < 14.0:
        raise RuntimeError(f"MemAvailable {avail:.1f} GiB < 14 GiB safety threshold!")
    cmd = [
        "systemd-run", "--user", f"--unit={unit}",
        "-p", "MemoryMax=18G", "-p", "MemorySwapMax=0",
        "-p", f"OOMScoreAdjust={oom}",
        f"--working-directory={COMFY_DIR}",
        "--setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID",
        f"--setenv=CUDA_VISIBLE_DEVICES={uuid}",
        COMFY_PY, str(COMFY_DIR / "main.py"),
        "--listen", "127.0.0.1", "--port", str(port),
        "--base-directory", str(COMFY_TEST),
        "--extra-model-paths-config", str(COMFY_TEST / "extra_model_paths.yaml"),
        "--highvram", "--disable-auto-launch",
    ]
    subprocess.run(cmd, check=True)
    t0 = time.time()
    while time.time() - t0 < 120:
        try:
            with urllib.request.urlopen(f"{url}/system_stats", timeout=2) as r:
                if r.status == 200:
                    print(f"[GPU{gpu_id}-MR] ComfyUI (:{port}) ready after {time.time() - t0:.0f}s", flush=True)
                    return url
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f"ComfyUI on :{port} failed to start")


def submit_and_wait(url: str, wf: dict, timeout_s: int = 600) -> tuple[float, float | None]:
    """Returns (wall_s, comfy_exec_s_from_history)."""
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{url}/prompt",
        data=json.dumps({"prompt": wf}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        pid = json.loads(r.read().decode())["prompt_id"]
    while time.perf_counter() - t0 < timeout_s:
        with urllib.request.urlopen(f"{url}/history/{pid}", timeout=10) as r:
            hist = json.loads(r.read().decode())
        if pid in hist:
            entry = hist[pid]
            st = entry.get("status", {})
            if st.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI error: {st}")
            if st.get("completed"):
                wall_s = time.perf_counter() - t0
                exec_s = None
                msgs = st.get("messages", [])
                t_start = t_end = None
                for mtype, mdata in msgs:
                    if mtype == "execution_start":
                        t_start = mdata.get("timestamp")
                    elif mtype == "execution_success":
                        t_end = mdata.get("timestamp")
                if t_start is not None and t_end is not None:
                    exec_s = (t_end - t_start) / 1000.0
                return wall_s, exec_s
        time.sleep(0.5)
    raise TimeoutError(f"Timeout waiting for {pid}")


def find_latest(prefix: str, ext: str) -> Path:
    parts = prefix.split("/")
    d = COMFY_OUT / "/".join(parts[:-1]) if len(parts) > 1 else COMFY_OUT
    stem = parts[-1]
    cands = sorted(d.glob(f"{stem}*.{ext}"), key=lambda p: p.stat().st_mtime)
    if not cands:
        raise FileNotFoundError(f"Missing {prefix}*.{ext} in {d}")
    return cands[-1]


def build_wf(prompt: str, arm: dict, seed: int, prefix: str) -> dict:
    n_st = int(arm["n_st"])
    ad = gsl.PIH3_2ST if n_st == 2 else gsl.PIH3_4ST
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": gsl.UNET_NAME, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": gsl.CLIP_NAME, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": gsl.V_VAE}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": gsl.A_VAE}},
        "5": {"class_type": "Load LakonLab Adapter", "inputs": {
            "model": ["1", 0], "adapter_name": ad, "adapter_strength": 1.0,
        }},
        "10": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
            "clip": ["2", 0], "vae": ["3", 0], "prompt": prompt,
            "width": gsl.WIDTH, "height": gsl.HEIGHT, "length": gsl.LENGTH,
        }},
        "18": {"class_type": "MiniMaxH3SparkAttentionSM120", "inputs": {
            "model": ["5", 0], "mode": "speed", "steps": n_st,
            "warmup_mode": "warmup_ratio", "warmup_ratio": 0.0, "warmup_steps": 0,
            "topk_mode": "topk_ratio", "topk_ratio": 0.20, "topk_blocks": 228,
            "dense_layers": 0, "min_tokens": 4096, "strict": False,
            "dense_backend": "inherit", "tail_granularity": "query",
            "reblock_layout": "q_reuse_k", "sparse_scope": "target-video",
            "producer_chunk": 16384, "chunk_path": "none",
        }},
        "21": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "22": {"class_type": "BasicGuider", "inputs": {"model": ["18", 0], "conditioning": ["10", 0]}},
        "23": {"class_type": "pi-Flow Scheduler", "inputs": {
            "model": ["18", 0], "steps": n_st, "min_raw_t": 0.0, "max_raw_t": 1.0, "final_step_size_scale": 0.5,
        }},
        "30": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["21", 0], "guider": ["22", 0], "sampler": ["20", 0],
            "sigmas": ["23", 0], "latent_image": ["10", 1],
        }},
        "31": {"class_type": "DWD Decode", "inputs": {"samples": ["30", 0]}},
        "40": {"class_type": "MAIAudioOut", "inputs": {"format": "flac", "audio": ["32", 0], "filename_prefix": f"{prefix}_lossless"}},
        "41": {"class_type": "CreateVideo", "inputs": {"images": ["31", 0], "audio": ["32", 0], "fps": 24}},
        "42": {"class_type": "MAIVideoOutVideo", "inputs": {"video": ["41", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}},
    }
    kind = arm["mode"]
    if kind == "raw":
        wf["20"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        wf["32"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["30", 0], "vae": ["4", 0]}}
    elif kind == "postpass":
        # Use distinct sampler node ID ("130") so W1 executes full warm 2-step video + Post-Pass (zero cache shortcut from W0!)
        wf["20"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        wf["130"] = wf.pop("30")
        wf["31"]["inputs"]["samples"] = ["130", 0]
        wf["35"] = {"class_type": "H3PostVideoAudioPass", "inputs": {
            "model": ["1", 0], "conditioning": ["10", 0], "latent": ["130", 0],
            "steps": 20, "denoise": 0.65, "cfg_scale": 1.0, "seed": int(seed),
            "kv_cache_mode": "fp8", "kv_refresh_every": 0,
        }}
        wf["32"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["35", 0], "vae": ["4", 0]}}
    elif kind == "multirate":
        wf["20"] = {"class_type": "H3MultiRateAudioSubstepSampler", "inputs": {
            "base_model": ["1", 0], "conditioning": ["10", 0],
            "audio_substeps": arm["substeps"],
        }}
        wf["32"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["30", 0], "vae": ["4", 0]}}
    elif kind == "interleaved":
        wf["20"] = {"class_type": "H3InterleavedAudioLeadSampler", "inputs": {
            "base_model": ["1", 0], "conditioning": ["10", 0],
            "pivot_schedule": arm["pivots"],
            "final_polish_steps": int(arm["polish_steps"]),
            "final_polish_denoise": float(arm["polish_denoise"]),
            "clean_pin_audio": False,
        }}
        wf["32"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["30", 0], "vae": ["4", 0]}}
    else:
        raise ValueError(kind)
    return wf


ARMS = [
    {"id": "W0_Warm_Raw_2st_Spark20", "n_st": 2, "mode": "raw",
     "label": "Warm Baseline: pi-H3 2-Step Spark20 Raw"},
    {"id": "W1_Warm_PostPass_2st_20st", "n_st": 2, "mode": "postpass",
     "label": "Warm Post-Pass: 2-Step Video -> Base-H3 20st d=0.65"},
    {"id": "M1_2st_MultiRate_15_15", "n_st": 2, "mode": "multirate", "substeps": "15,15",
     "label": "2-Step Multi-Rate ODE (15+15 = 30 Base Audio Steps, 15x!)"},
    {"id": "M2_2st_HeavyInterleaved_30_20", "n_st": 2, "mode": "interleaved", "pivots": "0:30:1.0", "polish_steps": 20, "polish_denoise": 0.65,
     "label": "2-Step Heavy Interleaved (30st Mid-Loop + 20st d=0.65 Polish, 25x!)"},
    {"id": "M3_4st_MultiRate_8_8_8_12", "n_st": 4, "mode": "multirate", "substeps": "8,8,8,12",
     "label": "4-Step Multi-Rate ODE (8+8+8+12 = 36 Base Audio Steps, 4x Co-Evolve!)"},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True, choices=[0, 1])
    ap.add_argument("--scene", type=str, required=True, choices=["dialog_cafe", "guitar_studio"])
    ap.add_argument("--only", type=str, default="", help="Comma-separated arm IDs to run (merges into existing JSON)")
    args = ap.parse_args()

    out_dir = ROOT_BASE / args.scene
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results_multirate.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    arms_to_run = [a for a in ARMS if not only_set or a["id"] in only_set]
    prompt = g0.PROMPTS[args.scene]
    unit = GPU_CFG[args.gpu]["unit"]

    url = start_comfy(args.gpu)
    try:
        with urllib.request.urlopen(f"{url}/object_info/H3MultiRateAudioSubstepSampler", timeout=5) as r:
            assert r.status == 200
        print(f"[GPU{args.gpu}-MR] H3MultiRateAudioSubstepSampler verified online for {args.scene}!", flush=True)

        if any(a["n_st"] == 2 for a in arms_to_run):
            print(f"[GPU{args.gpu}-MR] Running throwaway 2-step warmup (seed=4241)...", flush=True)
            w_dt, _ = submit_and_wait(url, build_wf(prompt, ARMS[0], 4241, f"mr_warm_g{args.gpu}/w2"))
            print(f"[GPU{args.gpu}-MR] 2-step warmup done in {w_dt:.1f}s (cold load excluded from all timed runs!)", flush=True)

        warmed_4st = False
        for arm in arms_to_run:
            aid = arm["id"]
            if arm["n_st"] == 4 and not warmed_4st:
                # Free 2-step adapter from VRAM before loading 4-step adapter
                req = urllib.request.Request(
                    f"{url}/free",
                    data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                urllib.request.urlopen(req, timeout=15).read()
                print(f"[GPU{args.gpu}-MR] Running throwaway 4-step adapter warmup (seed=4241)...", flush=True)
                w4_dt, _ = submit_and_wait(url, build_wf(prompt, {"n_st": 4, "mode": "multirate", "substeps": "0,0,0,0"}, 4241, f"mr_warm_g{args.gpu}/w4"))
                print(f"[GPU{args.gpu}-MR] 4-step warmup done in {w4_dt:.1f}s", flush=True)
                warmed_4st = True

            prefix = f"mr_{args.scene}/{aid}"
            print(f"[GPU{args.gpu}-MR RUN] {args.scene} / {aid} (WARM) ...", flush=True)
            wf = build_wf(prompt, arm, 4242, prefix)
            wall_s, exec_s = submit_and_wait(url, wf, timeout_s=600)
            mp4 = find_latest(prefix, "mp4")
            flac = find_latest(f"{prefix}_lossless", "flac")
            dst_mp4 = out_dir / f"{aid}.mp4"
            dst_flac = out_dir / f"{aid}.flac"
            shutil.copy2(mp4, dst_mp4)
            shutil.copy2(flac, dst_flac)

            am = am2.score_audio_v2(dst_flac, use_neural=True)
            sv = gsl.score_av_sync_and_video(dst_mp4, dst_flac)
            results[aid] = {
                "scene": args.scene,
                "label": arm["label"],
                "warm_wall_s": round(wall_s, 2),
                "warm_exec_s": round(exec_s, 2) if exec_s is not None else round(wall_s, 2),
                "ab_pq": am["ab_pq"],
                "ab_ce": am["ab_ce"],
                "f0_jit_cents": am["f0_jit_cents"],
                "praat_hnr_db": am["praat_hnr_db"],
                "comb_peak": am["comb_peak"],
                "stereo_corr_mid": am["stereo_corr_mid"],
                "mp4": str(dst_mp4),
                "flac": str(dst_flac),
                **sv,
            }
            res_path.write_text(json.dumps(results, indent=2))
            print(
                f"[GPU{args.gpu}-MR DONE] {args.scene}/{aid} WARM={results[aid]['warm_exec_s']:.1f}s (wall {wall_s:.1f}s): "
                f"PQ={am['ab_pq']:.2f} F0={am['f0_jit_cents']:.1f}c HNR={am['praat_hnr_db']:.1f}dB "
                f"Comb={am['comb_peak']:.2f} St={am['stereo_corr_mid']:.2f} "
                f"sharp={sv['v_sharp']:.0f} sync0={sv['av_sync_corr0']:+.3f} pk={sv['av_sync_peak_corr']:+.3f}@{sv['av_sync_peak_lag_f']:+d}f",
                flush=True,
            )
    finally:
        stop_comfy(unit)
        print(f"[GPU{args.gpu}-MR] {unit} cleanly stopped.", flush=True)


if __name__ == "__main__":
    main()
