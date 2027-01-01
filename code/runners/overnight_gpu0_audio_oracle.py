#!/usr/bin/env python3
"""overnight_gpu0_audio_oracle.py — Self-contained GPU 0 overnight audio + attention-sparsity oracle supervisor.

Manages its own isolated ComfyUI instance on GPU 0 (:8199, MemoryMax=18G, MemorySwapMax=0, --highvram).
Executes:
  Phase 1 (Gate 2): 10-rung Step & Attention-Sparsity Calibration Ladder at native 720p (1280x704 x 124f)
                    across 5 paired seeds x 4 content strata (dialogue, Broadway vocal, guitar, action SFX).
                    Captures raw pre-AAC lossless .flac straight from VAEDecodeAudio + .mp4 video.
                    Runs paired Wilcoxon & Spearman monotonicity audit to identify Gate-2 verified metrics.
  Phase 2         : SolAttnBlockProbe (per-block sparse-vs-dense error ranking) + Same-Latent Causal X-Ray.
  Phase 3         : Targeted Recovery Sweep (Spark fidelity/dense_layers, Sol dense_blocks & sink ablations,
                    pi-H3 1.5 2-step + Base-H3 Audio Oracle, Pika 6-step TempRYS + Audio-Only Taper)
                    scored strictly on Gate-2 verified metrics across 5 seeds!
  Phase 4         : Builds Blind Shuffled A/B Listening Pack + Sequential Comparison Reels + Master Report.
"""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audio_meter_v2 as am2

GPU_UUID = "GPU-76f67850-c3e0-14bc-1f21-50d0ed90a589"
UNIT = "h3-overnight-gpu0"
PORT = 8199
URL = f"http://127.0.0.1:{PORT}"
COMFY_DIR = Path("/mnt/work/ai/apps/ComfyUI")
COMFY_PY = "/mnt/work/ai/venvs/comfyui-cu132/bin/python"
COMFY_TEST = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/comfy_test")
COMFY_OUT = COMFY_TEST / "output"
ROOT = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/overnight_v2/gpu0_audio_oracle")

UNET_NAME = "minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors"
CLIP_NAME = "minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
V_VAE = "minimax_h3/minimax_h3_video_vae_fp16.safetensors"
A_VAE = "minimax_h3/minimax_h3_audio_vae_fp32.safetensors"
PIKA_LORA = "pika_h3_flex_fl2va_v1_bf16.safetensors"
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"
PIH3_2ST = "pi_h3/pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors"
PIH3_4ST = "pi_h3/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors"

WIDTH, HEIGHT, LENGTH = 1280, 704, 124
SEEDS = [20260923, 7771, 4242, 1337, 9001]

# Formatted in MiniMax-H3 official rich style so pi-H3 1.5 performs at its best!
PROMPTS = {
    "dialog_cafe": (
        "integrated_multimodal_description: [Shot 1] Live-action cinema, intimate medium close-up of a pretty "
        "young woman in her mid-20s sitting across a warm cafe table by a rain-streaked window at golden dusk, "
        "expressive eyes glistening as she leans forward and speaks with clear emotional intimacy: "
        "'I waited three years for you to tell me the truth, and you still cannot look me in the eyes.' "
        "Clean close-mic studio dialogue clarity, subtle soft rain pattering gently on glass outside, natural room acoustics."
    ),
    "broadway_vocal": (
        "integrated_multimodal_description: [Shot 1] Live-action theatrical cinema, medium close-up of a pretty "
        "young woman in her mid-20s in a sparkling emerald sequined gown center stage under a warm golden Broadway "
        "spotlight, expressive face and eyes illuminated as she sings a soaring melodic showtune chorus with rich "
        "clear soprano vibrato while a lush theater orchestra of strings and brass swells warmly beneath her voice."
    ),
    "guitar_studio": (
        "integrated_multimodal_description: [Shot 1] Live-action music video, crisp close-up of a guitarist's hands "
        "playing an expressive blues-rock electric guitar solo on a sunburst Stratocaster under moody amber studio lights, "
        "warm organic tube-amplifier crunch with clean articulate pick attack, sustained melodic bends, tight subtle bass "
        "and drums, high-fidelity studio stereo recording with zero crowd chatter."
    ),
    "action_blade_rain": (
        "integrated_multimodal_description: [Shot 1] Anime cinematic action, dynamic tracking shot of a stylish young "
        "cyber-kunoichi in a sleek dark bodysuit dashing across a rain-slicked neon Tokyo rooftop and unsheathing a "
        "glowing katana into a fast sweeping slash; crisp metallic blade ring, sharp cloth whoosh, splashing puddle "
        "footsteps, steady rainfall and deep distant thunder in wide stereo."
    ),
}

LADDER_ARMS = [
    {"id": "01_base_25st_dense", "label": "Base H3 25st Dense (Oracle)", "kind": "base25"},
    {"id": "02_base_25st_spark20", "label": "Base H3 25st + Spark 20%", "kind": "base25", "attn": ("spark", 0.20, "speed", 0)},
    {"id": "03_base_25st_spark10", "label": "Base H3 25st + Spark 10%", "kind": "base25", "attn": ("spark", 0.10, "speed", 0)},
    {"id": "04_base_25st_sol_t10", "label": "Base H3 25st + Sol tau=1.0 (~16%)", "kind": "base25", "attn": ("sol", 1.0, "exact_kv_and_rows", "")},
    {"id": "05_base_25st_sol_t15", "label": "Base H3 25st + Sol tau=1.5 (~8%)", "kind": "base25", "attn": ("sol", 1.5, "exact_kv_and_rows", "")},
    {"id": "06_pika_6st_dense", "label": "Pika 6st Dense", "kind": "pika6"},
    {"id": "07_pih3_15_4st_dense", "label": "pi-H3 1.5 4st DWD Dense", "kind": "pih3_4"},
    {"id": "08_pih3_15_2st_dense", "label": "pi-H3 1.5 2st DWD Dense", "kind": "pih3_2"},
    {"id": "09_pih3_15_2st_spark20", "label": "pi-H3 1.5 2st DWD + Spark 20%", "kind": "pih3_2", "attn": ("spark", 0.20, "speed", 0)},
    {"id": "10_pih3_15_2st_sol_t15", "label": "pi-H3 1.5 2st DWD + Sol tau=1.5", "kind": "pih3_2", "attn": ("sol", 1.5, "exact_kv_and_rows", "")},
]

RECOVERY_ARMS = [
    {"id": "11_base_25st_spark10_fid_d8", "label": "Base 25st Spark 10% Fidelity + Dense8", "kind": "base25", "attn": ("spark", 0.10, "fidelity", 8)},
    {"id": "12_base_25st_sol_t15_probe_db", "label": "Base 25st Sol tau=1.5 probe-dense 32,34-35,38-43", "kind": "base25", "attn": ("sol", 1.5, "exact_kv_and_rows", "32,34-35,38-43")},
    {"id": "13_base_25st_sol_t15_sink_off", "label": "Base 25st Sol tau=1.5 sink=off (ablation)", "kind": "base25", "attn": ("sol", 1.5, "off", "")},
    {"id": "14_pih3_2st_postbase20_d065", "label": "pi-H3 1.5 2st + Base Audio Oracle d=0.65", "kind": "pih3_2", "post_audio": dict(steps=20, denoise=0.65, cfg_scale=1.0)},
    {"id": "15_pih3_2st_postbase20_d100", "label": "pi-H3 1.5 2st + Base Audio Oracle d=1.00", "kind": "pih3_2", "post_audio": dict(steps=20, denoise=1.00, cfg_scale=1.0)},
    {"id": "16_pih3_2st_spark20_postbase", "label": "pi-H3 2st Spark20 + Base Audio Oracle d=0.65", "kind": "pih3_2", "attn": ("spark", 0.20, "speed", 0), "post_audio": dict(steps=20, denoise=0.65, cfg_scale=1.0)},
    {"id": "17_pika_6st_temprys_audtaper", "label": "Pika 6st TempRYS + Audio-Only LCM Taper", "kind": "pika6", "temprys_taper": True},
    {"id": "18_pika_6st_postbase20_d065", "label": "Pika 6st + Base Audio Oracle d=0.65", "kind": "pika6", "post_audio": dict(steps=20, denoise=0.65, cfg_scale=1.0)},
]


def mem_avail_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return 0.0


def stop_comfy():
    subprocess.run(["systemctl", "--user", "stop", UNIT], check=False, capture_output=True)
    subprocess.run(["systemctl", "--user", "reset-failed", UNIT], check=False, capture_output=True)


def start_comfy():
    stop_comfy()
    avail = mem_avail_gb()
    print(f"[GPU0] MemAvailable = {avail:.1f} GiB", flush=True)
    if avail < 14.0:
        raise RuntimeError(f"Aborting GPU 0 start: MemAvailable {avail:.1f} GiB < 14 GiB")
    user_dir = COMFY_TEST / "user_gpu0_v2"
    temp_dir = COMFY_TEST / "temp_gpu0_v2"
    user_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "systemd-run", "--user", "--unit", UNIT,
        "-p", "MemoryMax=18G", "-p", "MemorySwapMax=0", "-p", "OOMScoreAdjust=900",
        "-p", f"WorkingDirectory={COMFY_DIR}",
        "-E", f"CUDA_VISIBLE_DEVICES={GPU_UUID}",
        "-E", "CUDA_DEVICE_ORDER=PCI_BUS_ID",
        "-E", "HF_HUB_OFFLINE=1",
        "-E", "PYTHONDONTWRITEBYTECODE=1",
        COMFY_PY, "main.py",
        "--base-directory", str(COMFY_TEST),
        "--user-directory", str(user_dir),
        "--temp-directory", str(temp_dir),
        "--extra-model-paths-config", str(COMFY_TEST / "extra_model_paths.yaml"),
        "--port", str(PORT), "--listen", "127.0.0.1", "--disable-auto-launch", "--highvram",
    ]
    subprocess.check_call(cmd)
    for i in range(60):
        try:
            with urllib.request.urlopen(f"{URL}/object_info/Load%20LakonLab%20Adapter", timeout=3) as r:
                if r.status == 200:
                    print(f"[GPU0] ComfyUI (:{PORT}) ready after {i*2}s", flush=True)
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise RuntimeError(f"ComfyUI on :{PORT} did not become ready in 120s")


def ensure_comfy_alive():
    try:
        with urllib.request.urlopen(f"{URL}/system_stats", timeout=5) as r:
            if r.status == 200:
                return
    except Exception:
        pass
    print("[GPU0] ComfyUI unresponsive — restarting cleanly...", flush=True)
    start_comfy()


def find_latest_file(prefix: str, ext: str) -> Path:
    parts = prefix.split("/")
    base = COMFY_OUT / "/".join(parts[:-1]) if len(parts) > 1 else COMFY_OUT
    stem = parts[-1]
    cands = sorted(base.glob(f"{stem}*{ext}"), key=lambda p: p.stat().st_mtime)
    if not cands:
        raise FileNotFoundError(f"No {ext} for prefix {prefix} in {base}")
    return cands[-1]


def build_wf(prompt_text: str, seed: int, arm: dict, prefix: str, *, probe_sol: bool = False) -> dict:
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET_NAME, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": CLIP_NAME, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": V_VAE}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": A_VAE}},
        "10": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
            "clip": ["2", 0], "vae": ["3", 0], "prompt": prompt_text,
            "width": WIDTH, "height": HEIGHT, "length": LENGTH,
        }},
        "21": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
    }

    kind = arm["kind"]
    model_ref = ["1", 0]
    steps_for_attn = 25
    is_dwd = False

    if kind == "base25":
        wf["20"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        wf["23"] = {"class_type": "BasicScheduler", "inputs": {"model": model_ref, "scheduler": "simple", "steps": 25, "denoise": 1.0}}
        sampler_ref = ["20", 0]
        steps_for_attn = 25
    elif kind == "pika6":
        wf["5"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": model_ref, "lora_name": PIKA_LORA, "strength_model": 1.0}}
        model_ref = ["5", 0]
        wf["23"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": PIKA_SIGMAS}}
        if arm.get("temprys_taper"):
            wf["20"] = {"class_type": "H3HybridLCMEulerSampler", "inputs": {
                "switch_sigma": 0.0, "s_noise": 1.0, "s_noise_end": 0.4,
                "audio_only_euler": False, "audio_only_taper": True,
            }}
            wf["25"] = {"class_type": "H3AVStage1Lab", "inputs": {
                "sampler": ["20", 0],
                "rys_mode": "temporal_only", "rys_start": 16, "rys_end": 32,
                "rys_alpha_vid": 0.25, "rys_alpha_aud": 0.20, "rys_min_sigma": 0.75, "rys_max_sigma": 0.99,
                "audio_shield_strength": 0.0, "shield_scope": "all",
                "shield_min_sigma": 0.75, "shield_max_sigma": 1.01, "shield_lora_path": "",
                "audio_loop_passes": 0, "audio_loop_alpha": 0.25,
                "audio_loop_start": 16, "audio_loop_end": 36,
                "audio_loop_min_sigma": 0.75, "audio_loop_max_sigma": 1.01,
                "audio_loop_attn_only": False, "xray_path": "", "shield_start": 0, "shield_end": 50,
                "rys_gate_path": "", "gate_capture_path": "",
            }}
            sampler_ref = ["25", 0]
        else:
            wf["20"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "lcm"}}
            sampler_ref = ["20", 0]
        steps_for_attn = 6
    elif kind in ("pih3_2", "pih3_4"):
        n_st = 2 if kind == "pih3_2" else 4
        ad_name = PIH3_2ST if kind == "pih3_2" else PIH3_4ST
        wf["5"] = {"class_type": "Load LakonLab Adapter", "inputs": {"model": model_ref, "adapter_name": ad_name, "adapter_strength": 1.0}}
        model_ref = ["5", 0]
        wf["20"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
        wf["23"] = {"class_type": "pi-Flow Scheduler", "inputs": {
            "model": model_ref, "steps": n_st, "min_raw_t": 0.0, "max_raw_t": 1.0, "final_step_size_scale": 0.5,
        }}
        sampler_ref = ["20", 0]
        steps_for_attn = n_st
        is_dwd = True
    else:
        raise ValueError(f"Unknown kind {kind}")

    # Optional sparse attention patch (Spark-H3 SM120 or Kijai Triton Sol-Attn)
    attn = arm.get("attn")
    if attn is not None:
        if attn[0] == "spark":
            _, topk, mode, dl = attn
            wf["18"] = {"class_type": "MiniMaxH3SparkAttentionSM120", "inputs": {
                "model": model_ref, "mode": mode, "steps": steps_for_attn,
                "warmup_mode": "warmup_ratio", "warmup_ratio": 0.2 if mode == "fidelity" else 0.0,
                "warmup_steps": 0, "topk_mode": "topk_ratio", "topk_ratio": float(topk),
                "topk_blocks": 228, "dense_layers": int(dl), "min_tokens": 4096,
                "strict": False, "dense_backend": "inherit", "tail_granularity": "query",
                "reblock_layout": "q_reuse_k", "sparse_scope": "target-video",
                "producer_chunk": 16384, "chunk_path": "none",
            }}
            model_ref = ["18", 0]
        elif attn[0] == "sol":
            _, tau, sink_cond, dblocks = attn
            wf["18"] = {"class_type": "SolAttnPatch", "inputs": {
                "model": model_ref, "tau": float(tau),
                "start_percent": 0.0, "end_percent": 1.0, "min_tokens": 4096,
                "int8_qk": True, "sink_conditioning": sink_cond,
                "morton": True, "morton_curve": "2d_frame",
                "int8_pv": True, "verbose": False, "use_tma": False,
                "dense_blocks": dblocks,
            }}
            model_ref = ["18", 0]
            if probe_sol:
                wf["19"] = {"class_type": "SolAttnBlockProbe", "inputs": {"model": model_ref}}
                model_ref = ["19", 0]

    wf["22"] = {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": ["10", 0]}}
    wf["30"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["21", 0], "guider": ["22", 0], "sampler": sampler_ref,
        "sigmas": ["23", 0], "latent_image": ["10", 1],
    }}

    # Video decode uses DWD Decode for pi-H3 DWD (before any post-audio pass replaces the latent dict!)
    if is_dwd:
        wf["31"] = {"class_type": "DWD Decode", "inputs": {"samples": ["30", 0]}}
    else:
        wf["31"] = {"class_type": "VAEDecode", "inputs": {"samples": ["30", 0], "vae": ["3", 0]}}

    audio_latent_ref = ["30", 0]
    if arm.get("post_audio"):
        pa = arm["post_audio"]
        wf["35"] = {"class_type": "H3PostVideoAudioPass", "inputs": {
            "model": ["1", 0], "conditioning": ["10", 0], "latent": ["30", 0],
            "steps": pa["steps"], "denoise": pa["denoise"], "cfg_scale": pa["cfg_scale"],
            "seed": int(seed), "kv_cache_mode": "fp8", "kv_refresh_every": 0,
        }}
        audio_latent_ref = ["35", 0]

    wf["32"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": audio_latent_ref, "vae": ["4", 0]}}
    # Save RAW pre-AAC lossless FLAC directly from VAEDecodeAudio!
    wf["33"] = {"class_type": "MAIAudioOut", "inputs": {"format": "flac", "audio": ["32", 0], "filename_prefix": f"{prefix}_lossless"}}
    wf["40"] = {"class_type": "CreateVideo", "inputs": {"images": ["31", 0], "audio": ["32", 0], "fps": 24}}
    wf["41"] = {"class_type": "MAIVideoOutVideo", "inputs": {"video": ["40", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}}
    return wf


def submit_and_wait(wf: dict, timeout_s: int = 1200) -> float:
    ensure_comfy_alive()
    t0 = time.time()
    req = urllib.request.Request(
        f"{URL}/prompt",
        data=json.dumps({"prompt": wf}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        pid = json.loads(r.read())["prompt_id"]
    while True:
        with urllib.request.urlopen(f"{URL}/history/{pid}", timeout=30) as r:
            h = json.loads(r.read())
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI error: {st}")
            return time.time() - t0
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"Timeout waiting for {pid}")
        time.sleep(2.0)


def score_video_basic(mp4_path: Path) -> dict:
    cap = cv2.VideoCapture(str(mp4_path))
    grays, sharps = [], []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        grays.append(cv2.resize(g, (426, 234), interpolation=cv2.INTER_AREA))
        sharps.append(float(cv2.Laplacian(g.astype(np.float32), cv2.CV_32F).var()))
    cap.release()
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flows, dys = [], []
    for i in range(1, len(grays)):
        fl = dis.calc(grays[i - 1], grays[i], None)
        flows.append(float(np.hypot(fl[..., 0], fl[..., 1]).mean()))
        dys.append(float(np.median(fl[..., 1])))
    fa = np.array(flows, dtype=np.float32) if flows else np.zeros(1)
    da = np.array(dys, dtype=np.float32) if dys else np.zeros(1)
    return {
        "v_flow": round(float(fa.mean()), 3),
        "v_jerk": round(float(np.abs(np.diff(fa)).mean() / (fa.mean() + 1e-6)) if len(fa) > 1 else 0.0, 3),
        "v_dy_hf": round(float(np.abs(np.diff(da)).mean() * 0.5) if len(da) > 1 else 0.0, 4),
        "v_sharp": round(float(np.mean(sharps)) if sharps else 0.0, 1),
    }


def compute_ladder_stats(results: dict, arms: list[dict]) -> dict:
    """Gate 2 audit: paired Wilcoxon & Spearman rank correlation on Step & Sparsity ladders."""
    metrics = [
        ("ab_pq", "higher"), ("ab_ce", "higher"), ("praat_hnr_db", "higher"),
        ("harmonicity", "higher"), ("psr_db", "higher"), ("mod_4_16_ratio", "higher"),
        ("bw_rolloff95_hz", "higher"), ("stereo_corr_mid", "higher"),
        ("f0_jit_cents", "lower"), ("fizz_6_16k_db", "lower"),
        ("comb_peak", "lower"), ("click_spike_ratio", "lower"), ("v_jerk", "lower"),
    ]
    step_rungs = ["01_base_25st_dense", "06_pika_6st_dense", "07_pih3_15_4st_dense", "08_pih3_15_2st_dense"]
    spark_rungs = ["01_base_25st_dense", "02_base_25st_spark20", "03_base_25st_spark10"]
    sol_rungs = ["01_base_25st_dense", "04_base_25st_sol_t10", "05_base_25st_sol_t15"]

    pairs = [k for k in sorted(results.keys())]
    audit = {}
    for mk, direction in metrics:
        def _ladder_rho(rungs):
            xs, ys = [], []
            for rank_i, aid in enumerate(rungs):
                vals = [results[k][aid].get(mk) for k in pairs if aid in results[k] and results[k][aid].get(mk) is not None]
                if vals:
                    xs.append(rank_i)
                    ys.append(float(np.mean(vals)))
            if len(xs) < 3:
                return None, ys
            # Expected: rank_i increases (worse rung) -> higher-is-better metric decreases (rho < 0)
            rho, _ = spearmanr(xs, ys)
            signed_rho = -float(rho) if direction == "higher" else float(rho)
            return round(signed_rho, 3), [round(v, 3) for v in ys]

        def _paired_p(a1, a2):
            v1, v2 = [], []
            for k in pairs:
                if a1 in results[k] and a2 in results[k]:
                    x, y = results[k][a1].get(mk), results[k][a2].get(mk)
                    if x is not None and y is not None:
                        v1.append(x)
                        v2.append(y)
            if len(v1) < 5:
                return None, None
            diff = np.array(v1) - np.array(v2)
            mean_d = float(np.mean(diff))
            try:
                p = float(wilcoxon(diff).pvalue)
            except Exception:
                p = 1.0
            return round(mean_d, 4), round(p, 4)

        s_rho, s_means = _ladder_rho(step_rungs)
        sp_rho, sp_means = _ladder_rho(spark_rungs)
        so_rho, so_means = _ladder_rho(sol_rungs)
        d_25_vs_2, p_25_vs_2 = _paired_p("01_base_25st_dense", "08_pih3_15_2st_dense")
        d_25_vs_pika, p_25_vs_pika = _paired_p("01_base_25st_dense", "06_pika_6st_dense")
        d_d_vs_sp10, p_d_vs_sp10 = _paired_p("01_base_25st_dense", "03_base_25st_spark10")

        passed_step = (s_rho is not None and s_rho >= 0.8 and p_25_vs_2 is not None and p_25_vs_2 < 0.05)
        audit[mk] = {
            "dir": direction,
            "step_rho": s_rho, "step_means": s_means,
            "spark_rho": sp_rho, "spark_means": sp_means,
            "sol_rho": so_rho, "sol_means": so_means,
            "delta_25_vs_2st": d_25_vs_2, "p_25_vs_2st": p_25_vs_2,
            "delta_25_vs_pika": d_25_vs_pika, "p_25_vs_pika": p_25_vs_pika,
            "delta_dense_vs_spark10": d_d_vs_sp10, "p_dense_vs_spark10": p_d_vs_sp10,
            "gate2_step_pass": passed_step,
        }
    return audit


def write_report(results: dict, all_arms: list[dict], audit: dict):
    lines = ["# Overnight GPU 0: Calibrated Audio + Sparsity Ladder & Oracle Recovery Report (Native 720p, Pre-AAC Lossless FLAC)\n"]
    lines.append("## Gate 2 Calibration Audit (Which Metrics Actually Separate `Base 25st > Pika 6st > pi-H3 4st > pi-H3 2st` & `Dense > Spark/Sol`?)\n")
    lines.append("| Metric | Dir | Step ρ | `25st → Pika → 4st → 2st` Means | Δ(25st−2st) | Wilcoxon p | Spark ρ | Sol ρ | Gate 2 Pass? |")
    lines.append("| :--- | :---: | ---: | :--- | ---: | ---: | ---: | ---: | :---: |")
    for mk, a in audit.items():
        tag = "**PASS**" if a["gate2_step_pass"] else "noisy/fail"
        lines.append(
            f"| `{mk}` | {a['dir']} | {a['step_rho']} | `{a['step_means']}` | {a['delta_25_vs_2st']} | "
            f"{a['p_25_vs_2st']} | {a['spark_rho']} | {a['sol_rho']} | {tag} |"
        )
    lines.append("")

    lines.append("## Full Leaderboard Across All Completed Prompt×Seed Pairs\n")
    lines.append("| Arm | N | Time | `AB_PQ` | `AB_CE` | `PraatHNR` | `Harm` | `PSR` | `Mod4-16` | `CombPk` | `StCorrM` | `Fizz` | `BW95_Hz` | `v_jerk` |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    keys = sorted(results.keys())
    for arm in all_arms:
        aid = arm["id"]
        rows = [results[k][aid] for k in keys if aid in results[k]]
        if not rows:
            continue
        def _m(f):
            vs = [r[f] for r in rows if r.get(f) is not None]
            return float(np.mean(vs)) if vs else 0.0
        lines.append(
            f"| `{aid}` | {len(rows)} | {_m('elapsed_s'):.1f}s | {_m('ab_pq'):.3f} | {_m('ab_ce'):.3f} | "
            f"{_m('praat_hnr_db'):.2f} | {_m('harmonicity'):.3f} | {_m('psr_db'):.1f} | {_m('mod_4_16_ratio'):.3f} | "
            f"{_m('comb_peak'):.2f} | {_m('stereo_corr_mid'):.3f} | {_m('fizz_6_16k_db'):.1f} | "
            f"{_m('bw_rolloff95_hz'):.0f} | {_m('v_jerk'):.3f} |"
        )
    lines.append("")
    (ROOT / "OVERNIGHT_AUDIO_ORACLE_REPORT.md").write_text("\n".join(lines))


def build_blind_ab_pack(clips_dir: Path, flac_dir: Path, blind_dir: Path):
    """Build a randomized blind A/B/C/D listening pack + hidden ANSWER_KEY.json for Dylan's ears."""
    blind_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261203)
    cands = [
        "01_base_25st_dense", "06_pika_6st_dense", "08_pih3_15_2st_dense",
        "09_pih3_15_2st_spark20", "14_pih3_2st_postbase20_d065", "17_pika_6st_temprys_audtaper",
    ]
    key = {}
    for pk in PROMPTS:
        avail = [(a, clips_dir / f"{pk}__s20260923__{a}.mp4", flac_dir / f"{pk}__s20260923__{a}.flac")
                 for a in cands if (clips_dir / f"{pk}__s20260923__{a}.mp4").exists()]
        if len(avail) < 3:
            continue
        rng.shuffle(avail)
        labels = [chr(ord("A") + i) for i in range(len(avail))]
        key[pk] = {}
        reel_in, flt, cat = [], [], []
        for i, (lbl, (aid, mp4, flac)) in enumerate(zip(labels, avail)):
            key[pk][lbl] = aid
            shutil.copy2(mp4, blind_dir / f"{pk}__BLIND_{lbl}.mp4")
            if flac.exists():
                shutil.copy2(flac, blind_dir / f"{pk}__BLIND_{lbl}.flac")
            reel_in += ["-i", str(mp4)]
            flt.append(
                f"[{i}:v]scale=1280:704:flags=lanczos,setsar=1,fps=24,"
                f"drawbox=x=0:y=0:w=iw:h=44:color=black@0.75:t=fill,"
                f"drawtext=text='BLIND TEST {pk}  |  CLIP {lbl}':x=18:y=11:fontsize=26:fontcolor=yellow[v{i}]"
            )
            flt.append(f"[{i}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,aresample=async=1:first_pts=0[a{i}]")
            cat.append(f"[v{i}][a{i}]")
        flt.append(f"{''.join(cat)}concat=n={len(avail)}:v=1:a=1[vo][ao]")
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", *reel_in,
            "-filter_complex", ";".join(flt), "-map", "[vo]", "-map", "[ao]",
            "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "256k", str(blind_dir / f"{pk}_BLIND_SEQUENTIAL_REEL.mp4"),
        ], check=False)
    (blind_dir / "ANSWER_KEY.json").write_text(json.dumps(key, indent=2))


def main():
    clips_dir = ROOT / "clips"
    flac_dir = ROOT / "lossless_flac"
    blind_dir = ROOT / "blind_ab_pack"
    for d in (clips_dir, flac_dir, blind_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Gate 1 must pass before burning a single GPU second!
    if not am2.run_gate1_synthetic_sanity(use_neural=True):
        raise SystemExit("ABORT: audio_meter_v2 failed Gate 1 synthetic sanity!")

    res_path = ROOT / "results_gpu0_oracle.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}
    all_arms = LADDER_ARMS + RECOVERY_ARMS

    start_comfy()
    try:
        # Phase 1 (Gate 2 Ladder) -> Phase 2 (SolAttnBlockProbe) -> Phase 3 (Targeted Recovery)
        # Finish the 2-seed ladder (2 clips left), immediately run Recovery arms on seeds 1-2
        # and build the Blind A/B Pack, then extend both Ladder & Recovery to seeds 3-5!
        schedule_fast = (
            [(s, pk, arm) for s in SEEDS[:2] for pk in PROMPTS for arm in LADDER_ARMS]
            + [(s, pk, arm) for s in SEEDS[:2] for pk in PROMPTS for arm in RECOVERY_ARMS]
        )
        schedule_ext = (
            [(s, pk, arm) for s in SEEDS[2:] for pk in PROMPTS for arm in LADDER_ARMS]
            + [(s, pk, arm) for s in SEEDS[2:] for pk in PROMPTS for arm in RECOVERY_ARMS]
        )
        schedule = schedule_fast + [("__BUILD_BLIND__", None, None)] + schedule_ext

        # Quick SolAttnBlockProbe on 1 prompt to log exact per-block sensitivity into journalctl
        probe_done = ROOT / "sol_probe_done.txt"
        if not probe_done.exists():
            try:
                print("[GPU0] Running SolAttnBlockProbe diagnostic on dialog_cafe...", flush=True)
                wf_p = build_wf(PROMPTS["dialog_cafe"], 20260923, LADDER_ARMS[4], "g0_sol_probe", probe_sol=True)
                submit_and_wait(wf_p, timeout_s=1500)
                jout = subprocess.check_output(
                    ["journalctl", "--user", "-u", UNIT, "-n", "120", "--no-pager"], text=True, errors="replace"
                )
                probe_done.write_text(jout)
                print("[GPU0] SolAttnBlockProbe logged -> sol_probe_done.txt", flush=True)
            except Exception as e:
                print(f"[GPU0][WARN] SolAttnBlockProbe failed (non-fatal): {e}", flush=True)

        for seed, pk, arm in schedule:
            if seed == "__BUILD_BLIND__":
                build_blind_ab_pack(clips_dir, flac_dir, blind_dir)
                print(f"[GPU0] Interim Blind A/B Pack built -> {blind_dir}", flush=True)
                continue
            key = f"{pk}__s{seed}"
            aid = arm["id"]
            results.setdefault(key, {})
            dst_mp4 = clips_dir / f"{key}__{aid}.mp4"
            dst_flac = flac_dir / f"{key}__{aid}.flac"
            if aid in results[key] and dst_flac.exists():
                continue

            prefix = f"g0_v2/{key}_{aid}"
            print(f"[GPU0 RUN] {key} / {aid} ...", flush=True)
            try:
                wf = build_wf(PROMPTS[pk], seed, arm, prefix)
                elapsed = submit_and_wait(wf, timeout_s=1200)
                src_mp4 = find_latest_file(prefix, ".mp4")
                src_flac = find_latest_file(f"{prefix}_lossless", ".flac")
                shutil.copy2(src_mp4, dst_mp4)
                shutil.copy2(src_flac, dst_flac)

                # Score RAW PRE-AAC LOSSLESS FLAC!
                asc = am2.score_audio_v2(dst_flac, use_neural=True)
                vsc = score_video_basic(dst_mp4)
                rec = {**asc, **vsc, "elapsed_s": round(elapsed, 1), "mp4": str(dst_mp4), "flac": str(dst_flac)}
                results[key][aid] = rec
                res_path.write_text(json.dumps(results, indent=2))
                audit = compute_ladder_stats(results, all_arms)
                (ROOT / "gate2_audit.json").write_text(json.dumps(audit, indent=2))
                write_report(results, all_arms, audit)
                print(
                    f"[GPU0 DONE] {key}/{aid} ({elapsed:.1f}s): AB_PQ={rec.get('ab_pq')} "
                    f"HNR={rec['praat_hnr_db']}dB Harm={rec['harmonicity']} PSR={rec['psr_db']} "
                    f"Mod={rec['mod_4_16_ratio']} Comb={rec['comb_peak']} StM={rec['stereo_corr_mid']} "
                    f"v_jerk={rec['v_jerk']}",
                    flush=True,
                )
            except Exception as e:
                print(f"[GPU0 ERR] {key}/{aid}: {e}", flush=True)
                results[key][f"{aid}__ERR"] = str(e)
                res_path.write_text(json.dumps(results, indent=2))
                ensure_comfy_alive()

        # Phase 4: Build Blind A/B Listening Pack!
        build_blind_ab_pack(clips_dir, flac_dir, blind_dir)
        print(f"[GPU0] ALL OVERNIGHT PHASES COMPLETE -> {ROOT / 'OVERNIGHT_AUDIO_ORACLE_REPORT.md'}", flush=True)
    finally:
        stop_comfy()


if __name__ == "__main__":
    main()
