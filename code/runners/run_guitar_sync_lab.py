#!/usr/bin/env python3
"""run_guitar_sync_lab.py — GPU 1 Prototype Lab for Bidirectional A<->V Sync at Fast Speeds.

Compares 4 new Audio-First / Low-Res-Base-Joint-AV -> 720p Refine hybrids against:
  - Gold Ref: Base 25st Dense (471s, from GPU 0)
  - Prev Fast Winner: pi-H3 2st Spark20 + Post-Video Base Audio Oracle (64s, ADR-style sync)

Tests on guitar_studio__s4242 (native 1280x704 x 124f), strictly isolated on GPU 1 (:8200,
MemoryMax=18G, MemorySwapMax=0, OOMScoreAdjust=950, --highvram), auto-stops on exit.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audio_meter_v2 as am2

GPU_UUID = "GPU-7ae0d428-642f-b85c-6a03-1f43e4b0e0f6"
UNIT = "h3-overnight-gpu1"
PORT = 8200
URL = f"http://127.0.0.1:{PORT}"
COMFY_DIR = Path("/mnt/work/ai/apps/ComfyUI")
COMFY_PY = "/mnt/work/ai/venvs/comfyui-cu132/bin/python"
COMFY_TEST = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/comfy_test")
COMFY_OUT = COMFY_TEST / "output"
ROOT = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/overnight_v2/guitar_av_sync_lab")

UNET_NAME = "minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors"
CLIP_NAME = "minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
V_VAE = "minimax_h3/minimax_h3_video_vae_fp16.safetensors"
A_VAE = "minimax_h3/minimax_h3_audio_vae_fp32.safetensors"
PIH3_2ST = "pi_h3/pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors"
PIH3_4ST = "pi_h3/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors"

SEED = 4242
WIDTH, HEIGHT, LENGTH = 1280, 704, 124
DRAFT_W, DRAFT_H = 512, 288
PROMPT = (
    "integrated_multimodal_description: [Shot 1] Live-action music video, crisp close-up of a guitarist's hands "
    "playing an expressive blues-rock electric guitar solo on a sunburst Stratocaster under moody amber studio lights, "
    "warm organic tube-amplifier crunch with clean articulate pick attack, sustained melodic bends, tight subtle bass "
    "and drums, high-fidelity studio stereo recording with zero crowd chatter."
)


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
    print(f"[GPU1-SYNC] MemAvailable = {avail:.1f} GiB", flush=True)
    if avail < 12.0:
        raise RuntimeError(f"Aborting GPU 1 start: MemAvailable {avail:.1f} GiB < 12 GiB")
    user_dir = COMFY_TEST / "user_gpu1_v2"
    temp_dir = COMFY_TEST / "temp_gpu1_v2"
    user_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "systemd-run", "--user", "--unit", UNIT,
        "-p", "MemoryMax=18G", "-p", "MemorySwapMax=0", "-p", "OOMScoreAdjust=950",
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
            with urllib.request.urlopen(f"{URL}/object_info/H3V2VInit", timeout=3) as r:
                if r.status == 200:
                    print(f"[GPU1-SYNC] ComfyUI (:{PORT}) ready after {i*2}s", flush=True)
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise RuntimeError(f"ComfyUI on :{PORT} did not become ready in 120s")


def submit_and_wait(wf: dict, timeout_s: int = 900) -> float:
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


def find_latest(prefix: str, ext: str) -> Path:
    parts = prefix.split("/")
    base = COMFY_OUT / "/".join(parts[:-1]) if len(parts) > 1 else COMFY_OUT
    stem = parts[-1]
    cands = sorted(base.glob(f"{stem}*.{ext}"), key=lambda p: p.stat().st_mtime)
    if not cands:
        raise FileNotFoundError(f"No .{ext} for prefix {prefix} in {base}")
    return cands[-1]


def build_base_loaders_and_draft(wf: dict):
    """Nodes 1..15: Base H3 loaders + 512x288 20-step Base-H3 Joint AV Draft (cached across arms by ComfyUI!)."""
    wf["1"] = {"class_type": "UNETLoader", "inputs": {"unet_name": UNET_NAME, "weight_dtype": "default"}}
    wf["2"] = {"class_type": "CLIPLoader", "inputs": {"clip_name": CLIP_NAME, "type": "minimax", "device": "default"}}
    wf["3"] = {"class_type": "VAELoader", "inputs": {"vae_name": V_VAE}}
    wf["4"] = {"class_type": "VAELoader", "inputs": {"vae_name": A_VAE}}
    wf["10"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
        "clip": ["2", 0], "vae": ["3", 0], "prompt": PROMPT,
        "width": DRAFT_W, "height": DRAFT_H, "length": LENGTH,
    }}
    wf["11"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
    wf["12"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": SEED}}
    wf["13"] = {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["10", 0]}}
    wf["14"] = {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": 20, "denoise": 1.0}}
    wf["15"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["12", 0], "guider": ["13", 0], "sampler": ["11", 0],
        "sigmas": ["14", 0], "latent_image": ["10", 1],
    }}
    wf["16"] = {"class_type": "VAEDecode", "inputs": {"samples": ["15", 0], "vae": ["3", 0]}}
    wf["17"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["15", 0], "vae": ["4", 0]}}
    # Re-encode pure Base-20 audio cleanly into plain audio latent dict for H3V2VInit!
    wf["18"] = {"class_type": "VAEEncodeAudio", "inputs": {"audio": ["17", 0], "vae": ["4", 0]}}


def build_arm_wf(arm: dict, prefix: str) -> dict:
    wf = {}
    build_base_loaders_and_draft(wf)

    if arm["mode"] == "draft_only":
        wf["40"] = {"class_type": "MAIAudioOut", "inputs": {"format": "flac", "audio": ["17", 0], "filename_prefix": f"{prefix}_lossless"}}
        wf["41"] = {"class_type": "CreateVideo", "inputs": {"images": ["16", 0], "audio": ["17", 0], "fps": 24}}
        wf["42"] = {"class_type": "MAIVideoOutVideo", "inputs": {"video": ["41", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}}
        return wf

    # Target 720p conditioning (same prompt, 1280x704x124)
    wf["20"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
        "clip": ["2", 0], "vae": ["3", 0], "prompt": PROMPT,
        "width": WIDTH, "height": HEIGHT, "length": LENGTH,
    }}

    if arm["mode"] == "a2v_from_noise":
        # Pure Audio-First A2V: empty 720p video latent + pinned Base-20 audio (audio_strength=0.0)!
        wf["24"] = {"class_type": "H3V2VInit", "inputs": {
            "samples": ["20", 1],
            "length": LENGTH,
            "audio_latent": ["18", 0],
            "audio_mode": "pin the original outright (0.0)",
            "audio_strength": 0.0,
        }}
    else:
        # Low-Res Base-20 Joint-AV Draft -> Lanczos 720p -> VAEEncode -> H3V2VInit with pinned Base-20 audio!
        wf["21"] = {"class_type": "ImageScale", "inputs": {
            "image": ["16", 0], "upscale_method": "lanczos",
            "width": WIDTH, "height": HEIGHT, "crop": "disabled",
        }}
        wf["22"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["21", 0], "vae": ["3", 0]}}
        wf["24"] = {"class_type": "H3V2VInit", "inputs": {
            "samples": ["22", 0],
            "length": LENGTH,
            "audio_latent": ["18", 0],
            "audio_mode": "pin the original outright (0.0)",
            "audio_strength": 0.0,
        }}

    model_ref = ["1", 0]
    is_dwd = False
    if arm["refine_kind"] in ("pih3_2", "pih3_4"):
        ad = PIH3_2ST if arm["refine_kind"] == "pih3_2" else PIH3_4ST
        wf["25"] = {"class_type": "Load LakonLab Adapter", "inputs": {
            "model": model_ref, "adapter_name": ad, "adapter_strength": 1.0,
        }}
        model_ref = ["25", 0]
        is_dwd = True

    # Spark-H3 SM120 top-k 20% for 720p pass speed
    wf["26"] = {"class_type": "MiniMaxH3SparkAttentionSM120", "inputs": {
        "model": model_ref,
        "mode": arm.get("spark_mode", "speed"),
        "steps": int(arm["steps"]),
        "warmup_mode": "warmup_ratio",
        "warmup_ratio": 0.2 if arm.get("spark_mode") == "fidelity" else 0.0,
        "warmup_steps": 0,
        "topk_mode": "topk_ratio",
        "topk_ratio": 0.20,
        "topk_blocks": 228,
        "dense_layers": 0,
        "min_tokens": 4096,
        "strict": False,
        "dense_backend": "inherit",
        "tail_granularity": "query",
        "reblock_layout": "q_reuse_k",
        "sparse_scope": "target-video",
        "producer_chunk": 16384,
        "chunk_path": "none",
    }}
    model_ref = ["26", 0]

    wf["27"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": SEED + 7}}
    wf["28"] = {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": ["20", 0]}}

    if is_dwd:
        wf["29"] = {"class_type": "pi-Flow Scheduler", "inputs": {
            "model": model_ref,
            "steps": int(arm["steps"]),
            "min_raw_t": 0.0,
            "max_raw_t": float(arm["denoise"]),
            "final_step_size_scale": 0.5,
        }}
    else:
        wf["29"] = {"class_type": "BasicScheduler", "inputs": {
            "model": model_ref, "scheduler": "simple",
            "steps": int(arm["steps"]), "denoise": float(arm["denoise"]),
        }}

    wf["30"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["27", 0], "guider": ["28", 0], "sampler": ["11", 0],
        "sigmas": ["29", 0], "latent_image": ["24", 0],
    }}

    if is_dwd:
        wf["31"] = {"class_type": "DWD Decode", "inputs": {"samples": ["30", 0]}}
    else:
        wf["31"] = {"class_type": "VAEDecode", "inputs": {"samples": ["30", 0], "vae": ["3", 0]}}

    # Use Pass 1's pure Base-20 lossless audio directly (zero VAE round-trip degradation)!
    wf["40"] = {"class_type": "MAIAudioOut", "inputs": {"format": "flac", "audio": ["17", 0], "filename_prefix": f"{prefix}_lossless"}}
    wf["41"] = {"class_type": "CreateVideo", "inputs": {"images": ["31", 0], "audio": ["17", 0], "fps": 24}}
    wf["42"] = {"class_type": "MAIVideoOutVideo", "inputs": {"video": ["41", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}}
    return wf


def score_av_sync_and_video(mp4_path: Path, flac_path: Path) -> dict:
    """Measure video sharpness/motion AND quantitative A/V onset cross-correlation (pick attack vs hand motion)."""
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
    flows = []
    for i in range(1, len(grays)):
        fl = dis.calc(grays[i - 1], grays[i], None)
        # Focus on active motion (top 15% moving pixels = picking & fretting hands!)
        mag = np.hypot(fl[..., 0], fl[..., 1])
        flows.append(float(np.percentile(mag, 90)))
    fa = np.array(flows, dtype=np.float32)
    # Visual onset envelope = positive acceleration (sudden hand/pick strikes)
    v_env = np.maximum(0.0, np.diff(fa, prepend=fa[0]))

    # Audio spectral-flux onset envelope resampled to 24 fps
    wav, sr = sf.read(str(flac_path), always_2d=True)
    mono = wav.mean(axis=1).astype(np.float32)
    hop = max(1, int(round(sr / 24.0)))
    a_env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop)
    n = min(len(v_env), len(a_env))
    v_n = v_env[:n] - v_env[:n].mean()
    a_n = a_env[:n] - a_env[:n].mean()
    v_norm = float(np.linalg.norm(v_n) + 1e-8)
    a_norm = float(np.linalg.norm(a_n) + 1e-8)

    # Cross-correlate across lags -6..+6 frames (±250ms)
    best_lag, best_corr, zero_corr = 0, -1.0, 0.0
    for lag in range(-6, 7):
        if lag < 0:
            vv, aa = v_n[-lag:], a_n[:n + lag]
        elif lag > 0:
            vv, aa = v_n[:n - lag], a_n[lag:]
        else:
            vv, aa = v_n, a_n
        c = float(np.dot(vv, aa) / ((np.linalg.norm(vv) * np.linalg.norm(aa)) + 1e-8))
        if lag == 0:
            zero_corr = c
        if c > best_corr:
            best_corr = c
            best_lag = lag

    return {
        "v_sharp": round(float(np.mean(sharps)), 1),
        "v_flow_p90": round(float(fa.mean()), 3),
        "v_jerk": round(float(np.abs(np.diff(fa)).mean() / (fa.mean() + 1e-6)), 3),
        "av_sync_corr0": round(zero_corr, 3),
        "av_sync_peak_corr": round(best_corr, 3),
        "av_sync_peak_lag_f": int(best_lag),
    }


ARMS = [
    {"id": "01_Draft_Base20_512x288", "mode": "draft_only", "label": "Pass-1 Draft: Base 20st Joint AV (512x288)"},
    {"id": "02_Draft512_to_piH3_2st_Spark20_d075", "mode": "draft_refine", "refine_kind": "pih3_2", "steps": 2, "denoise": 0.75, "spark_mode": "speed", "label": "Draft 512 + pi-H3 2st Spark20 (d=0.75, PinAud)"},
    {"id": "03_Draft512_to_piH3_4st_Spark20_d070", "mode": "draft_refine", "refine_kind": "pih3_4", "steps": 4, "denoise": 0.70, "spark_mode": "speed", "label": "Draft 512 + pi-H3 4st Spark20 (d=0.70, PinAud)"},
    {"id": "04_Draft512_to_Base8st_Spark20_d065", "mode": "draft_refine", "refine_kind": "base", "steps": 8, "denoise": 0.65, "spark_mode": "fidelity", "label": "Draft 512 + Pure Base 8st Spark20 (d=0.65, PinAud)"},
    {"id": "05_AudioFirst_A2V_piH3_4st_Spark20_d100", "mode": "a2v_from_noise", "refine_kind": "pih3_4", "steps": 4, "denoise": 1.00, "spark_mode": "speed", "label": "Audio-First Pure A2V: pi-H3 4st Spark20 (d=1.0, PinAud)"},
]


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    res_path = ROOT / "results_guitar_sync.json"
    results = {}

    # Also score the 2 reference clips already on disk from GPU 0 (s4242) with the exact same A/V sync meter!
    g0 = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/overnight_v2/gpu0_audio_oracle")
    g0_res = json.loads((g0 / "results_gpu0_oracle.json").read_text())["guitar_studio__s4242"]
    for ref_id, nice in [
        ("01_base_25st_dense", "REF: Base 25st Dense (471s)"),
        ("08_pih3_15_2st_dense", "REF: pi-H3 2st Raw (48s)"),
        ("16_pih3_2st_spark20_postbase", "REF: Video-First 2st Spark20 + BaseAudio (64s)"),
    ]:
        r = g0_res[ref_id]
        sv = score_av_sync_and_video(Path(r["mp4"]), Path(r["flac"]))
        results[ref_id] = {
            "label": nice, "elapsed_s": r["elapsed_s"],
            "ab_pq": r["ab_pq"], "f0_jit_cents": r["f0_jit_cents"],
            "praat_hnr_db": r["praat_hnr_db"], "comb_peak": r["comb_peak"],
            "stereo_corr_mid": r["stereo_corr_mid"],
            "mp4": r["mp4"], "flac": r["flac"], **sv,
        }
        print(f"[REF] {ref_id}: time={r['elapsed_s']}s PQ={r['ab_pq']:.2f} F0={r['f0_jit_cents']:.1f}c HNR={r['praat_hnr_db']:.1f} sharp={sv['v_sharp']} sync0={sv['av_sync_corr0']} peak={sv['av_sync_peak_corr']}@lag{sv['av_sync_peak_lag_f']}", flush=True)

    start_comfy()
    draft_s = 0.0
    try:
        for arm in ARMS:
            aid = arm["id"]
            prefix = f"g1_sync/{aid}"
            print(f"[GPU1-SYNC RUN] {aid} ...", flush=True)
            wf = build_arm_wf(arm, prefix)
            dt = submit_and_wait(wf, timeout_s=600)
            mp4 = find_latest(prefix, "mp4")
            flac = find_latest(f"{prefix}_lossless", "flac")
            dst_mp4 = ROOT / f"{aid}.mp4"
            dst_flac = ROOT / f"{aid}.flac"
            shutil.copy2(mp4, dst_mp4)
            shutil.copy2(flac, dst_flac)

            if arm["mode"] == "draft_only":
                draft_s = dt
                cold_s = dt
            else:
                # ComfyUI caches nodes 1..18 from arm 01, so cold total = draft_s + dt!
                cold_s = draft_s + dt

            am = am2.score_audio_v2(dst_flac, use_neural=True)
            sv = score_av_sync_and_video(dst_mp4, dst_flac)
            results[aid] = {
                "label": arm["label"],
                "pass2_s": round(dt, 1),
                "cold_total_s": round(cold_s, 1),
                "ab_pq": am["ab_pq"], "ab_ce": am["ab_ce"],
                "f0_jit_cents": am["f0_jit_cents"],
                "praat_hnr_db": am["praat_hnr_db"],
                "comb_peak": am["comb_peak"],
                "stereo_corr_mid": am["stereo_corr_mid"],
                "mp4": str(dst_mp4), "flac": str(dst_flac), **sv,
            }
            res_path.write_text(json.dumps(results, indent=2))
            print(
                f"[GPU1-SYNC DONE] {aid}: pass2={dt:.1f}s (cold_total={cold_s:.1f}s) "
                f"PQ={am['ab_pq']:.2f} F0={am['f0_jit_cents']:.1f}c HNR={am['praat_hnr_db']:.1f}dB "
                f"sharp={sv['v_sharp']} sync0={sv['av_sync_corr0']} peak={sv['av_sync_peak_corr']}@lag{sv['av_sync_peak_lag_f']}",
                flush=True,
            )
    finally:
        stop_comfy()
    print(f"[GPU1-SYNC] COMPLETE -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
