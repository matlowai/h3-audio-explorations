#!/usr/bin/env python3
"""run_mech_interp_xray.py — Step-Ladder Causal X-Ray Atlas for MiniMax-H3 Audio↔Video.

Captures exact 50-block × 56-head cross-modal attention (A<-V, V<-A, diagonal temporal alignment,
stereo spatial bias), residual-stream effective rank / CKA / DeTangle divergence, full-dim bf16
snapshots at 17 depths (including the 45->46..49 pi-H3 DWD cliff), and per-step 40 Hz audio latent
trajectories across the complete step-drop ladder:

  1. piH3_2st_Dense   (pi-H3 1.5 2-step + DWD, fastest first -> instant smoke verification!)
  2. piH3_4st_Dense   (pi-H3 1.5 4-step + DWD)
  3. Base_6st_Dense   (Un-distilled Base-H3 6-step Euler)
  4. Base_12st_Dense  (Un-distilled Base-H3 12-step Euler)
  5. Base_25st_Dense  (GOLD Un-distilled Base-H3 25-step Euler)

Runs on two opposite-regime native-720p (1280x704 x 124f, Seed 4242) scenes:
  - guitar_studio (percussive pick/fret onset sync + harmonic sustain)
  - dialog_cafe   (human speech lip-sync + formant clarity + room ambience)

Strictly isolated on GPU 1 (250W Max-Q, :8200, MemoryMax=18G, MemorySwapMax=0, OOMScoreAdjust=950),
with automatic ComfyUI recovery & clean shutdown in finally:. Resumable (skips completed arms).
"""
from __future__ import annotations

import argparse
import json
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
OUT_ROOT = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/mech_interp_xray")

SEED = 4242
WIDTH, HEIGHT, LENGTH = 1280, 704, 124
SCENES = ["guitar_studio", "dialog_cafe"]

EXTRA_PROMPTS = {
    "broadway_english": (
        "integrated_multimodal_description: [Shot 1] Live-action theatrical cinema, medium close-up of a pretty young "
        "woman in her mid-20s in a sparkling emerald sequined gown center stage under a warm golden Broadway spotlight, "
        "expressive face and eyes illuminated as she sings passionately in clear articulate English soprano vibrato: "
        "<d>[English] Tonight the city lights are calling out my name, I will not fade into the dark again!</d>\n\n"
        "overall_soundscape: Warm concert hall acoustics with close-mic crystal-clear lead vocal clarity.\n\n"
        "non_diegetic_music: Lush live Broadway pit orchestra of soaring strings and warm brass swelling cleanly beneath her voice."
    ),
}

# Ordered by model family (2st -> 4st -> Base 6/12/25) so each weight family loads ONCE
# and the fastest 2-step arm runs FIRST as a 30s live verification!
ARMS = [
    {"id": "piH3_2st_Dense", "family": "pih3_2st", "steps": 2, "max_full_steps": 4},
    {"id": "piH3_4st_Dense", "family": "pih3_4st", "steps": 4, "max_full_steps": 6},
    {"id": "Base_6st_Dense", "family": "base", "steps": 6, "max_full_steps": 6},
    {"id": "Base_12st_Dense", "family": "base", "steps": 12, "max_full_steps": 8},
    {"id": "Base_25st_Dense", "family": "base", "steps": 25, "max_full_steps": 9},
]


def mem_avail_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return 0.0


def stop_comfy(unit: str):
    subprocess.run(["systemctl", "--user", "stop", f"{unit}.service"], check=False, capture_output=True)
    subprocess.run(["systemctl", "--user", "reset-failed", f"{unit}.service"], check=False, capture_output=True)
    time.sleep(2.0)


def start_comfy(gpu_id: int) -> str:
    cfg = GPU_CFG[gpu_id]
    unit, port, uuid, oom = cfg["unit"], cfg["port"], cfg["uuid"], cfg["oom"]
    url = f"http://127.0.0.1:{port}"
    stop_comfy(unit)
    avail = mem_avail_gb()
    print(f"[MI-XRAY GPU{gpu_id}] MemAvailable = {avail:.1f} GiB", flush=True)
    if avail < 14.0:
        raise RuntimeError(f"MemAvailable {avail:.1f} GiB < 14 GiB safety threshold!")
    user_dir = COMFY_TEST / f"user_mi_gpu{gpu_id}"
    temp_dir = COMFY_TEST / f"temp_mi_gpu{gpu_id}"
    user_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "systemd-run", "--user", f"--unit={unit}",
        "-p", "MemoryMax=18G", "-p", "MemorySwapMax=0",
        "-p", f"OOMScoreAdjust={oom}",
        f"--working-directory={COMFY_DIR}",
        "--setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID",
        f"--setenv=CUDA_VISIBLE_DEVICES={uuid}",
        "--setenv=HF_HUB_OFFLINE=1",
        "--setenv=PYTHONDONTWRITEBYTECODE=1",
        COMFY_PY, str(COMFY_DIR / "main.py"),
        "--listen", "127.0.0.1", "--port", str(port),
        "--base-directory", str(COMFY_TEST),
        "--user-directory", str(user_dir),
        "--temp-directory", str(temp_dir),
        "--extra-model-paths-config", str(COMFY_TEST / "extra_model_paths.yaml"),
        "--highvram", "--disable-auto-launch",
    ]
    subprocess.run(cmd, check=True)
    t0 = time.time()
    while time.time() - t0 < 120:
        try:
            with urllib.request.urlopen(f"{url}/object_info/H3MechInterpXRaySampler", timeout=3) as r:
                if r.status == 200:
                    print(f"[MI-XRAY GPU{gpu_id}] ComfyUI (:{port}) + H3MechInterpXRaySampler ready in {time.time() - t0:.0f}s", flush=True)
                    return url
        except Exception:
            pass
        time.sleep(2.0)
    raise RuntimeError(f"ComfyUI on :{port} failed to start or missing H3MechInterpXRaySampler")


def free_comfy(url: str):
    try:
        req = urllib.request.Request(
            f"{url}/free",
            data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=20).read()
        time.sleep(2.0)
    except Exception as e:
        print(f"[MI-XRAY] /free warning: {e}", flush=True)


def ensure_alive(gpu_id: int, url: str) -> str:
    try:
        with urllib.request.urlopen(f"{url}/system_stats", timeout=3) as r:
            if r.status == 200:
                return url
    except Exception:
        pass
    print(f"[MI-XRAY] ComfyUI unreachable, restarting cleanly...", flush=True)
    return start_comfy(gpu_id)


def submit_and_wait(url: str, wf: dict, timeout_s: int = 900) -> tuple[float, float]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{url}/prompt",
        data=json.dumps({"prompt": wf}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        pid = json.loads(r.read().decode())["prompt_id"]
    while time.perf_counter() - t0 < timeout_s:
        with urllib.request.urlopen(f"{url}/history/{pid}", timeout=15) as r:
            hist = json.loads(r.read().decode())
        if pid in hist:
            st = hist[pid].get("status", {})
            if st.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI error: {json.dumps(st)[:1000]}")
            if st.get("completed"):
                wall_s = time.perf_counter() - t0
                exec_s = wall_s
                t_start = t_end = None
                for mtype, mdata in st.get("messages", []):
                    if mtype == "execution_start":
                        t_start = mdata.get("timestamp")
                    elif mtype == "execution_success":
                        t_end = mdata.get("timestamp")
                if t_start is not None and t_end is not None:
                    exec_s = (t_end - t_start) / 1000.0
                return wall_s, exec_s
        time.sleep(1.5)
    raise TimeoutError(f"Timeout waiting for {pid}")


def find_latest(prefix: str, ext: str) -> Path:
    parts = prefix.split("/")
    d = COMFY_OUT / "/".join(parts[:-1]) if len(parts) > 1 else COMFY_OUT
    stem = parts[-1]
    cands = sorted(d.glob(f"{stem}*.{ext}"), key=lambda p: p.stat().st_mtime)
    if not cands:
        raise FileNotFoundError(f"Missing {prefix}*.{ext} in {d}")
    return cands[-1]


def build_wf(prompt: str, arm: dict, seed: int, media_prefix: str, xray_prefix: str) -> dict:
    fam = arm["family"]
    steps = int(arm["steps"])
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": gsl.UNET_NAME, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": gsl.CLIP_NAME, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": gsl.V_VAE}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": gsl.A_VAE}},
        "10": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
            "clip": ["2", 0], "vae": ["3", 0], "prompt": prompt,
            "width": WIDTH, "height": HEIGHT, "length": LENGTH,
        }},
        "20": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "25": {"class_type": "H3MechInterpXRaySampler", "inputs": {
            "sampler": ["20", 0],
            "out_prefix": xray_prefix,
            "max_full_steps": int(arm["max_full_steps"]),
            "save_video_latent": False,
        }},
        "21": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
    }

    if fam in ("pih3_2st", "pih3_4st"):
        ad = gsl.PIH3_2ST if fam == "pih3_2st" else gsl.PIH3_4ST
        wf["5"] = {"class_type": "Load LakonLab Adapter", "inputs": {
            "model": ["1", 0], "adapter_name": ad, "adapter_strength": 1.0,
        }}
        model_ref = ["5", 0]
        wf["23"] = {"class_type": "pi-Flow Scheduler", "inputs": {
            "model": model_ref, "steps": steps, "min_raw_t": 0.0, "max_raw_t": 1.0, "final_step_size_scale": 0.5,
        }}
        wf["31"] = {"class_type": "DWD Decode", "inputs": {"samples": ["30", 0]}}
    else:
        model_ref = ["1", 0]
        wf["23"] = {"class_type": "BasicScheduler", "inputs": {
            "model": model_ref, "scheduler": "simple", "steps": steps, "denoise": 1.0,
        }}
        wf["31"] = {"class_type": "VAEDecode", "inputs": {"samples": ["30", 0], "vae": ["3", 0]}}

    wf["22"] = {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": ["10", 0]}}
    wf["30"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["21", 0], "guider": ["22", 0], "sampler": ["25", 0],
        "sigmas": ["23", 0], "latent_image": ["10", 1],
    }}
    wf["32"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["30", 0], "vae": ["4", 0]}}
    wf["40"] = {"class_type": "MAIAudioOut", "inputs": {"format": "flac", "audio": ["32", 0], "filename_prefix": f"{media_prefix}_lossless"}}
    wf["41"] = {"class_type": "CreateVideo", "inputs": {"images": ["31", 0], "audio": ["32", 0], "fps": 24}}
    wf["42"] = {"class_type": "MAIVideoOutVideo", "inputs": {"video": ["41", 0], "filename_prefix": media_prefix, "format": "auto", "codec": "auto"}}
    return wf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=1, choices=[0, 1])
    ap.add_argument("--scenes", type=str, default="guitar_studio,dialog_cafe")
    ap.add_argument("--only", type=str, default="", help="Optional comma-separated arm IDs")
    ap.add_argument("--results-file", type=str, default="", help="Optional results JSON filename inside OUT_ROOT")
    args = ap.parse_args()

    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    arms_to_run = [a for a in ARMS if not only_set or a["id"] in only_set]

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    rname = args.results_file or ("results_mech_interp_xray.json" if args.gpu == 1 else f"results_mech_interp_xray_gpu{args.gpu}.json")
    res_path = OUT_ROOT / rname
    results = json.loads(res_path.read_text()) if res_path.exists() else {}

    unit = GPU_CFG[args.gpu]["unit"]
    url = start_comfy(args.gpu)
    cur_family = None

    try:
        for arm in arms_to_run:
            aid = arm["id"]
            fam = arm["family"]
            # Check if all requested scenes for this arm are already done
            pending_scenes = []
            for sc in scenes:
                sdir = OUT_ROOT / sc / aid
                key = f"{sc}__{aid}"
                xj = sdir / f"{aid}_xray.json"
                has_steps = False
                if xj.exists():
                    try:
                        has_steps = len(json.loads(xj.read_text()).get("steps", [])) > 0
                    except Exception:
                        has_steps = False
                if (
                    key in results
                    and has_steps
                    and (sdir / f"{aid}_tensors.pt").exists()
                    and (sdir / f"{aid}.flac").exists()
                ):
                    print(f"[MI-XRAY SKIP] {key} already complete.", flush=True)
                else:
                    pending_scenes.append(sc)
            if not pending_scenes:
                continue

            if cur_family is not None and fam != cur_family:
                print(f"[MI-XRAY] Switching family {cur_family} -> {fam}: clean ComfyUI restart...", flush=True)
                url = start_comfy(args.gpu)
            cur_family = fam

            for sc in pending_scenes:
                url = ensure_alive(args.gpu, url)
                sdir = OUT_ROOT / sc / aid
                sdir.mkdir(parents=True, exist_ok=True)
                xray_prefix = str(sdir / aid)
                media_prefix = f"mi_xray/{sc}/{aid}"
                prompt = EXTRA_PROMPTS[sc] if sc in EXTRA_PROMPTS else g0.PROMPTS[sc]

                print(f"[MI-XRAY RUN] {sc} / {aid} (steps={arm['steps']}, seed={SEED}) ...", flush=True)
                wf = build_wf(prompt, arm, SEED, media_prefix, xray_prefix)
                wall_s, exec_s = submit_and_wait(url, wf, timeout_s=900)

                mp4 = find_latest(media_prefix, "mp4")
                flac = find_latest(f"{media_prefix}_lossless", "flac")
                dst_mp4 = sdir / f"{aid}.mp4"
                dst_flac = sdir / f"{aid}.flac"
                shutil.copy2(mp4, dst_mp4)
                shutil.copy2(flac, dst_flac)

                am = am2.score_audio_v2(dst_flac, use_neural=True)
                sv = gsl.score_av_sync_and_video(dst_mp4, dst_flac)
                key = f"{sc}__{aid}"
                results[key] = {
                    "scene": sc,
                    "arm_id": aid,
                    "family": fam,
                    "steps": arm["steps"],
                    "seed": SEED,
                    "wall_s": round(wall_s, 2),
                    "exec_s": round(exec_s, 2),
                    "xray_json": f"{xray_prefix}_xray.json",
                    "tensors_pt": f"{xray_prefix}_tensors.pt",
                    "mp4": str(dst_mp4),
                    "flac": str(dst_flac),
                    "ab_pq": am["ab_pq"],
                    "ab_ce": am["ab_ce"],
                    "f0_jit_cents": am["f0_jit_cents"],
                    "praat_hnr_db": am["praat_hnr_db"],
                    "comb_peak": am["comb_peak"],
                    "stereo_corr_mid": am["stereo_corr_mid"],
                    "hf_fizz_db": am.get("hf_fizz_db"),
                    "bw_rolloff95_hz": am.get("bw_rolloff95_hz"),
                    "click_spike_ratio": am.get("click_spike_ratio"),
                    **sv,
                }
                res_path.write_text(json.dumps(results, indent=2))
                print(
                    f"[MI-XRAY DONE] {key} ({exec_s:.1f}s): PQ={am['ab_pq']:.2f} F0={am['f0_jit_cents']:.1f}c "
                    f"HNR={am['praat_hnr_db']:.1f}dB Comb={am['comb_peak']:.2f} St={am['stereo_corr_mid']:.2f} "
                    f"Sync0={sv['av_sync_corr0']:+.3f} Pk={sv['av_sync_peak_corr']:+.3f}@{sv['av_sync_peak_lag_f']:+d}f "
                    f"Sharp={sv['v_sharp']:.0f}",
                    flush=True,
                )
    finally:
        stop_comfy(unit)
        print(f"[MI-XRAY] {unit} cleanly stopped.", flush=True)


if __name__ == "__main__":
    main()
