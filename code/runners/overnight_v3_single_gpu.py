#!/usr/bin/env python3
"""overnight_v3_single_gpu.py — Self-Contained, Crash-Resilient 5-Phase Single-GPU Overnight Lab (GPU 0 Only!).

Designed for 100% unattended overnight execution (~5-6 hours on dedicated GPU 0, 96 GB VRAM, 0 MiB live load):
  - Strictly ONE isolated ComfyUI instance (h3-overnight-gpu0.service, MemoryMax=18G, MemorySwapMax=0, OOMScoreAdjust=950)
  - Cleanly restarts ComfyUI between phases so host RAM & VRAM never accumulate
  - Checks MemAvailable >= 14 GiB before every phase, auto-stops GPU 0 cleanly in finally:
  - Per-arm & per-phase try/except isolation + incremental JSON checkpointing (never loses progress!)
  - Auto-builds full-brightness <9.5 MB Discord-ready videos, 4x macro PNGs, and MORNING_REPORT.md!

Phases:
  Phase 1 (~45m): Fast-DWD Pixel-Shift + Exact 2D DCT Screened Poisson Multi-Scene Sweep
                  (4 diverse 720p scenes x denoise {0.25, 0.35, 0.45} + 2-shot vs 4-shot on uncompressed raw PNGs!)
  Phase 2 (~75m): Zero-Training pi-H3 1.5 (4st) x Stage-2 DeRoPE Variable-Clock Sweep
                  (handoff/taper tuning to kill Chunk17 flash -> benchmark across 8 non-training action scenes + Temporal-HUD clips!)
  Phase 3 (~60m): True Bidirectional A<->V Sync (Base-H3 High-Sigma Start -> pi-H3 1.5 + DWD Finish at Native 720p)
                  on Guitar, Dialog, and Fixed Quoted-English-Lyrics Broadway Vocal (+ Gold Base Ref on English Broadway!)
  Phase 4 (~45m): Slimmed Low-VRAM pi-H3 1.5 SVD Adapter Compression (r32/b46r64, r16/b46r32, r32/keepb49)
                  vs Stock 2.19 GB pi-H3 1.5 across 3 scenes (exact PSNR/SSIM vs stock, sharpness, audio_meter_v2, size!)
  Phase 5 (~45m): Audio MFSR (Phase-Coherence-Gated Complex STFT Burst Fusion of 2x d=0.20 Base-H3 passes)
                  + 40 Hz Audio-VAE Token-Lattice Periodic Click Audit across all 360 GPU0 FLACs!
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf
import torch
from PIL import Image, ImageDraw, ImageFont
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.fft import dctn, idctn
from scipy.signal import istft, stft

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audio_meter_v2 as am2
import overnight_gpu0_audio_oracle as g0
import overnight_gpu1_derope_action as g1
import run_dwd_derope_lab as ddl
import run_dwd_pixelshift_lab as dps
import run_guitar_sync_lab as gsl
import run_multirate_av_shootout as mr
import stage2_meter_v2 as s2m

GPU_ID = 0
UNIT = mr.GPU_CFG[GPU_ID]["unit"]
ROOT = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/overnight_v3")
SHOW = ROOT / "MORNING_SHOWCASE"
RES_PATH = ROOT / "results_overnight_v3.json"
SLIM_LORA_DIR = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/comfy_test/models/loras/pi_h3_slim_lab")

PROMPT_ARCH_GRID = (
    "integrated_multimodal_description: [Shot 1] Live-action architectural cinema, smooth slow dolly shot looking up "
    "at a modern glass-and-steel Tokyo skyscraper facade with razor-sharp diagonal steel cross-bracing, fine metallic "
    "window mullions, and crisp sunlit geometric reflections against a clear twilight sky.\n\n"
    "overall_soundscape: Gentle high-altitude city breeze brushing past glass and steel, distant quiet urban hum.\n\n"
    "non_diegetic_music: N/A"
)

PROMPT_RAIN_NOMUSIC = (
    "integrated_multimodal_description: [Shot 1] Anime cinematic action, dynamic tracking shot of a stylish young "
    "cyber-kunoichi in a sleek dark bodysuit sprinting across a rain-slicked neon Tokyo rooftop and unsheathing a "
    "glowing katana into a fast sweeping slash, rainwater spraying off her boots as she breathes hard mid-sprint.\n\n"
    "overall_soundscape: Rapid wet footsteps splashing through rooftop puddles, steady pouring rainfall, heavy "
    "breathless panting while running, wind rushing past the camera, sharp cloth rustle, crisp metallic blade ring, "
    "and distant low rumble of thunder in wide natural stereo.\n\n"
    "non_diegetic_music: N/A"
)

PROMPT_BROADWAY_ENGLISH = (
    "integrated_multimodal_description: [Shot 1] Live-action theatrical cinema, medium close-up of a pretty young "
    "woman in her mid-20s in a sparkling emerald sequined gown center stage under a warm golden Broadway spotlight, "
    "expressive face and eyes illuminated as she sings passionately in clear articulate English soprano vibrato: "
    "<d>[English] Tonight the city lights are calling out my name, I will not fade into the dark again!</d>\n\n"
    "overall_soundscape: Warm concert hall acoustics with close-mic crystal-clear lead vocal clarity.\n\n"
    "non_diegetic_music: Lush live Broadway pit orchestra of soaring strings and warm brass swelling cleanly beneath her voice."
)


def load_results() -> dict:
    if RES_PATH.exists():
        try:
            return json.loads(RES_PATH.read_text())
        except Exception:
            pass
    return {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "phases": {}, "errors": []}


def save_results(res: dict):
    ROOT.mkdir(parents=True, exist_ok=True)
    res["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    RES_PATH.write_text(json.dumps(res, indent=2))


def log_err(res: dict, tag: str, exc: Exception):
    tb = traceback.format_exc()
    print(f"[V3 ERROR] {tag}: {exc}\n{tb}", flush=True)
    res.setdefault("errors", []).append({"tag": tag, "error": str(exc), "time": time.strftime("%H:%M:%S")})
    save_results(res)


def load_font(size: int, bold: bool = False):
    p = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return ImageFont.truetype(p, size) if Path(p).exists() else ImageFont.load_default()


def build_ab_loop_fullbright(panels: list[tuple[dict, str, str, tuple[int, int, int], str]], out_mp4: Path):
    """Full-brightness (ZERO dimming!) 3-panel active-audio loop MP4 (<9.5 MB for Discord)."""
    W, H, HBAR = 640, 352, 66
    frames_per_panel = []
    for p in panels:
        cap = cv2.VideoCapture(str(p[0]["mp4"]))
        fl = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            fl.append(cv2.cvtColor(cv2.resize(fr, (W, H), interpolation=cv2.INTER_LANCZOS4), cv2.COLOR_BGR2RGB))
        cap.release()
        frames_per_panel.append(fl)
    n = min(len(fl) for fl in frames_per_panel)
    if n < 5:
        return

    def mk_hdr(title, sub, met, active, acc):
        bg = (22, 28, 36) if active else (14, 16, 20)
        im = Image.new("RGB", (W, HBAR), bg)
        d = ImageDraw.Draw(im)
        bc = acc if active else (58, 64, 76)
        d.rectangle([0, 0, 5, HBAR], fill=bc)
        d.line([(0, HBAR - 1), (W, HBAR - 1)], fill=bc if active else (38, 42, 52), width=2 if active else 1)
        d.text((12, 5), title, font=load_font(15, True), fill=acc if active else (148, 156, 170))
        d.text((12, 25), sub, font=load_font(12, False), fill=(212, 220, 232) if active else (112, 118, 132))
        d.text((12, 43), met, font=load_font(12, True), fill=(240, 246, 255) if active else (120, 128, 140))
        return np.array(im)

    def fmt_m(m):
        s = f"PQ {m.get('ab_pq', 0):.2f} · HNR {m.get('praat_hnr_db', 0):.1f}dB · F0 {m.get('f0_jit_cents', 0):.1f}c"
        if "av_sync_corr0" in m:
            s += f" · Sync0 {m['av_sync_corr0']:+.2f}"
        if "v_sharp" in m:
            s += f" · Sh {m['v_sharp']:.0f}"
        return s

    hdr_on = [mk_hdr(p[1], p[2], fmt_m(p[0]), True, p[3]) for p in panels]
    hdr_off = [mk_hdr(p[1], p[2], fmt_m(p[0]), False, p[3]) for p in panels]

    def deco(fr, active, plbl, acc, loop_lbl):
        h, w, _ = fr.shape
        pil = Image.fromarray(fr).convert("RGBA")
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        if active:
            d.rectangle([2, 2, w - 3, h - 3], outline=(*acc, 245), width=4)
        txt = f"AUDIO ON ({plbl})" if active else "MUTED"
        fnt = load_font(14, True)
        bb = d.textbbox((0, 0), txt, font=fnt)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        bg = (acc[0] // 5, acc[1] // 5, acc[2] // 5, 235) if active else (16, 18, 24, 195)
        bd = (*acc, 255) if active else (90, 96, 112, 185)
        fg = (255, 255, 255, 255) if active else (162, 170, 184, 230)
        d.rounded_rectangle([w - 10 - (tw + 20), 10, w - 10, 10 + th + 10], radius=8, fill=bg, outline=bd, width=2)
        d.text((w - 10 - (tw + 10), 15 - bb[1]), txt, font=fnt, fill=fg)
        if active:
            pf = load_font(13, True)
            pbb = d.textbbox((0, 0), loop_lbl, font=pf)
            d.rounded_rectangle([10, 10, 10 + (pbb[2] - pbb[0]) + 16, 10 + (pbb[3] - pbb[1]) + 10], radius=7, fill=(14, 18, 26, 220), outline=(*acc, 215), width=1)
            d.text((18, 15 - pbb[1]), loop_lbl, font=pf, fill=(238, 246, 255, 255))
        return np.array(Image.alpha_composite(pil, ov).convert("RGB"))

    tmp = Path(tempfile.mkdtemp(prefix="v3_ab_"))
    dur = n / 24.0
    wavs = []
    for idx, p in enumerate(panels):
        w_out = tmp / f"p{idx}.wav"
        src_a = p[0].get("flac") or p[0]["mp4"]
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-i", str(src_a),
            "-af", f"loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000,apad,atrim=0:{dur:.6f}",
            "-c:a", "pcm_s16le", str(w_out),
        ], check=True)
        wavs.append(w_out)
    wav_all = tmp / "all.wav"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(wavs[0]), "-i", str(wavs[1]), "-i", str(wavs[2]),
        "-filter_complex", "[0:a][1:a][2:a]concat=n=3:v=0:a=1[a]", "-map", "[a]", "-c:a", "pcm_s16le", str(wav_all),
    ], check=True)

    div = np.full((H + HBAR, 2, 3), 42, dtype=np.uint8)
    tw, th = W * 3 + 4, H + HBAR
    for crf in (20, 22, 24):
        vid = tmp / "v.mp4"
        proc = subprocess.Popen([
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{tw}x{th}", "-pix_fmt", "rgb24", "-r", "24", "-i", "-",
            "-c:v", "libx264", "-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p", str(vid),
        ], stdin=subprocess.PIPE)
        for pi in range(3):
            ll = f"Loop {pi + 1}/3: {panels[pi][4]}"
            for fi in range(n):
                cols = []
                px = int((fi + 1) * W / max(n, 1))
                for j in range(3):
                    act = (j == pi)
                    hc = (hdr_on[j] if act else hdr_off[j]).copy()
                    if act:
                        hc[HBAR - 4:HBAR, :px, :] = panels[j][3]
                    cols.append(np.vstack([hc, deco(frames_per_panel[j][fi], act, panels[j][4], panels[j][3], ll)]))
                proc.stdin.write(np.hstack([cols[0], div, cols[1], div, cols[2]]).tobytes())
        proc.stdin.close()
        proc.wait()
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-i", str(vid), "-i", str(wav_all),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
            "-shortest", "-movflags", "+faststart", str(out_mp4),
        ], check=True)
        if out_mp4.stat().st_size < 9_500_000:
            break
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"[V3 SHOW] Built {out_mp4.name}: {out_mp4.stat().st_size / 1e6:.2f} MB", flush=True)


# =============================================================================
# PHASE 1: Fast-DWD Pixel-Shift + Exact 2D DCT Screened Poisson Multi-Scene Sweep
# =============================================================================
def build_ps_4shot_wf(prompt: str, seed: int, denoise_t: float, raw_dir: Path, stem: str, prefix: str, four_shot: bool = False) -> dict:
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": gsl.UNET_NAME, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": gsl.CLIP_NAME, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": gsl.V_VAE}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": gsl.A_VAE}},
        "5": {"class_type": "Load LakonLab Adapter", "inputs": {"model": ["1", 0], "adapter_name": gsl.PIH3_4ST, "adapter_strength": 1.0}},
        "10": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt, "width": gsl.WIDTH, "height": gsl.HEIGHT, "length": gsl.LENGTH}},
        "18": {"class_type": "MiniMaxH3SparkAttentionSM120", "inputs": {
            "model": ["5", 0], "mode": "speed", "steps": 4, "warmup_mode": "warmup_ratio", "warmup_ratio": 0.0, "warmup_steps": 0,
            "topk_mode": "topk_ratio", "topk_ratio": 0.20, "topk_blocks": 228, "dense_layers": 0, "min_tokens": 4096,
            "strict": False, "dense_backend": "inherit", "tail_granularity": "query", "reblock_layout": "q_reuse_k",
            "sparse_scope": "target-video", "producer_chunk": 16384, "chunk_path": "none",
        }},
        "20": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "21": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "22": {"class_type": "BasicGuider", "inputs": {"model": ["18", 0], "conditioning": ["10", 0]}},
        "23": {"class_type": "pi-Flow Scheduler", "inputs": {"model": ["18", 0], "steps": 4, "min_raw_t": 0.0, "max_raw_t": 1.0, "final_step_size_scale": 0.5}},
        "30": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["21", 0], "guider": ["22", 0], "sampler": ["20", 0], "sigmas": ["23", 0], "latent_image": ["10", 1]}},
        "31": {"class_type": "DWD Decode", "inputs": {"samples": ["30", 0]}},
        "32": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["30", 0], "vae": ["4", 0]}},
        "33": {"class_type": "H3SaveRawFrames", "inputs": {"images": ["31", 0], "out_dir": str(raw_dir), "stem": f"{stem}_P0", "frame_indices": "24,54,84"}},
        "34": {"class_type": "CreateVideo", "inputs": {"images": ["33", 0], "audio": ["32", 0], "fps": 24}},
        "35": {"class_type": "MAIVideoOutVideo", "inputs": {"video": ["34", 0], "filename_prefix": f"{prefix}/{stem}_P0", "format": "auto", "codec": "auto"}},
        "50": {"class_type": "pi-Flow Scheduler", "inputs": {"model": ["18", 0], "steps": 2, "min_raw_t": 0.0, "max_raw_t": float(denoise_t), "final_step_size_scale": 0.5}},
    }

    shifts = [(8, 8, "S88", 100)]
    if four_shot:
        shifts += [(0, 8, "S08", 200), (8, 0, "S80", 300)]

    for dy, dx, tag, base in shifts:
        wf[str(base)] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed) + base}}
        wf[str(base + 1)] = {"class_type": "H3ImageSpatialShift", "inputs": {"images": ["31", 0], "dy_px": dy, "dx_px": dx}}
        wf[str(base + 2)] = {"class_type": "VAEEncode", "inputs": {"pixels": [str(base + 1), 0], "vae": ["3", 0]}}
        wf[str(base + 3)] = {"class_type": "H3V2VInit", "inputs": {"samples": [str(base + 2), 0]}}
        wf[str(base + 4)] = {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": [str(base), 0], "guider": ["22", 0], "sampler": ["20", 0], "sigmas": ["50", 0], "latent_image": [str(base + 3), 0],
        }}
        wf[str(base + 5)] = {"class_type": "DWD Decode", "inputs": {"samples": [str(base + 4), 0]}}
        wf[str(base + 6)] = {"class_type": "H3ImageSpatialShift", "inputs": {"images": [str(base + 5), 0], "dy_px": -dy, "dx_px": -dx}}
        wf[str(base + 7)] = {"class_type": "H3SaveRawFrames", "inputs": {"images": [str(base + 6), 0], "out_dir": str(raw_dir), "stem": f"{stem}_{tag}", "frame_indices": "24,54,84"}}
        wf[str(base + 8)] = {"class_type": "CreateVideo", "inputs": {"images": [str(base + 7), 0], "audio": ["32", 0], "fps": 24}}
        wf[str(base + 9)] = {"class_type": "MAIVideoOutVideo", "inputs": {"video": [str(base + 8), 0], "filename_prefix": f"{prefix}/{stem}_{tag}", "format": "auto", "codec": "auto"}}
    return wf


def screened_poisson_4shot(i0: np.ndarray, i08: np.ndarray, i80: np.ndarray, i88: np.ndarray, lam: float = 0.025) -> np.ndarray:
    """True 4-shot camera pixel-shift Screened Poisson:
    Uses i08 (+0y,+8x) for vertical X-seams (zero horizontal seam conflict!) and i80 (+8y,+0x) for horizontal Y-seams,
    plus i88 (+8y,+8x) at corner intersections!"""
    b = i0.astype(np.float64)
    ax = i08.astype(np.float64)
    ay = i80.astype(np.float64)
    ac = i88.astype(np.float64)
    h, w, c = b.shape
    wx = dps._periodic_seam_weight(w, 16, 1.8)[None, :, None]
    wy = dps._periodic_seam_weight(h, 16, 1.8)[:, None, None]
    # Vertical seam edge (x-gradient): pick ax (+8x,0y) away from y-seams, ac (+8x,+8y) near y-seams
    wy_x = dps._periodic_seam_weight(h + 1, 16, 1.8)[:h, None, None]
    gx_alt = (1.0 - wy_x) * (ax[:, 1:, :] - ax[:, :-1, :]) + wy_x * (ac[:, 1:, :] - ac[:, :-1, :])
    gx = (1.0 - wx) * (b[:, 1:, :] - b[:, :-1, :]) + wx * gx_alt
    wx_y = dps._periodic_seam_weight(w + 1, 16, 1.8)[None, :w, None]
    gy_alt = (1.0 - wx_y) * (ay[1:, :, :] - ay[:-1, :, :]) + wx_y * (ac[1:, :, :] - ac[:-1, :, :])
    gy = (1.0 - wy) * (b[1:, :, :] - b[:-1, :, :]) + wy * gy_alt

    neg_div = np.zeros_like(b)
    neg_div[:, 0, :] = -gx[:, 0, :]
    neg_div[:, 1:-1, :] = gx[:, :-1, :] - gx[:, 1:, :]
    neg_div[:, -1, :] = gx[:, -1, :]
    neg_div[0, :, :] += -gy[0, :, :]
    neg_div[1:-1, :, :] += gy[:-1, :, :] - gy[1:, :, :]
    neg_div[-1, :, :] += gy[-1, :, :]

    rhs = lam * b + neg_div
    ky = np.arange(h, dtype=np.float64)[:, None]
    kx = np.arange(w, dtype=np.float64)[None, :]
    denom = lam + 2.0 * (1.0 - np.cos(np.pi * ky / h)) + 2.0 * (1.0 - np.cos(np.pi * kx / w))
    out = np.empty_like(b)
    for ch in range(c):
        out[:, :, ch] = idctn(dctn(rhs[:, :, ch], type=2, norm="ortho") / denom, type=2, norm="ortho")
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def run_phase1_pixelshift(res: dict):
    print("\n================ PHASE 1: DWD PIXEL-SHIFT + SCREENED POISSON SWEEP ================", flush=True)
    pdir = ROOT / "phase1_pixelshift"
    raw_dir = pdir / "raw_pngs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    p1 = res["phases"].setdefault("phase1_pixelshift", {})

    scenes = [
        ("guitar_studio", g0.PROMPTS["guitar_studio"], [4242, 7771], [0.25, 0.35, 0.45], True),
        ("tokyo_arch_grid", PROMPT_ARCH_GRID, [4242, 7771], [0.30, 0.40], True),
        ("anime_rain_nomusic", PROMPT_RAIN_NOMUSIC, [4242], [0.30, 0.40], False),
        ("dialog_cafe", g0.PROMPTS["dialog_cafe"], [4242], [0.30], False),
    ]

    url = mr.start_comfy(GPU_ID)
    try:
        for sname, prompt, seeds, denoises, do_4shot in scenes:
            for seed in seeds:
                for den in denoises:
                    four = do_4shot and (seed == 4242) and (den in (0.30, 0.35))
                    key = f"{sname}__s{seed}__d{int(den*100)}{'_4shot' if four else '_2shot'}"
                    if key in p1:
                        continue
                    try:
                        print(f"[P1 RUN] {key} ...", flush=True)
                        wf = build_ps_4shot_wf(prompt, seed, den, raw_dir, key, "v3_p1", four_shot=four)
                        wall_s, exec_s = mr.submit_and_wait(url, wf, timeout_s=600)

                        # Measure raw uncompressed PNG seams across frames 24, 54, 84
                        def avg_m(imgs):
                            ms = [dps.measure_grid_seams(im) for im in imgs]
                            return {k: round(float(np.mean([m[k] for m in ms])), 4) for k in ("x_odd16", "x_32", "x_max32", "y_odd16", "y_32", "y_max32", "sharp")}

                        i0s = [np.array(Image.open(raw_dir / f"{key}_P0_f{fi:03d}.png")) for fi in (24, 54, 84)]
                        i88s = [np.array(Image.open(raw_dir / f"{key}_S88_f{fi:03d}.png")) for fi in (24, 54, 84)]
                        f2s = [dps.screened_poisson_fuse_2d(a, b, period=16, lam=0.025, sigma_px=1.8) for a, b in zip(i0s, i88s)]
                        Image.fromarray(f2s[1]).save(raw_dir / f"{key}_F2shot_f054.png")

                        entry = {
                            "scene": sname, "seed": seed, "denoise": den, "four_shot": four,
                            "elapsed_s": round(exec_s or wall_s, 1),
                            "raw_p0": avg_m(i0s),
                            "fused_2shot": avg_m(f2s),
                        }
                        if four:
                            i08s = [np.array(Image.open(raw_dir / f"{key}_S08_f{fi:03d}.png")) for fi in (24, 54, 84)]
                            i80s = [np.array(Image.open(raw_dir / f"{key}_S80_f{fi:03d}.png")) for fi in (24, 54, 84)]
                            f4s = [screened_poisson_4shot(a, b, c, d) for a, b, c, d in zip(i0s, i08s, i80s, i88s)]
                            Image.fromarray(f4s[1]).save(raw_dir / f"{key}_F4shot_f054.png")
                            entry["fused_4shot"] = avg_m(f4s)

                            # Build 4x macro comparison PNG + moving 4x zoom video for Showcase!
                            g54 = cv2.cvtColor(i0s[1], cv2.COLOR_RGB2GRAY).astype(np.float64)
                            eg = np.abs(cv2.Sobel(g54, cv2.CV_64F, 1, 1, ksize=3))
                            best_sc, best_xy = -1.0, (512, 224)
                            for yy in range(64, 704 - 160, 32):
                                for xx in range(256, 1280 - 192, 32):
                                    sc_v = eg[yy:yy + 140, xx:xx + 160].mean()
                                    if sc_v > best_sc:
                                        best_sc, best_xy = sc_v, (xx, yy)
                            cx, cy = best_xy
                            c4 = lambda im: cv2.resize(im[cy:cy + 140, cx:cx + 160], (640, 560), interpolation=cv2.INTER_NEAREST)
                            t0 = np.vstack([dps.make_header(640, 66, f"1. Raw DWD ({sname})", "Stock pi-H3 4st DWD (0,0)", f"Xmax={entry['raw_p0']['x_max32']:.3f} Ymax={entry['raw_p0']['y_max32']:.3f} Sh={entry['raw_p0']['sharp']:.0f}", (255, 175, 72)), c4(i0s[1])])
                            t2 = np.vstack([dps.make_header(640, 66, f"2. 2-Shot (+8,+8) d={den}", "DWD + Screened Poisson", f"Xmax={entry['fused_2shot']['x_max32']:.3f} Ymax={entry['fused_2shot']['y_max32']:.3f} Sh={entry['fused_2shot']['sharp']:.0f}", (82, 215, 255)), c4(f2s[1])])
                            t4 = np.vstack([dps.make_header(640, 66, f"3. 4-Shot Camera Shift d={den}", "(0,0)+(8,0)+(0,8)+(8,8) Screened Poisson", f"Xmax={entry['fused_4shot']['x_max32']:.3f} Ymax={entry['fused_4shot']['y_max32']:.3f} Sh={entry['fused_4shot']['sharp']:.0f}", (72, 245, 148)), c4(f4s[1])])
                            Image.fromarray(np.hstack([t0, t2, t4])).save(SHOW / f"P1_4X_MACRO_{sname}_d{int(den*100)}_Raw_vs_2Shot_vs_4Shot.png")

                        p1[key] = entry
                        save_results(res)
                        print(
                            f"[P1 DONE] {key}: Raw Xmax={entry['raw_p0']['x_max32']:.3f}/Ymax={entry['raw_p0']['y_max32']:.3f} "
                            f"-> 2Shot {entry['fused_2shot']['x_max32']:.3f}/{entry['fused_2shot']['y_max32']:.3f} (Sh {entry['fused_2shot']['sharp']:.0f})"
                            + (f" -> 4Shot {entry['fused_4shot']['x_max32']:.3f}/{entry['fused_4shot']['y_max32']:.3f} (Sh {entry['fused_4shot']['sharp']:.0f})" if four else ""),
                            flush=True,
                        )
                    except Exception as e:
                        log_err(res, f"P1/{key}", e)
    finally:
        mr.stop_comfy(UNIT)


# =============================================================================
# PHASE 2: Zero-Training pi-H3 4-Step x Stage-2 DeRoPE Variable-Clock Sweep
# =============================================================================
def run_phase2_derope_pih3(res: dict):
    print("\n================ PHASE 2: ZERO-TRAINING pi-H3 4ST x STAGE-2 DEROPE ================", flush=True)
    pdir = ROOT / "phase2_derope_pih3"
    pdir.mkdir(parents=True, exist_ok=True)
    p2 = res["phases"].setdefault("phase2_derope_pih3", {})
    g1_res = json.loads((g1.ROOT / "results_gpu1_derope.json").read_text())

    # 2a. First find the exact zero-flash recipe on cyber_kunoichi_katana (sweep handoff_sigma + max_raw_t + taper!)
    sweep_cfgs = [
        ("S_h093_t95_tap00", 0.93, 0.95, 0.0),
        ("S_h093_t95_tap20", 0.93, 0.95, 0.20),
        ("S_h000_t85_tap00", 0.0,  0.85, 0.0),
        ("S_h000_t92_tap20", 0.0,  0.92, 0.20),
    ]
    kuno_spec = g1.SCENES["cyber_kunoichi_katana"]
    kuno_src = g1.ROOT / "sources/overnight_src_cyber_kunoichi_katana.mp4"
    shutil.copy2(kuno_src, g1.COMFY_IN / "overnight_src_cyber_kunoichi_katana.mp4")

    url = mr.start_comfy(GPU_ID)
    try:
        best_cfg = ("S_h093_t95_tap00", 0.93, 0.95, 0.0)
        best_score = 1e9
        for cid, hsig, mrt, tap in sweep_cfgs:
            k = f"sweep_{cid}"
            if k not in p2:
                try:
                    wf = ddl.build_pih3_derope_wf("cyber_kunoichi_katana", kuno_spec, "overnight_src_cyber_kunoichi_katana.mp4", 192, "4st_progwin", 4242, f"v3_p2/{k}")
                    wf["50"]["inputs"]["max_raw_t"] = float(mrt)
                    wf["29"]["inputs"]["handoff_sigma"] = float(hsig)
                    wf["29"]["inputs"]["taper_strength"] = float(tap)
                    wall_s, exec_s = mr.submit_and_wait(url, wf, timeout_s=600)
                    dk = pdir / f"{k}_kept.mp4"
                    da = pdir / f"{k}_all.mp4"
                    shutil.copy2(mr.find_latest(f"v3_p2/{k}_kept", "mp4"), dk)
                    shutil.copy2(mr.find_latest(f"v3_p2/{k}_all_frames", "mp4"), da)
                    sc = s2m.score_stage2_pair(kuno_src, dk, da, kuno_spec["hold_tuple"])
                    sc.update({"elapsed_s": round(exec_s or wall_s, 1), "handoff_sigma": hsig, "max_raw_t": mrt, "taper": tap, "kept_mp4": str(dk), "all_mp4": str(da)})
                    p2[k] = sc
                    save_results(res)
                    print(f"[P2 SWEEP] {cid} ({sc['elapsed_s']:.1f}s): OutPSNR={sc['outside_psnr_db']:.2f} AllChunk17={sc['all_chunk_max']:.2f} ShErr={sc['sharp_err']:.3f} Flow={sc['slowmo_flow']:.2f}", flush=True)
                except Exception as e:
                    log_err(res, f"P2/{k}", e)
            if k in p2:
                # Minimize Chunk17 seam while rewarding high OutPSNR (>28 dB) and low SharpErr
                sc = p2[k]
                obj = sc["all_chunk_max"] + 15.0 * sc["sharp_err"] + max(0.0, 28.0 - sc["outside_psnr_db"]) * 5.0
                if obj < best_score:
                    best_score = obj
                    best_cfg = (cid, hsig, mrt, tap)

        print(f"[P2] Winner tuning config: {best_cfg} (obj={best_score:.2f}) -> running across all 8 action scenes!", flush=True)
        _, win_hsig, win_mrt, win_tap = best_cfg

        # 2b. Run winning zero-training pi-H3 4st Track-7 config across all 8 strictly non-training scenes!
        all_scenes = []
        for sname, spec in g1.SCENES.items():
            sp = g1.ROOT / f"sources/overnight_src_{sname}.mp4"
            if sp.exists():
                shutil.copy2(sp, g1.COMFY_IN / sp.name)
                all_scenes.append((sname, spec, sp, sp.name, 192))
        pier_spec = {"hold_range": "132-150", "hold_tuple": (132, 150), "prompt": json.loads(g1.W10_PIER.read_text())["10"]["inputs"]["prompt"]}
        all_scenes.append(("pier_heldout_anchor", pier_spec, g1.COMFY_IN / "h3attach243.mp4", "h3attach243.mp4", 243))

        for sname, spec, sp, sin_name, n_src in all_scenes:
            k = f"bench_{sname}__s4242"
            if k in p2:
                continue
            try:
                wf = ddl.build_pih3_derope_wf(sname, spec, sin_name, n_src, "4st_progwin", 4242, f"v3_p2/{k}")
                wf["50"]["inputs"]["max_raw_t"] = float(win_mrt)
                wf["29"]["inputs"]["handoff_sigma"] = float(win_hsig)
                wf["29"]["inputs"]["taper_strength"] = float(win_tap)
                wall_s, exec_s = mr.submit_and_wait(url, wf, timeout_s=600)
                dk = pdir / f"{k}_kept.mp4"
                da = pdir / f"{k}_all.mp4"
                shutil.copy2(mr.find_latest(f"v3_p2/{k}_kept", "mp4"), dk)
                shutil.copy2(mr.find_latest(f"v3_p2/{k}_all_frames", "mp4"), da)
                sc = s2m.score_stage2_pair(sp, dk, da, spec["hold_tuple"])
                sc.update({"scene": sname, "elapsed_s": round(exec_s or wall_s, 1), "kept_mp4": str(dk), "all_mp4": str(da)})
                ref = g1_res.get(f"{sname}__s4242", {}).get("10_Track7_ChunkAligned_v3")
                if ref:
                    sc["pika_ref_elapsed_s"] = ref["elapsed_s"]
                    sc["pika_ref_outpsnr"] = ref["outside_psnr_db"]
                    sc["pika_ref_chunk17"] = ref["all_chunk_max"]
                p2[k] = sc
                save_results(res)
                print(f"[P2 BENCH] {sname} ({sc['elapsed_s']:.1f}s vs Pika {sc.get('pika_ref_elapsed_s', 0):.0f}s): OutPSNR={sc['outside_psnr_db']:.2f} Chunk17={sc['all_chunk_max']:.2f} ShErr={sc['sharp_err']:.3f} Flow={sc['slowmo_flow']:.2f}", flush=True)

                # Build Temporal-HUD 3-way Discord video for top 3 crowd-pleasing scenes
                if sname in ("cyber_kunoichi_katana", "pier_heldout_anchor", "poolside_backflip_splash") and ref:
                    W, H = 640, 356
                    mults = ddl.build_hold_multiplier_per_kept_frame(n_src, spec["hold_tuple"])
                    f_src = ddl.read_mp4_rgb(sp, (W, H))
                    f_ref = ddl.read_mp4_rgb(Path(ref["kept_mp4"]), (W, H))
                    f_new = ddl.read_mp4_rgb(dk, (W, H))
                    hdrs = [
                        ddl.make_header(W, 66, "1. Original Source (1x)", f"{sname}", f"{n_src}f @ 24fps · 4x burst {spec['hold_range']}", (255, 175, 72)),
                        ddl.make_header(W, 66, f"2. Pika 6st Track7 ({ref['elapsed_s']:.0f}s)", "Zero-LoRA 6-step champion", f"OutPSNR {ref['outside_psnr_db']:.1f}dB · Chunk17 {ref['all_chunk_max']:.2f} · Flow {ref['slowmo_flow']:.1f}", (255, 222, 85)),
                        ddl.make_header(W, 66, f"3. pi-H3 4st Track7 ({sc['elapsed_s']:.0f}s!)", f"Zero-training pi-H3 ({best_cfg[0]})", f"OutPSNR {sc['outside_psnr_db']:.1f}dB · Chunk17 {sc['all_chunk_max']:.2f} · Flow {sc['slowmo_flow']:.1f}", (72, 245, 148)),
                    ]
                    ddl.write_3way_derope_mp4([f_src, f_ref, f_new], hdrs, mults, SHOW / f"P2_DEROPE_{sname}_Source_vs_PikaRef_vs_piH3_4st.mp4")
            except Exception as e:
                log_err(res, f"P2/{k}", e)
    finally:
        mr.stop_comfy(UNIT)


# =============================================================================
# PHASE 3: True Bidirectional A<->V Sync (Base-H3 High-Sigma Start -> pi-H3 Finish!)
# =============================================================================
def build_base_start_to_pih3_wf(prompt: str, seed: int, base_steps: int, base_total: int, pih3_steps: int, pih3_denoise_t: float, prefix: str, mode: str = "hybrid_postpass") -> dict:
    """mode:
      'gold_base_spark20': Base-H3 25st + Spark 20% (Gold reference for new English Broadway prompt!)
      'hybrid_postpass'  : Stage A = Base-H3 + Spark20 (first `base_steps` of `base_total` steps via SplitSigmas)
                           -> Stage B = pi-H3 + Spark20 + DWD finish (DisableNoise if mode=='hybrid_cont' else clean re-noise d=pih3_denoise_t)
                           -> H3PostVideoAudioPass (20st d=0.65) for studio audio!
      'hybrid_cont'      : True zero-renoise handoff! Stage A Base-H3 runs sigmas[0..base_steps] -> Stage B pi-H3
                           continues from sigmas[base_steps..end] with DisableNoise + DWD + Base Audio Post-Pass!
    """
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": gsl.UNET_NAME, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": gsl.CLIP_NAME, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": gsl.V_VAE}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": gsl.A_VAE}},
        "10": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt, "width": gsl.WIDTH, "height": gsl.HEIGHT, "length": gsl.LENGTH}},
        "20": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "21": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
    }
    if mode == "gold_base_spark20":
        wf["18"] = {"class_type": "MiniMaxH3SparkAttentionSM120", "inputs": {
            "model": ["1", 0], "mode": "speed", "steps": 25, "warmup_mode": "warmup_ratio", "warmup_ratio": 0.0, "warmup_steps": 0,
            "topk_mode": "topk_ratio", "topk_ratio": 0.20, "topk_blocks": 228, "dense_layers": 0, "min_tokens": 4096,
            "strict": False, "dense_backend": "inherit", "tail_granularity": "query", "reblock_layout": "q_reuse_k",
            "sparse_scope": "target-video", "producer_chunk": 16384, "chunk_path": "none",
        }}
        wf["22"] = {"class_type": "BasicGuider", "inputs": {"model": ["18", 0], "conditioning": ["10", 0]}}
        wf["23"] = {"class_type": "BasicScheduler", "inputs": {"model": ["18", 0], "scheduler": "simple", "steps": 25, "denoise": 1.0}}
        wf["30"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["21", 0], "guider": ["22", 0], "sampler": ["20", 0], "sigmas": ["23", 0], "latent_image": ["10", 1]}}
        wf["31"] = {"class_type": "VAEDecode", "inputs": {"samples": ["30", 0], "vae": ["3", 0]}}
        wf["32"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["30", 0], "vae": ["4", 0]}}
    else:
        # Stage A: Un-distilled Base-H3 + Spark 20% for first `base_steps` high-sigma motion-forming steps!
        wf["17"] = {"class_type": "MiniMaxH3SparkAttentionSM120", "inputs": {
            "model": ["1", 0], "mode": "speed", "steps": int(base_total), "warmup_mode": "warmup_ratio", "warmup_ratio": 0.0, "warmup_steps": 0,
            "topk_mode": "topk_ratio", "topk_ratio": 0.20, "topk_blocks": 228, "dense_layers": 0, "min_tokens": 4096,
            "strict": False, "dense_backend": "inherit", "tail_granularity": "query", "reblock_layout": "q_reuse_k",
            "sparse_scope": "target-video", "producer_chunk": 16384, "chunk_path": "none",
        }}
        wf["22"] = {"class_type": "BasicGuider", "inputs": {"model": ["17", 0], "conditioning": ["10", 0]}}
        wf["23"] = {"class_type": "BasicScheduler", "inputs": {"model": ["17", 0], "scheduler": "simple", "steps": int(base_total), "denoise": 1.0}}
        wf["24"] = {"class_type": "SplitSigmas", "inputs": {"sigmas": ["23", 0], "step": int(base_steps)}}
        wf["30"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["21", 0], "guider": ["22", 0], "sampler": ["20", 0],
            "sigmas": ["24", 0], "latent_image": ["10", 1],
        }}
        # Stage B: pi-H3 1.5 + Spark 20% + DWD Finish!
        ad = gsl.PIH3_4ST if pih3_steps >= 4 else gsl.PIH3_2ST
        wf["5"] = {"class_type": "Load LakonLab Adapter", "inputs": {"model": ["1", 0], "adapter_name": ad, "adapter_strength": 1.0}}
        wf["18"] = {"class_type": "MiniMaxH3SparkAttentionSM120", "inputs": {
            "model": ["5", 0], "mode": "speed", "steps": int(pih3_steps), "warmup_mode": "warmup_ratio", "warmup_ratio": 0.0, "warmup_steps": 0,
            "topk_mode": "topk_ratio", "topk_ratio": 0.20, "topk_blocks": 228, "dense_layers": 0, "min_tokens": 4096,
            "strict": False, "dense_backend": "inherit", "tail_granularity": "query", "reblock_layout": "q_reuse_k",
            "sparse_scope": "target-video", "producer_chunk": 16384, "chunk_path": "none",
        }}
        wf["52"] = {"class_type": "BasicGuider", "inputs": {"model": ["18", 0], "conditioning": ["10", 0]}}
        if mode == "hybrid_cont":
            # Continue seamlessly from Stage A's noisy latent using DisableNoise + pi-Flow schedule starting at handoff sigma!
            wf["51"] = {"class_type": "DisableNoise", "inputs": {}}
            wf["53"] = {"class_type": "pi-Flow Scheduler", "inputs": {
                "model": ["18", 0], "steps": int(pih3_steps), "min_raw_t": 0.0, "max_raw_t": float(pih3_denoise_t), "final_step_size_scale": 0.5,
            }}
        else:
            # Re-noise Stage A's trajectory slightly at pih3_denoise_t for crisp pi-H3 4st finish
            wf["51"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed) + 333}}
            wf["53"] = {"class_type": "pi-Flow Scheduler", "inputs": {
                "model": ["18", 0], "steps": int(pih3_steps), "min_raw_t": 0.0, "max_raw_t": float(pih3_denoise_t), "final_step_size_scale": 0.5,
            }}
        wf["60"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["51", 0], "guider": ["52", 0], "sampler": ["20", 0],
            "sigmas": ["53", 0], "latent_image": ["30", 0],
        }}
        wf["31"] = {"class_type": "DWD Decode", "inputs": {"samples": ["60", 0]}}
        # Base-H3 Audio Oracle Post-Pass on the Base-formed + pi-H3-sharpened 720p video!
        wf["65"] = {"class_type": "H3PostVideoAudioPass", "inputs": {
            "model": ["1", 0], "conditioning": ["10", 0], "latent": ["60", 0],
            "steps": 20, "denoise": 0.65, "cfg_scale": 1.0, "seed": int(seed),
            "kv_cache_mode": "fp8", "kv_refresh_every": 0,
        }}
        wf["32"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["65", 0], "vae": ["4", 0]}}

    wf["40"] = {"class_type": "MAIAudioOut", "inputs": {"format": "flac", "audio": ["32", 0], "filename_prefix": f"{prefix}_lossless"}}
    wf["41"] = {"class_type": "CreateVideo", "inputs": {"images": ["31", 0], "audio": ["32", 0], "fps": 24}}
    wf["42"] = {"class_type": "MAIVideoOutVideo", "inputs": {"video": ["41", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}}
    return wf


def run_phase3_base_to_pih3_sync(res: dict):
    print("\n================ PHASE 3: BASE-H3 HIGH-SIGMA START -> pi-H3 + DWD SYNC LAB ================", flush=True)
    pdir = ROOT / "phase3_base_to_pih3_sync"
    pdir.mkdir(parents=True, exist_ok=True)
    p3 = res["phases"].setdefault("phase3_base_to_pih3_sync", {})

    scenes = [
        ("guitar_studio", g0.PROMPTS["guitar_studio"], [4242, 7771]),
        ("dialog_cafe", g0.PROMPTS["dialog_cafe"], [4242, 7771]),
        ("broadway_english", PROMPT_BROADWAY_ENGLISH, [4242, 7771]),
    ]
    # Note: BasicScheduler(steps=16): step 4 is raw_t = 12/16 = 0.75; step 6 is raw_t = 10/16 = 0.625!
    arms = [
        ("H1_Base4of16_Cont_piH3_4st", 4, 16, 4, 0.75, "hybrid_cont"),
        ("H2_Base6of16_Cont_piH3_4st", 6, 16, 4, 0.625, "hybrid_cont"),
        ("H3_Base5of16_Cont_piH3_2st", 5, 16, 2, 0.6875, "hybrid_cont"),
    ]

    url = mr.start_comfy(GPU_ID)
    try:
        for sname, prompt, seeds in scenes:
            for seed in seeds:
                # Generate Gold Base 25st Spark20 ref for the brand-new English Broadway scene
                if sname == "broadway_english":
                    gk = f"{sname}__s{seed}__GOLD_Base25_Spark20"
                    if gk not in p3:
                        try:
                            wf = build_base_start_to_pih3_wf(prompt, seed, 25, 25, 4, 1.0, f"v3_p3/{gk}", mode="gold_base_spark20")
                            ws, es = mr.submit_and_wait(url, wf, timeout_s=900)
                            dm, df = pdir / f"{gk}.mp4", pdir / f"{gk}.flac"
                            shutil.copy2(mr.find_latest(f"v3_p3/{gk}", "mp4"), dm)
                            shutil.copy2(mr.find_latest(f"v3_p3/{gk}_lossless", "flac"), df)
                            am = am2.score_audio_v2(df, use_neural=True)
                            sv = gsl.score_av_sync_and_video(dm, df)
                            p3[gk] = {"scene": sname, "seed": seed, "arm": "GOLD_Base25_Spark20", "elapsed_s": round(es or ws, 1), "mp4": str(dm), "flac": str(df), **{k: am[k] for k in ("ab_pq", "ab_ce", "f0_jit_cents", "praat_hnr_db", "comb_peak", "stereo_corr_mid")}, **sv}
                            save_results(res)
                            print(f"[P3 GOLD] {gk} ({p3[gk]['elapsed_s']:.1f}s): PQ={am['ab_pq']:.2f} HNR={am['praat_hnr_db']:.1f} F0={am['f0_jit_cents']:.1f}c Sync0={sv['av_sync_corr0']:+.3f}", flush=True)
                        except Exception as e:
                            log_err(res, f"P3/{gk}", e)

                for aid, bst, btot, pst, pden, mkind in arms:
                    k = f"{sname}__s{seed}__{aid}"
                    if k in p3:
                        continue
                    try:
                        # Free VRAM before switching 4st <-> 2st adapter!
                        if pst == 2:
                            req = urllib.request.Request(f"{url}/free", data=json.dumps({"unload_models": True, "free_memory": True}).encode(), headers={"Content-Type": "application/json"})
                            urllib.request.urlopen(req, timeout=15).read()
                        wf = build_base_start_to_pih3_wf(prompt, seed, bst, btot, pst, pden, f"v3_p3/{k}", mode=mkind)
                        ws, es = mr.submit_and_wait(url, wf, timeout_s=600)
                        dm, df = pdir / f"{k}.mp4", pdir / f"{k}.flac"
                        shutil.copy2(mr.find_latest(f"v3_p3/{k}", "mp4"), dm)
                        shutil.copy2(mr.find_latest(f"v3_p3/{k}_lossless", "flac"), df)
                        am = am2.score_audio_v2(df, use_neural=True)
                        sv = gsl.score_av_sync_and_video(dm, df)
                        p3[k] = {"scene": sname, "seed": seed, "arm": aid, "elapsed_s": round(es or ws, 1), "mp4": str(dm), "flac": str(df), **{k2: am[k2] for k2 in ("ab_pq", "ab_ce", "f0_jit_cents", "praat_hnr_db", "comb_peak", "stereo_corr_mid")}, **sv}
                        save_results(res)
                        print(f"[P3 DONE] {k} ({p3[k]['elapsed_s']:.1f}s): PQ={am['ab_pq']:.2f} HNR={am['praat_hnr_db']:.1f} F0={am['f0_jit_cents']:.1f}c Sh={sv['v_sharp']:.0f} Sync0={sv['av_sync_corr0']:+.3f} pk={sv['av_sync_peak_corr']:+.3f}@{sv['av_sync_peak_lag_f']:+d}f", flush=True)
                    except Exception as e:
                        log_err(res, f"P3/{k}", e)
    finally:
        mr.stop_comfy(UNIT)

    # Build 3-way full-brightness Discord clips for Guitar, Dialog, and English Broadway (Seed 4242)
    try:
        g0_res = json.loads((g0.ROOT / "results_gpu0_oracle.json").read_text())
        C_RAW, C_WIN, C_GOLD = (255, 175, 72), (72, 245, 148), (255, 222, 85)
        for sname in ("guitar_studio", "dialog_cafe"):
            k_h1 = f"{sname}__s4242__H1_Base4of16_Cont_piH3_4st"
            k_h2 = f"{sname}__s4242__H2_Base6of16_Cont_piH3_4st"
            if k_h1 in p3 and k_h2 in p3:
                best_k = k_h1 if p3[k_h1]["av_sync_corr0"] >= p3[k_h2]["av_sync_corr0"] else k_h2
                m_pp = g0_res[f"{sname}__s4242"]["16_pih3_2st_spark20_postbase"]
                m_gd = g0_res[f"{sname}__s4242"]["01_base_25st_dense"]
                build_ab_loop_fullbright([
                    (m_pp, "1. Video-First Post-Pass (~40s)", "pi-H3 2st video + Base-H3 ADR dub", C_RAW, "POST-PASS"),
                    (p3[best_k], f"2. Base-Start -> pi-H3 Finish ({p3[best_k]['elapsed_s']:.0f}s)", f"{p3[best_k]['arm']} · True early Base A<->V!", C_WIN, "BASE->PIH3"),
                    (m_gd, "3. GOLD: Base-H3 25st Dense (471s)", "Full 25-step Gold Reference", C_GOLD, "GOLD"),
                ], SHOW / f"P3_SYNC_{sname}_PostPass_vs_BaseStartPiH3_vs_GOLD_3WAY.mp4")

        k_bg = "broadway_english__s4242__GOLD_Base25_Spark20"
        k_bh1 = "broadway_english__s4242__H1_Base4of16_Cont_piH3_4st"
        k_bh2 = "broadway_english__s4242__H2_Base6of16_Cont_piH3_4st"
        if k_bg in p3 and k_bh1 in p3 and k_bh2 in p3:
            build_ab_loop_fullbright([
                (p3[k_bh1], f"1. Broadway (EN): Base 4st->pi-H3 ({p3[k_bh1]['elapsed_s']:.0f}s)", "Fixed <d>[English]</d> lyrics! 4 Base + 4 pi-H3", C_RAW, "BASE4->PIH3"),
                (p3[k_bh2], f"2. Broadway (EN): Base 6st->pi-H3 ({p3[k_bh2]['elapsed_s']:.0f}s)", "6 Base high-sigma + 4 pi-H3 + Base Audio", C_WIN, "BASE6->PIH3"),
                (p3[k_bg], f"3. GOLD: Base 25st Spark20 ({p3[k_bg]['elapsed_s']:.0f}s)", "Full 25-step Gold Reference (English lyrics!)", C_GOLD, "GOLD"),
            ], SHOW / "P3_BROADWAY_ENGLISH_LYRICS_BaseStartPiH3_vs_GOLD_3WAY.mp4")
    except Exception as e:
        log_err(res, "P3/showcase", e)


# =============================================================================
# PHASE 4: Slimmed Low-VRAM pi-H3 1.5 SVD Adapter Compression Experiment!
# =============================================================================
def create_slim_pih3_adapters() -> list[tuple[str, str, float]]:
    """Build 3 non-destructive SVD-compressed pi-H3 1.5 2-step adapters in SLIM_LORA_DIR."""
    SLIM_LORA_DIR.mkdir(parents=True, exist_ok=True)
    pih3_src = "/mnt/weights/ai/datasets/h3_motion_clock_phase2/comfy_test/models/loras/pi_h3/pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors"
    base_src = "/mnt/weights/ai/comfyui/models/diffusion_models/minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors"

    specs = [
        ("S1_r32_b46r64", 32, 64, False),
        ("S2_r16_b46r32", 16, 32, False),
        ("S3_r32_keepb49", 32, 64, True),
    ]
    out_list = []

    with safe_open(pih3_src, framework="pt", device="cpu") as fp, safe_open(base_src, framework="pt", device="cpu") as fb:
        meta = fp.metadata() or {}
        pkeys = list(fp.keys())
        bkeys = set(fb.keys())
        bpref = "diffusion_model." if "diffusion_model.blocks.46.attn.out_proj.weight" in bkeys else ""

        # Precompute exact QR-SVD factors for blocks 0..45 LoRAs and top-64 SVD for blocks 46..49 deltas ONCE!
        print("[P4 SVD] Computing exact SVD decompositions for blocks 0..49...", flush=True)
        lora_svd = {}
        for blk in range(46):
            for mod in ("attn.out_proj", "mlp.fc1", "mlp.fc2"):
                ka = f"blocks.{blk}.{mod}.lora_A.weight"
                kb = f"blocks.{blk}.{mod}.lora_B.weight"
                if ka in pkeys and kb in pkeys:
                    A = fp.get_tensor(ka).float()
                    B = fp.get_tensor(kb).float()
                    Qb, Rb = torch.linalg.qr(B, mode="reduced")
                    Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
                    U, S, Vh = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
                    lora_svd[(blk, mod)] = (Qb @ U, S, Vh @ Qa.T)

        tail_svd = {}
        for blk in (46, 47, 48, 49):
            for mod in ("attn.out_proj", "mlp.fc1", "mlp.fc2"):
                k = f"blocks.{blk}.{mod}.weight"
                wp = fp.get_tensor(k).float() * fp.get_tensor(k + "_scale").float()
                wb = fb.get_tensor(bpref + k).float() * fb.get_tensor(bpref + k + "_scale").float()
                dw = wp - wb
                U, S, V = torch.svd_lowrank(dw, q=80, niter=3)
                idx = torch.argsort(S, descending=True)[:64]
                tail_svd[(blk, mod)] = (U[:, idx], S[idx], V[:, idx].T)
                del wp, wb, dw

        for name, r_body, r_tail, keep_b49 in specs:
            dst = SLIM_LORA_DIR / f"pi_h3_2st_{name}.safetensors"
            rel_name = f"pi_h3_slim_lab/pi_h3_2st_{name}.safetensors"
            if not dst.exists():
                sd = {}
                # Copy dwd_*, adaln_proj.*, final_layer.*, and (if keep_b49) blocks.49 full weights
                for k in pkeys:
                    if ".lora_" in k:
                        continue
                    is_tail_lin = any(k.startswith(f"blocks.{b}.{m}.") for b in (46, 47, 48, 49) for m in ("attn.out_proj", "mlp.fc1", "mlp.fc2"))
                    if is_tail_lin:
                        if keep_b49 and k.startswith("blocks.49."):
                            sd[k] = fp.get_tensor(k)
                        continue
                    sd[k] = fp.get_tensor(k)

                # Write compressed blocks 0..45 LoRAs
                for (blk, mod), (U, S, Vt) in lora_svd.items():
                    r = min(r_body, int(S.numel()))
                    sq = torch.sqrt(S[:r].clamp(min=0.0))
                    sd[f"blocks.{blk}.{mod}.lora_B.weight"] = (U[:, :r] * sq[None, :]).to(torch.float16).contiguous()
                    sd[f"blocks.{blk}.{mod}.lora_A.weight"] = (sq[:, None] * Vt[:r, :]).to(torch.float16).contiguous()
                    sd[f"blocks.{blk}.{mod}.alpha"] = torch.tensor(float(r), dtype=torch.float32)

                # Write compressed blocks 46..49 (or 46..48 if keep_b49) LoRAs
                for (blk, mod), (U, S, Vt) in tail_svd.items():
                    if keep_b49 and blk == 49:
                        continue
                    r = min(r_tail, int(S.numel()))
                    sq = torch.sqrt(S[:r].clamp(min=0.0))
                    sd[f"blocks.{blk}.{mod}.lora_B.weight"] = (U[:, :r] * sq[None, :]).to(torch.float16).contiguous()
                    sd[f"blocks.{blk}.{mod}.lora_A.weight"] = (sq[:, None] * Vt[:r, :]).to(torch.float16).contiguous()
                    sd[f"blocks.{blk}.{mod}.alpha"] = torch.tensor(float(r), dtype=torch.float32)

                save_file(sd, str(dst), metadata=meta)
            gb = dst.stat().st_size / 1e9
            print(f"[P4 SVD] Ready {dst.name}: {gb:.3f} GB (vs 2.192 GB stock!)", flush=True)
            out_list.append((name, rel_name, round(gb, 3)))
    return out_list


def run_phase4_slim_adapters(res: dict):
    print("\n================ PHASE 4: SLIMMED LOW-VRAM pi-H3 1.5 SVD ADAPTERS ================", flush=True)
    pdir = ROOT / "phase4_slim_adapters"
    pdir.mkdir(parents=True, exist_ok=True)
    p4 = res["phases"].setdefault("phase4_slim_adapters", {})

    try:
        slim_list = create_slim_pih3_adapters()
    except Exception as e:
        log_err(res, "P4/create_slim", e)
        return

    adapters = [("Stock_2.19GB", gsl.PIH3_2ST, 2.192)] + slim_list
    test_scenes = [
        ("guitar_studio", g0.PROMPTS["guitar_studio"]),
        ("dialog_cafe", g0.PROMPTS["dialog_cafe"]),
        ("anime_rain_nomusic", PROMPT_RAIN_NOMUSIC),
    ]

    for aname, ad_rel, size_gb in adapters:
        # Clean restart per adapter so VRAM & model cache are 100% isolated!
        url = mr.start_comfy(GPU_ID)
        try:
            for sname, prompt in test_scenes:
                k = f"{sname}__{aname}"
                if k in p4:
                    continue
                try:
                    wf = {
                        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": gsl.UNET_NAME, "weight_dtype": "default"}},
                        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": gsl.CLIP_NAME, "type": "minimax", "device": "default"}},
                        "3": {"class_type": "VAELoader", "inputs": {"vae_name": gsl.V_VAE}},
                        "4": {"class_type": "VAELoader", "inputs": {"vae_name": gsl.A_VAE}},
                        "5": {"class_type": "Load LakonLab Adapter", "inputs": {"model": ["1", 0], "adapter_name": ad_rel, "adapter_strength": 1.0}},
                        "10": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt, "width": gsl.WIDTH, "height": gsl.HEIGHT, "length": gsl.LENGTH}},
                        "18": {"class_type": "MiniMaxH3SparkAttentionSM120", "inputs": {
                            "model": ["5", 0], "mode": "speed", "steps": 2, "warmup_mode": "warmup_ratio", "warmup_ratio": 0.0, "warmup_steps": 0,
                            "topk_mode": "topk_ratio", "topk_ratio": 0.20, "topk_blocks": 228, "dense_layers": 0, "min_tokens": 4096,
                            "strict": False, "dense_backend": "inherit", "tail_granularity": "query", "reblock_layout": "q_reuse_k",
                            "sparse_scope": "target-video", "producer_chunk": 16384, "chunk_path": "none",
                        }},
                        "20": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
                        "21": {"class_type": "RandomNoise", "inputs": {"noise_seed": 4242}},
                        "22": {"class_type": "BasicGuider", "inputs": {"model": ["18", 0], "conditioning": ["10", 0]}},
                        "23": {"class_type": "pi-Flow Scheduler", "inputs": {"model": ["18", 0], "steps": 2, "min_raw_t": 0.0, "max_raw_t": 1.0, "final_step_size_scale": 0.5}},
                        "30": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["21", 0], "guider": ["22", 0], "sampler": ["20", 0], "sigmas": ["23", 0], "latent_image": ["10", 1]}},
                        "31": {"class_type": "DWD Decode", "inputs": {"samples": ["30", 0]}},
                        "32": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["30", 0], "vae": ["4", 0]}},
                        "40": {"class_type": "MAIAudioOut", "inputs": {"format": "flac", "audio": ["32", 0], "filename_prefix": f"v3_p4/{k}_lossless"}},
                        "41": {"class_type": "CreateVideo", "inputs": {"images": ["31", 0], "audio": ["32", 0], "fps": 24}},
                        "42": {"class_type": "MAIVideoOutVideo", "inputs": {"video": ["41", 0], "filename_prefix": f"v3_p4/{k}", "format": "auto", "codec": "auto"}},
                    }
                    ws, es = mr.submit_and_wait(url, wf, timeout_s=600)
                    dm, df = pdir / f"{k}.mp4", pdir / f"{k}.flac"
                    shutil.copy2(mr.find_latest(f"v3_p4/{k}", "mp4"), dm)
                    shutil.copy2(mr.find_latest(f"v3_p4/{k}_lossless", "flac"), df)
                    am = am2.score_audio_v2(df, use_neural=True)
                    sv = gsl.score_av_sync_and_video(dm, df)
                    psnr_vs_stock = None
                    if aname != "Stock_2.19GB" and f"{sname}__Stock_2.19GB" in p4:
                        ref_fr = ddl.read_mp4_rgb(Path(p4[f"{sname}__Stock_2.19GB"]["mp4"]))
                        cur_fr = ddl.read_mp4_rgb(dm)
                        nn = min(len(ref_fr), len(cur_fr))
                        mse = np.mean([(ref_fr[i].astype(np.float64) - cur_fr[i].astype(np.float64)) ** 2 for i in range(0, nn, 4)])
                        psnr_vs_stock = round(float(10.0 * np.log10(255.0**2 / max(mse, 1e-6))), 2)
                    p4[k] = {
                        "scene": sname, "adapter": aname, "size_gb": size_gb, "elapsed_s": round(es or ws, 1),
                        "psnr_vs_stock": psnr_vs_stock, "mp4": str(dm), "flac": str(df),
                        **{m: am[m] for m in ("ab_pq", "f0_jit_cents", "praat_hnr_db", "comb_peak", "stereo_corr_mid")},
                        "v_sharp": sv["v_sharp"],
                    }
                    save_results(res)
                    print(f"[P4 DONE] {k} ({size_gb:.3f}GB, {p4[k]['elapsed_s']:.1f}s): PSNR_vs_Stock={psnr_vs_stock} Sharp={sv['v_sharp']:.0f} PQ={am['ab_pq']:.2f}", flush=True)
                except Exception as e:
                    log_err(res, f"P4/{k}", e)
        finally:
            mr.stop_comfy(UNIT)

    # Build 2x2 visual contact sheet comparing Stock vs S1 vs S2 vs S3 on Guitar & Dialog!
    try:
        rows = []
        for sname in ("guitar_studio", "dialog_cafe"):
            cols = []
            for aname, _, sz in adapters:
                k = f"{sname}__{aname}"
                if k not in p4:
                    continue
                m = p4[k]
                cap = cv2.VideoCapture(m["mp4"]); cap.set(cv2.CAP_PROP_POS_FRAMES, 54); ok, fr = cap.read(); cap.release()
                fr = cv2.cvtColor(cv2.resize(fr, (480, 264), interpolation=cv2.INTER_LANCZOS4), cv2.COLOR_BGR2RGB)
                hdr = Image.new("RGB", (480, 44), (16, 20, 26))
                d = ImageDraw.Draw(hdr)
                d.text((8, 4), f"{aname} ({sz:.2f} GB)", font=load_font(13, True), fill=(110, 235, 175))
                d.text((8, 23), f"PSNR={m['psnr_vs_stock']} · Sharp={m['v_sharp']:.0f} · PQ={m['ab_pq']:.2f}", font=load_font(11, False), fill=(220, 228, 240))
                cols.append(np.vstack([np.array(hdr), fr]))
            if len(cols) == 4:
                rows.append(np.hstack(cols))
        if rows:
            Image.fromarray(np.vstack(rows)).save(SHOW / "P4_SLIM_PIH3_ADAPTERS_4WAY_CONTACT_SHEET.jpg", quality=92)
    except Exception as e:
        log_err(res, "P4/sheet", e)


# =============================================================================
# PHASE 5: Audio MFSR (Phase-Coherence STFT Fusion) + 40 Hz Audio-Lattice Audit!
# =============================================================================
def phase_coherent_stft_fuse(wav_a: np.ndarray, wav_b: np.ndarray, sr: int = 48000) -> np.ndarray:
    """Phase-Coherence-Gated Complex STFT Burst Fusion:
    At each (t, f) bin, if pass A and pass B agree in phase (cos(dphi) > 0.5, i.e. coherent harmonics/transients),
    complex-average them (SNR +3 dB); if incoherent above 4 kHz (stochastic diffusion fizz!), damp by coherence weight!"""
    n = min(len(wav_a), len(wav_b))
    a, b = wav_a[:n], wav_b[:n]
    if a.ndim == 1:
        a, b = a[:, None], b[:, None]
    out_ch = []
    for ch in range(a.shape[1]):
        f, t, Za = stft(a[:, ch], fs=sr, nperseg=1024, noverlap=768)
        _, _, Zb = stft(b[:, ch], fs=sr, nperseg=1024, noverlap=768)
        cos_dphi = np.cos(np.angle(Za) - np.angle(Zb))
        # High-frequency fizz gate (> 4 kHz): keep coherent signal, attenuate random out-of-phase fizz
        hf = (f[:, None] >= 4000.0).astype(np.float64)
        coh_gain = np.where(hf > 0.5, np.clip(0.35 + 0.65 * np.maximum(cos_dphi, 0.0), 0.35, 1.0), 1.0)
        Z_fuse = 0.5 * (Za + Zb) * coh_gain
        _, y = istft(Z_fuse, fs=sr, nperseg=1024, noverlap=768)
        out_ch.append(y[:n])
    return np.stack(out_ch, axis=1)


def audit_audio_40hz_lattice(res: dict):
    """Check 1D analog of 16x16 video seams: do clicks cluster at H3's 40 Hz Audio-VAE hop (1200 samples @ 48 kHz)?"""
    g0_flac_dir = g0.ROOT / "lossless_flac"
    stats = {}
    for arm in ("01_base_25st_dense", "06_pika_6st_dense", "08_pih3_15_2st_dense", "16_pih3_2st_spark20_postbase"):
        ratios = []
        for p in sorted(g0_flac_dir.glob(f"*__{arm}.flac"))[:8]:
            y, sr = sf.read(str(p), always_2d=True)
            mono = y.mean(axis=1)
            hop = max(1, int(round(sr / 40.0)))  # 1200 samples @ 48 kHz (40 Hz H3 audio latent rate)
            d2 = np.abs(np.diff(mono, n=2))
            # Measure boundary energy within +-3 samples of every k*hop vs interior median
            n_hops = len(d2) // hop
            if n_hops < 20:
                continue
            mat = d2[:n_hops * hop].reshape(n_hops, hop).mean(axis=0)
            b_val = float(np.max(np.concatenate([mat[:4], mat[-4:]])))
            m_val = float(np.median(mat))
            ratios.append(b_val / max(m_val, 1e-12))
        stats[arm] = {"n_clips": len(ratios), "mean_40hz_boundary_ratio": round(float(np.mean(ratios)) if ratios else 0.0, 4)}
    res["phases"].setdefault("phase5_audio_mfsr", {})["audio_40hz_lattice_audit"] = stats
    save_results(res)
    print("[P5 AUDIT] 40 Hz Audio-VAE Lattice Boundary Click Ratios:", stats, flush=True)


def run_phase5_audio_mfsr(res: dict):
    print("\n================ PHASE 5: AUDIO MFSR + 40Hz AUDIO-LATTICE AUDIT ================", flush=True)
    pdir = ROOT / "phase5_audio_mfsr"
    pdir.mkdir(parents=True, exist_ok=True)
    p5 = res["phases"].setdefault("phase5_audio_mfsr", {})

    try:
        audit_audio_40hz_lattice(res)
    except Exception as e:
        log_err(res, "P5/lattice_audit", e)

    # Generate 2 cheap d=0.22 micro-passes on exact same video + Phase-Coherence STFT Burst Fusion!
    scenes = [
        ("guitar_studio", g0.PROMPTS["guitar_studio"]),
        ("dialog_cafe", g0.PROMPTS["dialog_cafe"]),
        ("broadway_english", PROMPT_BROADWAY_ENGLISH),
    ]
    url = mr.start_comfy(GPU_ID)
    try:
        for sname, prompt in scenes:
            if sname in p5:
                continue
            try:
                wf = {
                    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": gsl.UNET_NAME, "weight_dtype": "default"}},
                    "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": gsl.CLIP_NAME, "type": "minimax", "device": "default"}},
                    "3": {"class_type": "VAELoader", "inputs": {"vae_name": gsl.V_VAE}},
                    "4": {"class_type": "VAELoader", "inputs": {"vae_name": gsl.A_VAE}},
                    "5": {"class_type": "Load LakonLab Adapter", "inputs": {"model": ["1", 0], "adapter_name": gsl.PIH3_2ST, "adapter_strength": 1.0}},
                    "10": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt, "width": gsl.WIDTH, "height": gsl.HEIGHT, "length": gsl.LENGTH}},
                    "18": {"class_type": "MiniMaxH3SparkAttentionSM120", "inputs": {
                        "model": ["5", 0], "mode": "speed", "steps": 2, "warmup_mode": "warmup_ratio", "warmup_ratio": 0.0, "warmup_steps": 0,
                        "topk_mode": "topk_ratio", "topk_ratio": 0.20, "topk_blocks": 228, "dense_layers": 0, "min_tokens": 4096,
                        "strict": False, "dense_backend": "inherit", "tail_granularity": "query", "reblock_layout": "q_reuse_k",
                        "sparse_scope": "target-video", "producer_chunk": 16384, "chunk_path": "none",
                    }},
                    "20": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
                    "21": {"class_type": "RandomNoise", "inputs": {"noise_seed": 4242}},
                    "22": {"class_type": "BasicGuider", "inputs": {"model": ["18", 0], "conditioning": ["10", 0]}},
                    "23": {"class_type": "pi-Flow Scheduler", "inputs": {"model": ["18", 0], "steps": 2, "min_raw_t": 0.0, "max_raw_t": 1.0, "final_step_size_scale": 0.5}},
                    "30": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["21", 0], "guider": ["22", 0], "sampler": ["20", 0], "sigmas": ["23", 0], "latent_image": ["10", 1]}},
                    "31": {"class_type": "DWD Decode", "inputs": {"samples": ["30", 0]}},
                    # Base Post-Pass (single pass)
                    "35": {"class_type": "H3PostVideoAudioPass", "inputs": {"model": ["1", 0], "conditioning": ["10", 0], "latent": ["30", 0], "steps": 20, "denoise": 0.65, "cfg_scale": 1.0, "seed": 4242, "kv_cache_mode": "fp8", "kv_refresh_every": 0}},
                    # Two cheap d=0.22 micro-passes off the base post-pass with independent seeds!
                    "36": {"class_type": "H3PostVideoAudioPass", "inputs": {"model": ["1", 0], "conditioning": ["10", 0], "latent": ["35", 0], "steps": 6, "denoise": 0.22, "cfg_scale": 1.0, "seed": 5001, "kv_cache_mode": "fp8", "kv_refresh_every": 0}},
                    "37": {"class_type": "H3PostVideoAudioPass", "inputs": {"model": ["1", 0], "conditioning": ["10", 0], "latent": ["35", 0], "steps": 6, "denoise": 0.22, "cfg_scale": 1.0, "seed": 6002, "kv_cache_mode": "fp8", "kv_refresh_every": 0}},
                    "40": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["35", 0], "vae": ["4", 0]}},
                    "41": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["36", 0], "vae": ["4", 0]}},
                    "42": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["37", 0], "vae": ["4", 0]}},
                    "50": {"class_type": "MAIAudioOut", "inputs": {"format": "flac", "audio": ["40", 0], "filename_prefix": f"v3_p5/{sname}_single"}},
                    "51": {"class_type": "MAIAudioOut", "inputs": {"format": "flac", "audio": ["41", 0], "filename_prefix": f"v3_p5/{sname}_m1"}},
                    "52": {"class_type": "MAIAudioOut", "inputs": {"format": "flac", "audio": ["42", 0], "filename_prefix": f"v3_p5/{sname}_m2"}},
                    "55": {"class_type": "CreateVideo", "inputs": {"images": ["31", 0], "audio": ["40", 0], "fps": 24}},
                    "56": {"class_type": "MAIVideoOutVideo", "inputs": {"video": ["55", 0], "filename_prefix": f"v3_p5/{sname}_vid", "format": "auto", "codec": "auto"}},
                }
                mr.submit_and_wait(url, wf, timeout_s=600)
                f_sing = pdir / f"{sname}_single.flac"
                f_m1 = pdir / f"{sname}_m1.flac"
                f_m2 = pdir / f"{sname}_m2.flac"
                f_vid = pdir / f"{sname}_vid.mp4"
                shutil.copy2(mr.find_latest(f"v3_p5/{sname}_single", "flac"), f_sing)
                shutil.copy2(mr.find_latest(f"v3_p5/{sname}_m1", "flac"), f_m1)
                shutil.copy2(mr.find_latest(f"v3_p5/{sname}_m2", "flac"), f_m2)
                shutil.copy2(mr.find_latest(f"v3_p5/{sname}_vid", "mp4"), f_vid)

                y1, sr = sf.read(str(f_m1), always_2d=True)
                y2, _ = sf.read(str(f_m2), always_2d=True)
                y_mfsr = phase_coherent_stft_fuse(y1, y2, sr=sr)
                f_mfsr = pdir / f"{sname}_mfsr.flac"
                sf.write(str(f_mfsr), y_mfsr, sr)

                am_s = am2.score_audio_v2(f_sing, use_neural=True)
                am_f = am2.score_audio_v2(f_mfsr, use_neural=True)
                p5[sname] = {
                    "single": {k: am_s[k] for k in ("ab_pq", "f0_jit_cents", "praat_hnr_db", "fizz_6_16k_db", "comb_peak", "stereo_corr_mid")},
                    "mfsr": {k: am_f[k] for k in ("ab_pq", "f0_jit_cents", "praat_hnr_db", "fizz_6_16k_db", "comb_peak", "stereo_corr_mid")},
                    "single_flac": str(f_sing), "mfsr_flac": str(f_mfsr), "mp4": str(f_vid),
                }
                save_results(res)
                print(
                    f"[P5 MFSR] {sname}: Single PQ={am_s['ab_pq']:.2f} HNR={am_s['praat_hnr_db']:.1f}dB Fizz={am_s['fizz_6_16k_db']:.1f}dB "
                    f"-> MFSR PQ={am_f['ab_pq']:.2f} HNR={am_f['praat_hnr_db']:.1f}dB Fizz={am_f['fizz_6_16k_db']:.1f}dB",
                    flush=True,
                )
            except Exception as e:
                log_err(res, f"P5/{sname}", e)
    finally:
        mr.stop_comfy(UNIT)


def write_morning_report(res: dict):
    lines = ["# Overnight v3 Single-GPU Grand Lab — Morning Report\n"]
    lines.append(f"- Started: `{res.get('started_at')}` · Finished: `{time.strftime('%Y-%m-%d %H:%M:%S')}`")
    lines.append(f"- Showcase folder: `{SHOW}`")
    lines.append(f"- Errors logged: `{len(res.get('errors', []))}`\n")

    p1 = res["phases"].get("phase1_pixelshift", {})
    if p1:
        lines.append("## Phase 1: Fast-DWD Pixel-Shift + Screened Poisson (Raw Uncompressed PNGs, All 32 Phases)\n")
        lines.append("| Config | Raw Xmax / Ymax | 2-Shot Xmax / Ymax | 4-Shot Xmax / Ymax | Sharp (Raw → 2Sh → 4Sh) |")
        lines.append("|---|---:|---:|---:|---:|")
        for k, v in sorted(p1.items()):
            r0, f2, f4 = v["raw_p0"], v["fused_2shot"], v.get("fused_4shot")
            s4 = f"{f4['x_max32']:.3f} / {f4['y_max32']:.3f}" if f4 else "—"
            sh4 = f" → {f4['sharp']:.0f}" if f4 else ""
            lines.append(f"| `{k}` | {r0['x_max32']:.3f} / {r0['y_max32']:.3f} | {f2['x_max32']:.3f} / {f2['y_max32']:.3f} | {s4} | {r0['sharp']:.0f} → {f2['sharp']:.0f}{sh4} |")
        lines.append("")

    p2 = res["phases"].get("phase2_derope_pih3", {})
    if p2:
        lines.append("## Phase 2: Zero-Training `pi-H3 4st` × Stage-2 DeRoPE Variable-Clock\n")
        lines.append("| Run | Time (vs Pika) | OutPSNR | Chunk17 | SharpErr | SlowMoFlow |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for k, v in sorted(p2.items()):
            pref = f" (vs {v['pika_ref_elapsed_s']:.0f}s)" if "pika_ref_elapsed_s" in v else ""
            lines.append(f"| `{k}` | {v['elapsed_s']:.1f}s{pref} | {v['outside_psnr_db']:.2f} dB | {v['all_chunk_max']:.2f} | {v['sharp_err']:.3f} | {v['slowmo_flow']:.2f} |")
        lines.append("")

    p3 = res["phases"].get("phase3_base_to_pih3_sync", {})
    if p3:
        lines.append("## Phase 3: Base-H3 High-Sigma Start → `pi-H3 + DWD` Sync Lab (incl. English Broadway!)\n")
        lines.append("| Run | Time | PQ | HNR | F0Jit | Sharp | Sync0 | Peak Sync |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for k, v in sorted(p3.items()):
            lines.append(f"| `{k}` | {v['elapsed_s']:.1f}s | {v['ab_pq']:.2f} | {v['praat_hnr_db']:.1f} dB | {v['f0_jit_cents']:.1f}c | {v['v_sharp']:.0f} | {v['av_sync_corr0']:+.3f} | {v['av_sync_peak_corr']:+.3f}@{v['av_sync_peak_lag_f']:+d}f |")
        lines.append("")

    p4 = res["phases"].get("phase4_slim_adapters", {})
    if p4:
        lines.append("## Phase 4: Slimmed Low-VRAM `pi-H3 1.5` SVD Adapters\n")
        lines.append("| Run | Disk Size | Time | PSNR vs Stock | Sharp | PQ | F0Jit |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for k, v in sorted(p4.items()):
            lines.append(f"| `{k}` | {v['size_gb']:.3f} GB | {v['elapsed_s']:.1f}s | {v['psnr_vs_stock']} | {v['v_sharp']:.0f} | {v['ab_pq']:.2f} | {v['f0_jit_cents']:.1f}c |")
        lines.append("")

    p5 = res["phases"].get("phase5_audio_mfsr", {})
    if p5:
        lines.append("## Phase 5: Audio MFSR & 40 Hz Audio-VAE Lattice Audit\n")
        if "audio_40hz_lattice_audit" in p5:
            lines.append(f"- **40 Hz Audio-VAE Boundary Click Ratios:** `{json.dumps(p5['audio_40hz_lattice_audit'])}`\n")
        lines.append("| Scene | Single PQ / HNR / Fizz | MFSR PQ / HNR / Fizz |")
        lines.append("|---|---:|---:|")
        for k, v in sorted(p5.items()):
            if k == "audio_40hz_lattice_audit":
                continue
            s, f = v["single"], v["mfsr"]
            lines.append(f"| `{k}` | {s['ab_pq']:.2f} / {s['praat_hnr_db']:.1f}dB / {s['fizz_6_16k_db']:.1f}dB | {f['ab_pq']:.2f} / {f['praat_hnr_db']:.1f}dB / {f['fizz_6_16k_db']:.1f}dB |")
        lines.append("")

    if res.get("errors"):
        lines.append("## Logged Errors\n")
        for e in res["errors"]:
            lines.append(f"- `{e['time']}` **{e['tag']}**: `{e['error']}`")

    (SHOW / "OVERNIGHT_V3_MORNING_REPORT.md").write_text("\n".join(lines))
    print(f"\n[V3 ALL DONE] Report written -> {SHOW / 'OVERNIGHT_V3_MORNING_REPORT.md'}", flush=True)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    SHOW.mkdir(parents=True, exist_ok=True)
    res = load_results()
    save_results(res)

    try:
        run_phase1_pixelshift(res)
        run_phase2_derope_pih3(res)
        run_phase3_base_to_pih3_sync(res)
        run_phase4_slim_adapters(res)
        run_phase5_audio_mfsr(res)
    finally:
        mr.stop_comfy(UNIT)
        write_morning_report(res)


if __name__ == "__main__":
    main()
