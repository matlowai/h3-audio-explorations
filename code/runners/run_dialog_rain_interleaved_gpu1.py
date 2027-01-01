#!/usr/bin/env python3
"""run_dialog_rain_interleaved_gpu1.py — GPU 1 Native-720p 2-Step Interleaved Lab for:
  1) dialog_cafe (exact GPU 0 prompt & seed 4242) -> I4 (trajectory_lock) + I5 (clean_pin_audio t_a=1.0)
  2) action_blade_rain with official `overall_soundscape:` + `non_diegetic_music: N/A` (footsteps, rain,
     heavy running breath, wind rushing past, zero hallucinated soundtrack) -> 2st Raw, I4, I5_CleanPin!
"""
from __future__ import annotations

import json
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audio_meter_v2 as am2
import overnight_gpu0_audio_oracle as g0
import run_guitar_sync_lab as gsl

ROOT = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/overnight_v2/dialog_rain_interleaved_lab")

PROMPT_DIALOG = g0.PROMPTS["dialog_cafe"]

PROMPT_RAIN_NOMUSIC = (
    "integrated_multimodal_description: [Shot 1] Anime cinematic action, dynamic tracking shot of a stylish young "
    "cyber-kunoichi in a sleek dark bodysuit sprinting across a rain-slicked neon Tokyo rooftop and unsheathing a "
    "glowing katana into a fast sweeping slash, rainwater spraying off her boots as she breathes hard mid-sprint.\n\n"
    "overall_soundscape: Rapid wet footsteps splashing through rooftop puddles, steady pouring rainfall, heavy "
    "breathless panting while running, wind rushing past the camera, sharp cloth rustle, crisp metallic blade ring, "
    "and distant low rumble of thunder in wide natural stereo.\n\n"
    "non_diegetic_music: N/A"
)


def build_wf(prompt: str, mode: str, prefix: str, clean_pin: bool = False) -> dict:
    """mode: 'raw_2st' or 'interleaved_2st'."""
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": gsl.UNET_NAME, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": gsl.CLIP_NAME, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": gsl.V_VAE}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": gsl.A_VAE}},
        "5": {"class_type": "Load LakonLab Adapter", "inputs": {
            "model": ["1", 0], "adapter_name": gsl.PIH3_2ST, "adapter_strength": 1.0,
        }},
        "10": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
            "clip": ["2", 0], "vae": ["3", 0], "prompt": prompt,
            "width": gsl.WIDTH, "height": gsl.HEIGHT, "length": gsl.LENGTH,
        }},
        "18": {"class_type": "MiniMaxH3SparkAttentionSM120", "inputs": {
            "model": ["5", 0], "mode": "speed", "steps": 2,
            "warmup_mode": "warmup_ratio", "warmup_ratio": 0.0, "warmup_steps": 0,
            "topk_mode": "topk_ratio", "topk_ratio": 0.20, "topk_blocks": 228,
            "dense_layers": 0, "min_tokens": 4096, "strict": False,
            "dense_backend": "inherit", "tail_granularity": "query",
            "reblock_layout": "q_reuse_k", "sparse_scope": "target-video",
            "producer_chunk": 16384, "chunk_path": "none",
        }},
        "21": {"class_type": "RandomNoise", "inputs": {"noise_seed": gsl.SEED}},
        "22": {"class_type": "BasicGuider", "inputs": {"model": ["18", 0], "conditioning": ["10", 0]}},
        "23": {"class_type": "pi-Flow Scheduler", "inputs": {
            "model": ["18", 0], "steps": 2, "min_raw_t": 0.0, "max_raw_t": 1.0, "final_step_size_scale": 0.5,
        }},
        "30": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["21", 0], "guider": ["22", 0], "sampler": ["20", 0],
            "sigmas": ["23", 0], "latent_image": ["10", 1],
        }},
        "31": {"class_type": "DWD Decode", "inputs": {"samples": ["30", 0]}},
        "32": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["30", 0], "vae": ["4", 0]}},
        "40": {"class_type": "MAIAudioOut", "inputs": {"format": "flac", "audio": ["32", 0], "filename_prefix": f"{prefix}_lossless"}},
        "41": {"class_type": "CreateVideo", "inputs": {"images": ["31", 0], "audio": ["32", 0], "fps": 24}},
        "42": {"class_type": "MAIVideoOutVideo", "inputs": {"video": ["41", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}},
    }
    if mode == "raw_2st":
        wf["20"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}}
    else:
        wf["20"] = {"class_type": "H3InterleavedAudioLeadSampler", "inputs": {
            "base_model": ["1", 0],
            "conditioning": ["10", 0],
            "pivot_schedule": "0:14:1.0",
            "final_polish_steps": 6,
            "final_polish_denoise": 0.35,
            "clean_pin_audio": bool(clean_pin),
        }}
    return wf


RUNS = [
    {"id": "D_I4_2st_Interleaved", "scene": "dialog_cafe", "prompt": PROMPT_DIALOG, "mode": "interleaved_2st", "clean_pin": False,
     "label": "Dialog: Native-720p 2st Interleaved (Step0 14st + 6st Polish)"},
    {"id": "D_I5_2st_CleanPin", "scene": "dialog_cafe", "prompt": PROMPT_DIALOG, "mode": "interleaved_2st", "clean_pin": True,
     "label": "Dialog: Native-720p 2st Interleaved + Clean-Pin Audio (t_a=1.0)"},
    {"id": "R_NoMusic_2st_Raw", "scene": "rain_nomusic", "prompt": PROMPT_RAIN_NOMUSIC, "mode": "raw_2st", "clean_pin": False,
     "label": "Rain Run (No Music): pi-H3 2st Spark20 Raw"},
    {"id": "R_NoMusic_I4_2st_Interleaved", "scene": "rain_nomusic", "prompt": PROMPT_RAIN_NOMUSIC, "mode": "interleaved_2st", "clean_pin": False,
     "label": "Rain Run (No Music): Native-720p 2st Interleaved"},
    {"id": "R_NoMusic_I5_2st_CleanPin", "scene": "rain_nomusic", "prompt": PROMPT_RAIN_NOMUSIC, "mode": "interleaved_2st", "clean_pin": True,
     "label": "Rain Run (No Music): Native-720p 2st Interleaved + Clean-Pin (t_a=1.0)"},
]


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    res_path = ROOT / "results_dialog_rain_interleaved.json"
    results = {}

    gsl.start_comfy()
    try:
        with urllib.request.urlopen(f"{gsl.URL}/object_info/H3InterleavedAudioLeadSampler", timeout=5) as r:
            info = json.loads(r.read().decode())
            assert "clean_pin_audio" in info["H3InterleavedAudioLeadSampler"]["input"].get("optional", {})
        print("[GPU1-DR] H3InterleavedAudioLeadSampler (with clean_pin_audio) verified online!", flush=True)

        for arm in RUNS:
            aid = arm["id"]
            prefix = f"g1_dr/{aid}"
            print(f"[GPU1-DR RUN] {aid} ...", flush=True)
            wf = build_wf(arm["prompt"], arm["mode"], prefix, clean_pin=arm["clean_pin"])
            dt = gsl.submit_and_wait(wf, timeout_s=600)
            mp4 = gsl.find_latest(prefix, "mp4")
            flac = gsl.find_latest(f"{prefix}_lossless", "flac")
            dst_mp4 = ROOT / f"{aid}.mp4"
            dst_flac = ROOT / f"{aid}.flac"
            shutil.copy2(mp4, dst_mp4)
            shutil.copy2(flac, dst_flac)

            am = am2.score_audio_v2(dst_flac, use_neural=True)
            sv = gsl.score_av_sync_and_video(dst_mp4, dst_flac)
            results[aid] = {
                "scene": arm["scene"],
                "label": arm["label"],
                "elapsed_s": round(dt, 1),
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
                f"[GPU1-DR DONE] {aid} ({dt:.1f}s): PQ={am['ab_pq']:.2f} F0={am['f0_jit_cents']:.1f}c "
                f"HNR={am['praat_hnr_db']:.1f}dB Comb={am['comb_peak']:.2f} St={am['stereo_corr_mid']:.2f} "
                f"sharp={sv['v_sharp']:.1f} sync0={sv['av_sync_corr0']:+.3f} peak={sv['av_sync_peak_corr']:+.3f}@{sv['av_sync_peak_lag_f']:+d}f",
                flush=True,
            )
    finally:
        gsl.stop_comfy()
        print("[GPU1-DR] GPU 1 isolated ComfyUI cleanly stopped.", flush=True)


if __name__ == "__main__":
    main()
