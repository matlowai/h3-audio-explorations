#!/usr/bin/env python3
"""run_native720_interleaved_lab.py — GPU 1 Native-720p Front-Loaded Interleaved Audio-Lead Shootout.

Tests 4 native-720p interleaved schedules (ZERO low-res draft — 100% 1280x704 the whole way!)
on guitar_studio__s4242, scoring audio_meter_v2 + video sharpness + A/V pick-onset cross-correlation!
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audio_meter_v2 as am2
import run_guitar_sync_lab as gsl

ROOT = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/overnight_v2/guitar_av_sync_lab/native720_interleaved")


def build_interleaved_wf(arm: dict, prefix: str) -> dict:
    ad = gsl.PIH3_2ST if arm["kind"] == "pih3_2" else gsl.PIH3_4ST
    n_st = 2 if arm["kind"] == "pih3_2" else 4
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": gsl.UNET_NAME, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": gsl.CLIP_NAME, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": gsl.V_VAE}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": gsl.A_VAE}},
        "5": {"class_type": "Load LakonLab Adapter", "inputs": {
            "model": ["1", 0], "adapter_name": ad, "adapter_strength": 1.0,
        }},
        "10": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
            "clip": ["2", 0], "vae": ["3", 0], "prompt": gsl.PROMPT,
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
        "20": {"class_type": "H3InterleavedAudioLeadSampler", "inputs": {
            "base_model": ["1", 0],
            "conditioning": ["10", 0],
            "pivot_schedule": arm["pivots"],
            "final_polish_steps": int(arm["polish_steps"]),
            "final_polish_denoise": float(arm["polish_denoise"]),
        }},
        "21": {"class_type": "RandomNoise", "inputs": {"noise_seed": gsl.SEED}},
        "22": {"class_type": "BasicGuider", "inputs": {"model": ["18", 0], "conditioning": ["10", 0]}},
        "23": {"class_type": "pi-Flow Scheduler", "inputs": {
            "model": ["18", 0], "steps": n_st, "min_raw_t": 0.0, "max_raw_t": 1.0, "final_step_size_scale": 0.5,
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
    return wf


ARMS = [
    {"id": "I1_720p_4st_SinglePivot_Step0", "kind": "pih3_4", "pivots": "0:14:1.0", "polish_steps": 6, "polish_denoise": 0.35, "label": "Native 720p 4st: Front-Load Step0 (14st) + Polish (6st)"},
    {"id": "I2_720p_4st_DoublePivot_HeavyFront", "kind": "pih3_4", "pivots": "0:12:1.0,1:8:0.55", "polish_steps": 6, "polish_denoise": 0.30, "label": "Native 720p 4st: Heavy Front-Load Step0+Step1 (12+8st) + Polish (6st)"},
    {"id": "I3_720p_4st_Step1Pivot", "kind": "pih3_4", "pivots": "1:14:0.85", "polish_steps": 6, "polish_denoise": 0.35, "label": "Native 720p 4st: Step1 Pivot (14st d=0.85) + Polish (6st)"},
    {"id": "I4_720p_2st_SinglePivot_Step0", "kind": "pih3_2", "pivots": "0:14:1.0", "polish_steps": 6, "polish_denoise": 0.35, "label": "Native 720p 2st: Ultra-Fast Front-Load Step0 (14st) + Polish (6st)"},
]


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    res_path = ROOT / "results_native720_interleaved.json"
    results = {}

    gsl.start_comfy()
    try:
        # Verify our new standalone node loaded cleanly
        with urllib.request.urlopen(f"{gsl.URL}/object_info/H3InterleavedAudioLeadSampler", timeout=5) as r:
            assert r.status == 200
        print("[GPU1-INT] H3InterleavedAudioLeadSampler verified online!", flush=True)

        for arm in ARMS:
            aid = arm["id"]
            prefix = f"g1_int/{aid}"
            print(f"[GPU1-INT RUN] {aid} ...", flush=True)
            wf = build_interleaved_wf(arm, prefix)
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
                "label": arm["label"], "elapsed_s": round(dt, 1),
                "ab_pq": am["ab_pq"], "ab_ce": am["ab_ce"],
                "f0_jit_cents": am["f0_jit_cents"],
                "praat_hnr_db": am["praat_hnr_db"],
                "comb_peak": am["comb_peak"],
                "stereo_corr_mid": am["stereo_corr_mid"],
                "mp4": str(dst_mp4), "flac": str(dst_flac), **sv,
            }
            res_path.write_text(json.dumps(results, indent=2))
            print(
                f"[GPU1-INT DONE] {aid} ({dt:.1f}s): PQ={am['ab_pq']:.2f} F0={am['f0_jit_cents']:.1f}c "
                f"HNR={am['praat_hnr_db']:.1f}dB Comb={am['comb_peak']:.2f} St={am['stereo_corr_mid']:.2f} "
                f"sharp={sv['v_sharp']} sync0={sv['av_sync_corr0']} peak={sv['av_sync_peak_corr']}@lag{sv['av_sync_peak_lag_f']}",
                flush=True,
            )
    finally:
        gsl.stop_comfy()
    print(f"[GPU1-INT] COMPLETE -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
