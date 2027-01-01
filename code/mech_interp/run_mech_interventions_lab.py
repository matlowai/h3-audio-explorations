#!/usr/bin/env python3
"""run_mech_interventions_lab.py — Step 4: Atlas-Guided Zero-Backprop 2-Step Intervention Shootout.

Fits strictly Leave-One-Scene-Out (LOSO) OOD DeTangle Ch-Affine & Plato's Key Procrustes k=64
transforms from all available X-Ray scenes EXCLUDING the target test scene, then benchmarks
9 controlled causal arms on native 720p (1280x704 x 124f, Seed 4242) pi-H3 1.5 2-Step + Spark20 + DWD:

  I0_Raw_2st_Spark20               : Control baseline (~16s warm)
  I1_DeTangle_ChAffine_b48_49      : 43 KB OOD per-channel affine at b48 & b49 (~16s, +0.0s!)
  I2_PlatosKey_Procrustes_b48_49   : OOD Orthogonal Procrustes k=64 at b48 & b49 (~16s, +0.0s!)
  I3_BaseTailShield_b46_49         : True Base-H3 blocks 46..49 + final_layer on audio (~19s, +3s!)
  I4_BaseTailShield_b32_49         : Full hotspot Base-H3 blocks 32..49 on audio (~25s, +9s!)
  I5_SyncLoop_b16_36_BaseTail46_NG : 2x Sync-band (16..36) audio loops + Base b46..49 + 40Hz N-gram (~22s!)
  I6_40Hz_NGram_Smooth_022         : Zero-cost 40 Hz bilateral 3-gram latent filter (~16s, +0.0s!)
  I7_SplitStep0_AudioLead_Geo_V2A  : Step0 layout -> Base 14st audio -> rewind video to sigma=1.0
                                     + Geodesic audio + 1.35x V<-A sync-head boost + 6st polish (~42s!)
  I8_SplitStep0_AudioLead_Pin_V2A  : Same with native clean_pin (t_a=1.0) + 1.35x V<-A boost (~42s!)

Automatically renders mandatory full-brightness 3-way [1. 2-Step Raw | 2. Candidate | 3. GOLD Base-25]
Discord-ready (<9.5 MB) comparison videos for every standout candidate!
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

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audio_meter_v2 as am2
import overnight_gpu0_audio_oracle as g0
import overnight_v3_single_gpu as ov3
import run_guitar_sync_lab as gsl
import run_mech_interp_xray as mix

XRAY_ROOT = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/mech_interp_xray")
OUT_ROOT = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/mech_interp_interventions")
ALL_XRAY_SCENES = ["guitar_studio", "dialog_cafe", "broadway_english", "action_blade_rain"]
SEED = 4242
WIDTH, HEIGHT, LENGTH = 1280, 704, 124


def fit_loso_platos_key_files(target_scene: str, out_dir: Path) -> tuple[Path, Path]:
    """Fit strictly Leave-One-Scene-Out OOD Ch-Affine & Procrustes k=64 for blocks [48, 49] (and [47, 48, 49])."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_scenes = []
    for sc in ALL_XRAY_SCENES:
        if sc == target_scene:
            continue
        p2 = XRAY_ROOT / sc / "piH3_2st_Dense" / "piH3_2st_Dense_tensors.pt"
        pg = XRAY_ROOT / sc / "Base_25st_Dense" / "Base_25st_Dense_tensors.pt"
        if p2.exists() and pg.exists():
            train_scenes.append(sc)
    assert train_scenes, f"No LOSO training scenes found for {target_scene}!"
    print(f"[LOSO FIT] Target={target_scene} <- fitting strictly OOD on {train_scenes}", flush=True)

    ch_affine_map: dict[int, dict[int, dict]] = {0: {}, 1: {}}
    procrustes_map: dict[int, dict[int, dict]] = {0: {}, 1: {}}

    # Load all training snapshots once
    loaded = {}
    for sc in train_scenes:
        loaded[sc] = (
            torch.load(XRAY_ROOT / sc / "piH3_2st_Dense" / "piH3_2st_Dense_tensors.pt", map_location="cpu", weights_only=False)["snapshots"],
            torch.load(XRAY_ROOT / sc / "Base_25st_Dense" / "Base_25st_Dense_tensors.pt", map_location="cpu", weights_only=False)["snapshots"],
        )

    for step_idx in (0, 1):
        for b in (48, 49):
            xs, ys = [], []
            for sc in train_scenes:
                s2_list, sg_list = loaded[sc]
                c_s = s2_list[step_idx]
                g_s = min(sg_list, key=lambda gs: abs(float(gs["sigma"]) - float(c_s["sigma"])))
                if b in c_s["h_aud"] and b in g_s["h_aud"]:
                    xs.append(c_s["h_aud"][b].float())
                    ys.append(g_s["h_aud"][b].float())
            X = torch.cat(xs, dim=0)
            Y = torch.cat(ys, dim=0)
            mx = X.mean(dim=0, keepdim=True)
            my = Y.mean(dim=0, keepdim=True)
            Xc = X - mx
            Yc = Y - my

            # 1. DeTangle Per-Channel Affine Ridge (43 KB/block!)
            vx = (Xc * Xc).sum(dim=0)
            cxy = (Xc * Yc).sum(dim=0)
            lam = 0.25 * float(vx.median().item()) + 1e-6
            sc_vec = (cxy / (vx + lam)).clamp(-2.0, 3.0).unsqueeze(0)
            ch_affine_map[step_idx][b] = {"mode": "ch_affine", "mx": mx, "my": my, "scale": sc_vec}

            # 2. Plato's Key Orthogonal Procrustes k=64 in joint PCA basis
            k = min(64, Xc.shape[0] - 2, Xc.shape[1])
            _, _, Vh = torch.linalg.svd(torch.cat([Xc, Yc], dim=0), full_matrices=False)
            Q = Vh[:k].T.contiguous()
            Zx = Xc @ Q
            Zy = Yc @ Q
            U, S, Vt = torch.linalg.svd(Zx.T @ Zy, full_matrices=False)
            R = (U @ Vt).contiguous()
            alpha_s = float(S.sum().item() / ((Zx * Zx).sum().item() + 1e-8))
            procrustes_map[step_idx][b] = {
                "mode": "procrustes", "mx": mx, "my": my, "Q": Q, "R": R, "alpha_s": alpha_s,
            }

    p_ch = out_dir / f"loso_ch_affine_for_{target_scene}.pt"
    p_pk = out_dir / f"loso_procrustes64_for_{target_scene}.pt"
    torch.save(ch_affine_map, p_ch)
    torch.save(procrustes_map, p_pk)
    return p_ch, p_pk


def build_arm_wf(prompt: str, arm: dict, seed: int, prefix: str, p_ch: Path, p_pk: Path) -> dict:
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
            "width": WIDTH, "height": HEIGHT, "length": LENGTH,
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
        "20": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "21": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "22": {"class_type": "BasicGuider", "inputs": {"model": ["18", 0], "conditioning": ["10", 0]}},
        "23": {"class_type": "pi-Flow Scheduler", "inputs": {
            "model": ["18", 0], "steps": 2, "min_raw_t": 0.0, "max_raw_t": 1.0, "final_step_size_scale": 0.5,
        }},
    }

    int_cfg = dict(arm.get("cfg", {}))
    if int_cfg:
        if int_cfg.get("pk_kind") == "ch_affine":
            int_cfg["platos_key_path"] = str(p_ch)
        elif int_cfg.get("pk_kind") == "procrustes":
            int_cfg["platos_key_path"] = str(p_pk)
        int_cfg.pop("pk_kind", None)
        inputs = {
            "sampler": ["20", 0],
            "base_model": ["1", 0],
            "conditioning": ["10", 0],
            **int_cfg,
        }
        wf["25"] = {"class_type": "H3MechInterventionSampler", "inputs": inputs}
        sampler_ref = ["25", 0]
    else:
        sampler_ref = ["20", 0]

    wf["30"] = {"class_type": "SamplerCustomAdvanced", "inputs": {
        "noise": ["21", 0], "guider": ["22", 0], "sampler": sampler_ref,
        "sigmas": ["23", 0], "latent_image": ["10", 1],
    }}
    wf["31"] = {"class_type": "DWD Decode", "inputs": {"samples": ["30", 0]}}
    wf["32"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["30", 0], "vae": ["4", 0]}}
    wf["40"] = {"class_type": "MAIAudioOut", "inputs": {"format": "flac", "audio": ["32", 0], "filename_prefix": f"{prefix}_lossless"}}
    wf["41"] = {"class_type": "CreateVideo", "inputs": {"images": ["31", 0], "audio": ["32", 0], "fps": 24}}
    wf["42"] = {"class_type": "MAIVideoOutVideo", "inputs": {"video": ["41", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}}
    return wf


ARMS = [
    {"id": "I0_Raw_2st_Spark20", "label": "Baseline: pi-H3 2st Spark20 Raw", "cfg": {}},
    {"id": "I1_DeTangle_ChAffine_b48_49", "label": "OOD DeTangle Ch-Affine (b48-49, +0s)",
     "cfg": {"pk_kind": "ch_affine", "platos_key_alpha": 0.75}},
    {"id": "I2_PlatosKey_Procrustes_b48_49", "label": "OOD Plato's Key Procrustes k64 (b48-49, +0s)",
     "cfg": {"pk_kind": "procrustes", "platos_key_alpha": 0.75}},
    {"id": "I3_BaseTailShield_b46_49", "label": "DeTangle Base-H3 Shield b46-49 (+3s)",
     "cfg": {"base_tail_shield_start": 46}},
    {"id": "I4_BaseTailShield_b32_49", "label": "DeTangle Base-H3 Hotspot Shield b32-49 (+9s)",
     "cfg": {"base_tail_shield_start": 32}},
    {"id": "I5_SyncLoop_b16_36_Tail46_NG", "label": "2x Sync-Band Loop (b16-36) + Base b46-49 + 40Hz NG",
     "cfg": {"base_tail_shield_start": 46, "sync_band_audio_loops": 2, "sync_band_loop_alpha": 0.30, "ngram_smooth_alpha": 0.18}},
    {"id": "I6_40Hz_NGram_Smooth_022", "label": "40 Hz Bilateral 3-Gram Latent Filter (+0s)",
     "cfg": {"ngram_smooth_alpha": 0.22}},
    {"id": "I7_SplitStep0_AudioLead_Geo_V2A", "label": "Split-Step0 Base14st Audio-Lead (Geo + 1.35x V<-A)",
     "cfg": {"split_step0_audio_lead": True, "lead_audio_steps": 14, "lead_audio_guide_mode": "geodesic",
             "v2a_head_boost": 1.35, "final_polish_steps": 6, "final_polish_denoise": 0.35}},
    {"id": "I8_SplitStep0_AudioLead_Pin_V2A", "label": "Split-Step0 Base14st Audio-Lead (CleanPin + 1.35x V<-A)",
     "cfg": {"split_step0_audio_lead": True, "lead_audio_steps": 14, "lead_audio_guide_mode": "clean_pin",
             "v2a_head_boost": 1.35, "final_polish_steps": 6, "final_polish_denoise": 0.35}},
]


def start_comfy_int(gpu_id: int) -> str:
    cfg = mix.GPU_CFG[gpu_id]
    unit, port, uuid, oom = cfg["unit"], cfg["port"], cfg["uuid"], cfg["oom"]
    url = f"http://127.0.0.1:{port}"
    mix.stop_comfy(unit)
    avail = mix.mem_avail_gb()
    print(f"[MECH-INT GPU{gpu_id}] MemAvailable = {avail:.1f} GiB", flush=True)
    if avail < 14.0:
        raise RuntimeError(f"MemAvailable {avail:.1f} GiB < 14 GiB!")
    user_dir = mix.COMFY_TEST / f"user_mi_int_gpu{gpu_id}"
    temp_dir = mix.COMFY_TEST / f"temp_mi_int_gpu{gpu_id}"
    user_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "systemd-run", "--user", f"--unit={unit}",
        "-p", "MemoryMax=18G", "-p", "MemorySwapMax=0",
        "-p", f"OOMScoreAdjust={oom}",
        f"--working-directory={mix.COMFY_DIR}",
        "--setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID",
        f"--setenv=CUDA_VISIBLE_DEVICES={uuid}",
        "--setenv=HF_HUB_OFFLINE=1",
        "--setenv=PYTHONDONTWRITEBYTECODE=1",
        mix.COMFY_PY, str(mix.COMFY_DIR / "main.py"),
        "--listen", "127.0.0.1", "--port", str(port),
        "--base-directory", str(mix.COMFY_TEST),
        "--user-directory", str(user_dir),
        "--temp-directory", str(temp_dir),
        "--extra-model-paths-config", str(mix.COMFY_TEST / "extra_model_paths.yaml"),
        "--highvram", "--disable-auto-launch",
    ]
    subprocess.run(cmd, check=True)
    t0 = time.time()
    while time.time() - t0 < 120:
        try:
            with urllib.request.urlopen(f"{url}/object_info/H3MechInterventionSampler", timeout=3) as r:
                if r.status == 200:
                    print(f"[MECH-INT GPU{gpu_id}] ComfyUI (:{port}) + H3MechInterventionSampler ready in {time.time() - t0:.0f}s", flush=True)
                    return url
        except Exception:
            pass
        time.sleep(2.0)
    raise RuntimeError("ComfyUI failed to start H3MechInterventionSampler")


def build_3way_videos(results: dict, scenes: list[str]):
    """Render mandatory full-brightness 3-way [1. 2-Step Raw | 2. Candidate | 3. GOLD Base-25] videos."""
    vdir = OUT_ROOT / "STANDARD_3WAY_VIDEOS"
    vdir.mkdir(parents=True, exist_ok=True)
    C_RAW = (255, 175, 72)
    C_WIN = (72, 245, 148)
    C_GOLD = (255, 222, 85)

    xray_res = {}
    for rp in sorted(XRAY_ROOT.glob("results_mech_interp_xray*.json")):
        try:
            xray_res.update(json.loads(rp.read_text()))
        except Exception:
            pass

    for sc in scenes:
        raw_r = results.get(f"{sc}__I0_Raw_2st_Spark20")
        gold_r = xray_res.get(f"{sc}__Base_25st_Dense")
        if not raw_r or not gold_r:
            continue
        # Pick top fast (<26s) candidate and top split-step0 (~42s) candidate by combined PQ/HNR/Sync0
        fast_cands = [results[f"{sc}__{a['id']}"] for a in ARMS[1:7] if f"{sc}__{a['id']}" in results]
        lead_cands = [results[f"{sc}__{a['id']}"] for a in ARMS[7:] if f"{sc}__{a['id']}" in results]
        picks = []
        if fast_cands:
            best_fast = max(fast_cands, key=lambda r: r["ab_pq"] + 0.15 * r["praat_hnr_db"] - 0.05 * r["f0_jit_cents"])
            picks.append(("FAST_WIN", best_fast))
        # Always include I3 (BaseTail46) if distinct from best_fast
        i3 = results.get(f"{sc}__I3_BaseTailShield_b46_49")
        if i3 and (not picks or picks[0][1]["arm_id"] != i3["arm_id"]):
            picks.append(("TAIL46", i3))
        if lead_cands:
            best_lead = max(lead_cands, key=lambda r: r["av_sync_corr0"] * 3.0 + r["ab_pq"] + 0.1 * r["praat_hnr_db"])
            picks.append(("AUDIO_LEAD", best_lead))

        for tag, cand in picks:
            out_mp4 = vdir / f"{sc}_2StepRaw_vs_{cand['arm_id']}_vs_GOLD_Base25.mp4"
            ov3.build_ab_loop_fullbright([
                (raw_r, f"1. pi-H3 2-Step Raw ({raw_r['exec_s']:.1f}s)",
                 f"PQ {raw_r['ab_pq']:.2f} | F0 {raw_r['f0_jit_cents']:.1f}c | HNR {raw_r['praat_hnr_db']:.1f}dB | Sync0 {raw_r['av_sync_corr0']:+.2f}", C_RAW, "2ST RAW"),
                (cand, f"2. {cand['arm_id']} ({cand['exec_s']:.1f}s)",
                 f"PQ {cand['ab_pq']:.2f} | F0 {cand['f0_jit_cents']:.1f}c | HNR {cand['praat_hnr_db']:.1f}dB | Sync0 {cand['av_sync_corr0']:+.2f}", C_WIN, tag),
                (gold_r, f"3. GOLD: Base-H3 25st Dense",
                 f"PQ {gold_r['ab_pq']:.2f} | F0 {gold_r['f0_jit_cents']:.1f}c | HNR {gold_r['praat_hnr_db']:.1f}dB | Sync0 {gold_r['av_sync_corr0']:+.2f}", C_GOLD, "GOLD"),
            ], out_mp4)
            print(f"[3WAY] Built {out_mp4.name} ({out_mp4.stat().st_size / 1e6:.2f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=1, choices=[0, 1])
    ap.add_argument("--scenes", type=str, default="guitar_studio,dialog_cafe")
    ap.add_argument("--only", type=str, default="")
    args = ap.parse_args()

    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    arms_to_run = [a for a in ARMS if not only_set or a["id"] in only_set]

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    pk_dir = OUT_ROOT / "loso_platos_key"
    res_path = OUT_ROOT / "results_mech_interventions.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}

    # Pre-fit strictly Leave-One-Scene-Out OOD Plato's Key & DeTangle Ch-Affine weights
    pk_files = {sc: fit_loso_platos_key_files(sc, pk_dir) for sc in scenes}

    unit = mix.GPU_CFG[args.gpu]["unit"]
    url = start_comfy_int(args.gpu)
    try:
        # Throwaway warmup pass so all timings are true warm wall/exec seconds
        p0 = mix.EXTRA_PROMPTS[scenes[0]] if scenes[0] in mix.EXTRA_PROMPTS else g0.PROMPTS[scenes[0]]
        print("[MECH-INT] Throwaway 2-step warmup (seed=4241)...", flush=True)
        w_wf = build_arm_wf(p0, ARMS[0], 4241, f"mi_int_warm/w", *pk_files[scenes[0]])
        _, w_ex = mix.submit_and_wait(url, w_wf, timeout_s=300)
        print(f"[MECH-INT] Warmup done in {w_ex:.1f}s", flush=True)

        for sc in scenes:
            prompt = mix.EXTRA_PROMPTS[sc] if sc in mix.EXTRA_PROMPTS else g0.PROMPTS[sc]
            p_ch, p_pk = pk_files[sc]
            for arm in arms_to_run:
                aid = arm["id"]
                key = f"{sc}__{aid}"
                sdir = OUT_ROOT / sc
                sdir.mkdir(parents=True, exist_ok=True)
                if key in results and (sdir / f"{aid}.flac").exists() and (sdir / f"{aid}.mp4").exists():
                    print(f"[MECH-INT SKIP] {key} already done.", flush=True)
                    continue

                prefix = f"mi_int/{sc}/{aid}"
                print(f"[MECH-INT RUN] {key} ...", flush=True)
                wf = build_arm_wf(prompt, arm, SEED, prefix, p_ch, p_pk)
                wall_s, exec_s = mix.submit_and_wait(url, wf, timeout_s=600)

                mp4 = mix.find_latest(prefix, "mp4")
                flac = mix.find_latest(f"{prefix}_lossless", "flac")
                dst_mp4 = sdir / f"{aid}.mp4"
                dst_flac = sdir / f"{aid}.flac"
                shutil.copy2(mp4, dst_mp4)
                shutil.copy2(flac, dst_flac)

                am = am2.score_audio_v2(dst_flac, use_neural=True)
                sv = gsl.score_av_sync_and_video(dst_mp4, dst_flac)
                results[key] = {
                    "scene": sc,
                    "arm_id": aid,
                    "label": arm["label"],
                    "wall_s": round(wall_s, 2),
                    "exec_s": round(exec_s, 2),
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
                    f"[MECH-INT DONE] {key} ({exec_s:.1f}s warm): PQ={am['ab_pq']:.2f} F0={am['f0_jit_cents']:.1f}c "
                    f"HNR={am['praat_hnr_db']:.1f}dB Comb={am['comb_peak']:.2f} St={am['stereo_corr_mid']:.2f} "
                    f"Sync0={sv['av_sync_corr0']:+.3f} Pk={sv['av_sync_peak_corr']:+.3f}@{sv['av_sync_peak_lag_f']:+d}f "
                    f"Sharp={sv['v_sharp']:.0f}",
                    flush=True,
                )
    finally:
        mix.stop_comfy(unit)
        print(f"[MECH-INT] {unit} cleanly stopped.", flush=True)

    build_3way_videos(results, scenes)
    print(f"[MECH-INT] All done! Results: {res_path}", flush=True)


if __name__ == "__main__":
    main()
