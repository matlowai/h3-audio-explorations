#!/usr/bin/env python3
"""Track 4 — Zero-Dense Thin-QR SVD Spectral DeTangle (DeTangle v0.3 §7.6) on Pika 6-Step LoRA.

Uses thin-QR core SVD (B = Q_B R_B, A^T = Q_A R_A, SVD(R_B R_A^T) = P Σ Q^T -> U = Q_B P, V = Q_A Q)
directly on CUDA without ever materializing dense out x in matrices, and exports 3 drop-in
experimental Pika LoRAs informed by our Wave 2 50-block Base-vs-Pika X-Ray:

  1. pika_svd_b12_23_nomlp.safetensors
       Drops Pika's mlp.fc1 / mlp.fc2 inside Spike #1 (blocks 12..23, where fc1_AUD spiked to 0.131)
       while keeping all attention + Spike #2 (blocks 46..49 anti-hiss) 100% intact.
  2. pika_svd_b6_23_damped50.safetensors
       Scales Spike #1 (blocks 6..23) top-20% singular values down by 0.50 (preserving bottom 80%
       fine structure and keeping blocks 24..49 100% intact).
  3. pika_svd_energy_bal_b6_23.safetensors
       LoRA-Norm style spectral rebalancing inside Spike #1 (blocks 6..23): compresses extreme
       singular-value outliers via s_new = s^0.75 * (||s||_2 / ||s^0.75||_2) (equal Frobenius energy!)
       so no outlier singular direction dominates audio timbre/emotion while keeping total energy constant.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

SRC_PIKA = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/comfy_test/models/loras/pika_h3_flex_fl2va_v1_bf16.safetensors")
OUT_DIR = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/comfy_test/models/loras/pika_spectral")


@torch.no_grad()
def thin_qr_svd_reweight(A: torch.Tensor, B: torch.Tensor, mode: str, device: torch.device):
    """Reweight low-rank factor BA via thin-QR core SVD without materializing dense out x in."""
    # A: [r, in], B: [out, r]
    Af = A.to(device=device, dtype=torch.float32)
    Bf = B.to(device=device, dtype=torch.float32)
    qb, rb = torch.linalg.qr(Bf, mode="reduced")        # [out, r], [r, r]
    qa, ra = torch.linalg.qr(Af.T, mode="reduced")      # [in, r],  [r, r]
    core = rb @ ra.T                                    # [r, r]
    P, S, Qh = torch.linalg.svd(core, full_matrices=False)
    r = S.shape[0]
    if mode == "damp_top20":
        k = max(1, int(0.20 * r))
        S_new = S.clone()
        S_new[:k] *= 0.50
    elif mode == "energy_bal":
        # Equal Frobenius norm spectral flattening (s^0.75 normalized to original ||S||_2)
        s_pow = S.clamp(min=1e-12).pow(0.75)
        S_new = s_pow * (S.norm() / (s_pow.norm() + 1e-12))
    else:
        S_new = S
    sqrt_s = S_new.clamp(min=0.0).sqrt()
    B_new = (qb @ P) * sqrt_s.unsqueeze(0)              # [out, r]
    A_new = (sqrt_s.unsqueeze(1) * (Qh @ qa.T))         # [r, in]
    return A_new.to(dtype=A.dtype, device="cpu"), B_new.to(dtype=B.dtype, device="cpu"), float(S[0]), float(S[-1])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {SRC_PIKA} -> thin-QR SVD on {device} ...", flush=True)
    sd = load_file(str(SRC_PIKA), device="cpu")

    # 1. pika_svd_b12_23_nomlp
    out1 = {}
    dropped = 0
    for k, v in sd.items():
        if "diffusion_model.blocks." in k and ".mlp." in k:
            b = int(k.split("diffusion_model.blocks.")[1].split(".")[0])
            if 12 <= b <= 23:
                dropped += 1
                continue
        out1[k] = v
    p1 = OUT_DIR / "pika_svd_b12_23_nomlp.safetensors"
    save_file(out1, str(p1))
    print(f"Saved {p1.name} (dropped {dropped} Spike-1 MLP tensors)", flush=True)

    # 2 & 3. Thin-QR SVD reweighted variants inside Spike #1 (blocks 6..23)
    out2 = dict(sd)
    out3 = dict(sd)
    targets = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
    s_stats = []
    for b in range(6, 24):
        for t in targets:
            ka = f"diffusion_model.blocks.{b}.{t}.lora_A.weight"
            kb = f"diffusion_model.blocks.{b}.{t}.lora_B.weight"
            if ka not in sd or kb not in sd:
                continue
            A2, B2, s0, smin = thin_qr_svd_reweight(sd[ka], sd[kb], "damp_top20", device)
            A3, B3, _, _ = thin_qr_svd_reweight(sd[ka], sd[kb], "energy_bal", device)
            out2[ka], out2[kb] = A2, B2
            out3[ka], out3[kb] = A3, B3
            if b in (6, 14, 20, 22) and t in ("attn.qkv_proj", "mlp.fc1"):
                s_stats.append((b, t, s0, smin, s0 / max(smin, 1e-8)))

    p2 = OUT_DIR / "pika_svd_b6_23_damped50.safetensors"
    p3 = OUT_DIR / "pika_svd_energy_bal_b6_23.safetensors"
    save_file(out2, str(p2))
    save_file(out3, str(p3))
    print(f"Saved {p2.name} and {p3.name}", flush=True)
    print("\nSpike-1 singular value spread (s_max / s_min):")
    for b, t, s0, sm, r in s_stats:
        print(f"  b{b:02d} {t:<14}: s_max={s0:.4f}  s_min={sm:.4f}  cond={r:.1f}x")


if __name__ == "__main__":
    main()
