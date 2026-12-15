#!/usr/bin/env python3
"""analyze_mech_interp_atlas.py — Mechanistic Interpretability Atlas Analyzer for MiniMax-H3.

Reads the outputs of run_mech_interp_xray.py from:
  /mnt/weights/ai/datasets/h3_motion_clock_phase2/mech_interp_xray/

Computes & saves:
  1. Cross-modal attention flow (A<-V, V<-A, diagonal temporal lock, 9-bin lag, stereo spatial coupling)
     and 50x56 head-specialization retention across Base 25/12/6st vs pi-H3 4/2st.
  2. Exact layer-by-layer DeTangle divergence at identical-input sigma_0=1.0 AND matched sigma_1:
     token cosine, Linear CKA (rotation-invariant!), effective rank, stereo_cos, 40 Hz autocorr,
     explicitly auditing the blocks 45 -> 46..49 pi-H3 DWD replacement cliff.
  3. Zero-shot cross-scene Plato's Key evaluation (fit on guitar_studio -> test on dialog_cafe, and
     vice versa): Orthogonal Procrustes + Scale, Per-Channel Affine/Ridge (DeTangle Track 3), and
     subspace Ridge across all 17 depths + final 32-ch audio latent.
  4. 40 Hz Audio-VAE latent n-gram collapse curve (lag 1..8 autocorr, bilateral & causal n-gram R^2,
     32-channel variance ratio vs GOLD Base-25, and step-by-step x0_hat_a emergence).
  5. Publication-grade summary plots + MECH_INTERP_ATLAS_REPORT.md + atlas_summary.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/mech_interp_xray")
PLOTS = ROOT / "plots"
ALL_SCENES = ["guitar_studio", "dialog_cafe", "broadway_english", "action_blade_rain"]
ARMS = ["Base_25st_Dense", "Base_12st_Dense", "Base_6st_Dense", "piH3_4st_Dense", "piH3_2st_Dense"]
PROBE_DEPTHS = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 45, 46, 47, 48, 49]


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Exact Linear CKA between [N, D] activation matrices (invariant to orthogonal rotation & isotropic scale)."""
    x = X.float()
    y = Y.float()
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    # Use Gram formulation [N, N] since N_a ~ 416 << D = 5376 (exact and instant!)
    gx = x @ x.T
    gy = y @ y.T
    hsic = (gx * gy).sum()
    nx = torch.sqrt((gx * gx).sum() + 1e-12)
    ny = torch.sqrt((gy * gy).sum() + 1e-12)
    return float((hsic / (nx * ny + 1e-12)).clamp(0.0, 1.0).item())


def fit_eval_platos_key(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, Y_te: torch.Tensor) -> dict:
    """Fit Plato's Key maps on train scene (X_tr -> Y_tr) and evaluate strictly OOD on test scene (X_te -> Y_te).

    Compares:
      - raw: identity X_te vs Y_te
      - ch_affine: per-channel scale+bias (DeTangle Track 3, ~43 KB)
      - procrustes_k: Orthogonal Procrustes + isotropic scale in top-k joint PCA subspace (Plato's Key!)
      - ridge_sub: Low-rank / subspace Ridge regression
    """
    xtr, ytr = X_tr.float(), Y_tr.float()
    xte, yte = X_te.float(), Y_te.float()

    def _metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
        cos = float(F.cosine_similarity(pred, target, dim=-1).mean().item())
        rel = float((pred - target).norm() / (target.norm() + 1e-8))
        # Also variance explained R^2
        sse = float(((pred - target) ** 2).sum().item())
        sst = float(((target - target.mean(dim=0, keepdim=True)) ** 2).sum().item()) + 1e-8
        r2 = 1.0 - sse / sst
        return {"cos": round(cos, 4), "rel_l2": round(rel, 4), "r2": round(r2, 4)}

    out = {"raw": _metrics(xte, yte)}

    # 1. Per-channel Ridge / Affine (mean-centered + ridge per channel, 0 cross-channel leakage!)
    mx = xtr.mean(dim=0, keepdim=True)
    my = ytr.mean(dim=0, keepdim=True)
    xc_tr = xtr - mx
    yc_tr = ytr - my
    var_x = (xc_tr * xc_tr).sum(dim=0)
    cov_xy = (xc_tr * yc_tr).sum(dim=0)
    lam_c = 0.25 * float(var_x.median().item()) + 1e-6
    scale_c = (cov_xy / (var_x + lam_c)).clamp(-2.0, 3.0)
    pred_ch = (xte - mx) * scale_c.unsqueeze(0) + my
    out["ch_affine"] = _metrics(pred_ch, yte)
    # Also zero-bias per-channel scaling (pure multiplicative DeTangle gate)
    s0 = ((xtr * ytr).sum(dim=0) / ((xtr * xtr).sum(dim=0) + lam_c)).clamp(-2.0, 3.0)
    out["ch_scale"] = _metrics(xte * s0.unsqueeze(0), yte)

    # 2. Plato's Key: Exact Orthogonal Procrustes in full D via thin-SVD on [N, D]
    # Note: X_tr^T Y_tr has rank <= N (~416), so we compute exact Procrustes inside the shared
    # orthonormal basis U_shared spanning col(X_tr^T) U col(Y_tr^T) (dimension <= 2N, exact and <50ms!)
    # Even better: test k=64 and k=128 regularized subspace Procrustes to avoid overfitting N=416 tokens!
    for k_sub in (32, 64):
        k = min(k_sub, xc_tr.shape[0] - 2, xc_tr.shape[1])
        # Build orthonormal basis Q from joint centered train data
        joint = torch.cat([xc_tr, yc_tr], dim=0)
        _, _, Vh = torch.linalg.svd(joint, full_matrices=False)
        Q = Vh[:k].T  # [D, k]
        Zx = xc_tr @ Q  # [N, k]
        Zy = yc_tr @ Q  # [N, k]
        M = Zx.T @ Zy   # [k, k]
        U, S, Vt = torch.linalg.svd(M, full_matrices=False)
        R = U @ Vt      # [k, k] exact orthogonal rotation!
        alpha = float(S.sum().item() / ((Zx * Zx).sum().item() + 1e-8))
        # Apply rotation ONLY in subspace Q, preserving orthogonal residual unchanged!
        xc_te = xte - mx
        Zx_te = xc_te @ Q
        x_orth = xc_te - Zx_te @ Q.T
        pred_pk = my + x_orth + (alpha * (Zx_te @ R)) @ Q.T
        out[f"procrustes_k{k_sub}"] = _metrics(pred_pk, yte)
        # Subspace Ridge in same k-dim basis
        lam_r = 0.25 * float((Zx * Zx).sum().item() / k) + 1e-5
        W_r = torch.linalg.solve(Zx.T @ Zx + lam_r * torch.eye(k), Zx.T @ Zy)
        pred_rg = my + x_orth + (Zx_te @ W_r) @ Q.T
        out[f"ridge_k{k_sub}"] = _metrics(pred_rg, yte)

    return out


def analyze_audio_latent_ngrams(z_a: torch.Tensor) -> dict:
    """Analyze 40 Hz stereo audio latent [1, 32, 2, T_a]: autocorr, roughness, stereo, channel energy."""
    z = z_a.float()
    if z.ndim == 4:
        z = z[0]  # [32, 2, T]
    C, S, T = z.shape
    # Flatten to [2, T, 32]
    zt = z.permute(1, 2, 0).contiguous()  # [2, T, 32]
    st_cos = float(F.cosine_similarity(zt[0], zt[1], dim=-1).mean().item())
    lags = {}
    for k in (1, 2, 3, 4, 6, 8):
        if T > k:
            lags[str(k)] = round(float(F.cosine_similarity(zt[:, :-k, :], zt[:, k:, :], dim=-1).mean().item()), 4)
    d1 = zt[:, 1:, :] - zt[:, :-1, :]
    d2 = zt[:, 2:, :] - 2.0 * zt[:, 1:-1, :] + zt[:, :-2, :]
    d1_r = float(d1.norm() / (zt.norm() + 1e-8))
    d2_r = float(d2.norm() / (zt[:, 1:-1, :].norm() + 1e-8))
    ch_std = z.std(dim=(1, 2))  # [32]
    return {
        "norm": round(float(z.norm().item()), 3),
        "std": round(float(z.std().item()), 4),
        "stereo_cos": round(st_cos, 4),
        "lags": lags,
        "d1_ratio": round(d1_r, 4),
        "d2_ratio": round(d2_r, 4),
        "ch_std": [round(float(x), 4) for x in ch_std.tolist()],
    }


def eval_cross_scene_ngram_predictor(z_gold_tr: torch.Tensor, z_gold_te: torch.Tensor, z_cand_te: torch.Tensor) -> dict:
    """Fit a linear 40 Hz temporal n-gram predictor on train GOLD z_a and score OOD R^2 on test GOLD vs test Candidate."""
    def _build_xy(z: torch.Tensor, bilateral: bool = True, order: int = 2):
        # z: [1, 32, 2, T] -> [2, T, 32]
        zt = z[0].float().permute(1, 2, 0)
        _, T, C = zt.shape
        xs, ys = [], []
        lo = order
        hi = T - order if bilateral else T
        for s in range(2):
            for t in range(lo, hi):
                feats = []
                for k in range(1, order + 1):
                    feats.append(zt[s, t - k])
                if bilateral:
                    for k in range(1, order + 1):
                        feats.append(zt[s, t + k])
                # Also include opposite stereo channel at same t-1/t+1? Keep pure temporal per channel first!
                xs.append(torch.cat(feats, dim=0))
                ys.append(zt[s, t])
        return torch.stack(xs, dim=0), torch.stack(ys, dim=0)

    res = {}
    for name, bilat, order in [("ar2_causal", False, 2), ("ar4_causal", False, 4), ("bi2_5gram", True, 2), ("bi4_9gram", True, 4)]:
        X_tr, Y_tr = _build_xy(z_gold_tr, bilateral=bilat, order=order)
        X_gt, Y_gt = _build_xy(z_gold_te, bilateral=bilat, order=order)
        X_ct, Y_ct = _build_xy(z_cand_te, bilateral=bilat, order=order)
        d = X_tr.shape[1]
        lam = 0.05 * float((X_tr * X_tr).sum().item() / d) + 1e-5
        W = torch.linalg.solve(X_tr.T @ X_tr + lam * torch.eye(d), X_tr.T @ Y_tr)

        def _r2(X, Y):
            P = X @ W
            sse = float(((P - Y) ** 2).sum().item())
            sst = float(((Y - Y.mean(dim=0, keepdim=True)) ** 2).sum().item()) + 1e-8
            return round(1.0 - sse / sst, 4)

        # Also check scalar per-channel temporal filter (diagonal W per lag -> zero cross-channel overfit!)
        res[name] = {"gold_ood_r2": _r2(X_gt, Y_gt), "cand_ood_r2": _r2(X_ct, Y_ct)}
    return res


def nearest_step(steps: list[dict], target_sigma: float) -> dict:
    return min(steps, key=lambda s: abs(float(s["sigma"]) - target_sigma))


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    results = {}
    for rp in sorted(ROOT.glob("results_mech_interp_xray*.json")):
        try:
            results.update(json.loads(rp.read_text()))
        except Exception:
            pass
    if not results:
        raise FileNotFoundError(f"No results_mech_interp_xray*.json in {ROOT}")

    # Load all available JSON xrays and PT tensors across all 4 strata
    xrays = {}
    pts = {}
    SCENES = []
    for sc in ALL_SCENES:
        xrays[sc], pts[sc] = {}, {}
        for aid in ARMS:
            xj = ROOT / sc / aid / f"{aid}_xray.json"
            tp = ROOT / sc / aid / f"{aid}_tensors.pt"
            if xj.exists() and tp.exists():
                d_x = json.loads(xj.read_text())
                if d_x.get("steps"):
                    xrays[sc][aid] = d_x
                    pts[sc][aid] = torch.load(tp, map_location="cpu", weights_only=False)
        if xrays[sc]:
            SCENES.append(sc)
    print(f"[ATLAS] Loaded scenes: {SCENES}", flush=True)

    summary = {"scenes_loaded": SCENES, "scenes": {}, "cross_scene_platos_key": {}, "cross_scene_ngrams": {}, "head_atlas": {}, "head_consensus": {}}

    # =========================================================================
    # 1. Cross-Modal Attention Flow & Head Specialization (GOLD Base-25 vs All)
    # =========================================================================
    for sc in SCENES:
        if "Base_25st_Dense" not in xrays[sc]:
            continue
        sc_sum = {}
        gold_steps = xrays[sc]["Base_25st_Dense"]["steps"]
        # Aggregate 50x56 head maps across all probed GOLD steps (weighted across sigma)
        a2v_map = np.zeros((50, 56), dtype=np.float64)
        v2a_map = np.zeros((50, 56), dtype=np.float64)
        a2v_diag_map = np.zeros((50, 56), dtype=np.float64)
        v2a_diag_map = np.zeros((50, 56), dtype=np.float64)
        n_gs = len(gold_steps)
        for st in gold_steps:
            for b in range(50):
                am = st["blocks"][str(b)]["attn_metrics"]
                a2v_map[b] += np.array(am["a2v_heads"]) / n_gs
                v2a_map[b] += np.array(am["v2a_heads"]) / n_gs
                a2v_diag_map[b] += (np.array(am["a2v_heads"]) * np.array(am["a2v_diag25_heads"])) / n_gs
                v2a_diag_map[b] += (np.array(am["v2a_heads"]) * np.array(am["v2a_diag25_heads"])) / n_gs

        # Top-15 A<-V and V<-A synchronized heads in GOLD Base-25
        top_a2v_idx = np.argsort(a2v_diag_map.ravel())[::-1][:15]
        top_v2a_idx = np.argsort(v2a_diag_map.ravel())[::-1][:15]
        top_a2v = [(int(i // 56), int(i % 56), round(float(a2v_map[i // 56, i % 56]), 4), round(float(a2v_diag_map[i // 56, i % 56]), 4)) for i in top_a2v_idx]
        top_v2a = [(int(i // 56), int(i % 56), round(float(v2a_map[i // 56, i % 56]), 4), round(float(v2a_diag_map[i // 56, i % 56]), 4)) for i in top_v2a_idx]
        summary["head_atlas"][sc] = {
            "top15_a2v_sync_heads": top_a2v,
            "top15_v2a_sync_heads": top_v2a,
            "gold_mean_a2v_by_block": [round(float(x), 5) for x in a2v_map.mean(axis=1)],
            "gold_mean_v2a_by_block": [round(float(x), 5) for x in v2a_map.mean(axis=1)],
            "gold_sync_a2v_by_block": [round(float(x), 5) for x in a2v_diag_map.mean(axis=1)],
            "gold_sync_v2a_by_block": [round(float(x), 5) for x in v2a_diag_map.mean(axis=1)],
        }

        # Per-arm step-by-step and depth summary
        for aid in ARMS:
            if aid not in xrays[sc]:
                continue
            steps = xrays[sc][aid]["steps"]
            step_table = []
            arm_a2v_sync_ret = []
            arm_v2a_sync_ret = []
            for st in steps:
                a2v_b = [st["blocks"][str(b)]["attn_metrics"]["a2v_mean"] for b in range(50)]
                v2a_b = [st["blocks"][str(b)]["attn_metrics"]["v2a_mean"] for b in range(50)]
                a2v_d = [st["blocks"][str(b)]["attn_metrics"]["a2v_diag25_w"] for b in range(50)]
                v2a_d = [st["blocks"][str(b)]["attn_metrics"]["v2a_diag25_w"] for b in range(50)]
                st_r = [st["blocks"][str(b)]["attn_metrics"]["v2a_stereo_same_ratio"] for b in range(50)]
                er = [st["blocks"][str(b)]["aud"].get("eff_rank", 0.0) for b in range(50)]
                scos = [st["blocks"][str(b)]["aud"].get("stereo_cos", 0.0) for b in range(50)]
                l1 = [st["blocks"][str(b)]["aud"].get("lag1_cos", 0.0) for b in range(50)]
                d2 = [st["blocks"][str(b)]["aud"].get("d2_ratio", 0.0) for b in range(50)]
                # Check retention on GOLD's top-15 sync heads
                a2v_h_mat = np.array([st["blocks"][str(b)]["attn_metrics"]["a2v_heads"] for b in range(50)])
                a2v_dh_mat = np.array([st["blocks"][str(b)]["attn_metrics"]["a2v_diag25_heads"] for b in range(50)])
                v2a_h_mat = np.array([st["blocks"][str(b)]["attn_metrics"]["v2a_heads"] for b in range(50)])
                v2a_dh_mat = np.array([st["blocks"][str(b)]["attn_metrics"]["v2a_diag25_heads"] for b in range(50)])
                top_a2v_val = float(np.mean([a2v_h_mat[b, h] * a2v_dh_mat[b, h] for b, h, _, _ in top_a2v]))
                top_v2a_val = float(np.mean([v2a_h_mat[b, h] * v2a_dh_mat[b, h] for b, h, _, _ in top_v2a]))
                arm_a2v_sync_ret.append(top_a2v_val)
                arm_v2a_sync_ret.append(top_v2a_val)
                step_table.append({
                    "step_idx": st["step_idx"],
                    "sigma": st["sigma"],
                    "a2v_mean": round(float(np.mean(a2v_b)), 5),
                    "a2v_diag25_w": round(float(np.mean(a2v_d)), 4),
                    "v2a_mean": round(float(np.mean(v2a_b)), 5),
                    "v2a_diag25_w": round(float(np.mean(v2a_d)), 4),
                    "v2a_stereo_same": round(float(np.mean(st_r)), 4),
                    "top15_a2v_sync": round(top_a2v_val, 5),
                    "top15_v2a_sync": round(top_v2a_val, 5),
                    "eff_rank_b45": round(float(er[45]), 2),
                    "eff_rank_b49": round(float(er[49]), 2),
                    "stereo_cos_b45": round(float(scos[45]), 4),
                    "stereo_cos_b49": round(float(scos[49]), 4),
                    "lag1_cos_b45": round(float(l1[45]), 4),
                    "lag1_cos_b49": round(float(l1[49]), 4),
                    "d2_ratio_b49": round(float(d2[49]), 4),
                })

            # Audio latent n-gram stats & step emergence
            pt = pts[sc][aid]
            za_fin = pt["z_a_final"]
            za_gold = pts[sc]["Base_25st_Dense"]["z_a_final"]
            ng_stats = analyze_audio_latent_ngrams(za_fin)
            ng_stats["cos_to_gold"] = round(float(F.cosine_similarity(za_fin.flatten(), za_gold.flatten(), dim=0).item()), 4)
            # Emergence curve along x0_hat_audio_traj
            emerge = []
            for rec in pt["x0_hat_audio_traj"]:
                za_hat = rec["z_a"]
                s_hat = analyze_audio_latent_ngrams(za_hat)
                c_g = float(F.cosine_similarity(za_hat.flatten(), za_gold.flatten(), dim=0).item())
                emerge.append({
                    "step_idx": rec["step_idx"],
                    "sigma": rec["sigma"],
                    "cos_to_gold": round(c_g, 4),
                    "lag1": s_hat["lags"].get("1", 0.0),
                    "d2": s_hat["d2_ratio"],
                    "stereo": s_hat["stereo_cos"],
                    "std": s_hat["std"],
                })

            sc_sum[aid] = {
                "metrics": results.get(f"{sc}__{aid}", {}),
                "steps": step_table,
                "z_a_ngrams": ng_stats,
                "emergence": emerge,
            }

        # =====================================================================
        # 2. Layer-by-Layer DeTangle Divergence (pi-H3 2st & 4st vs GOLD Base-25)
        # =====================================================================
        gold_snaps = pts[sc]["Base_25st_Dense"]["snapshots"]
        detangle = {}
        for cand in ("piH3_2st_Dense", "piH3_4st_Dense", "Base_6st_Dense"):
            if cand not in pts[sc]:
                continue
            c_snaps = pts[sc][cand]["snapshots"]
            detangle[cand] = {}
            for s_idx, c_snap in enumerate(c_snaps):
                sig = float(c_snap["sigma"])
                g_snap = min(gold_snaps, key=lambda gs: abs(float(gs["sigma"]) - sig))
                per_depth = {}
                for b in PROBE_DEPTHS:
                    if b not in c_snap["h_aud"] or b not in g_snap["h_aud"]:
                        continue
                    ha_c = c_snap["h_aud"][b].float()
                    ha_g = g_snap["h_aud"][b].float()
                    cos_a = float(F.cosine_similarity(ha_c, ha_g, dim=-1).mean().item())
                    rel_a = float((ha_c - ha_g).norm() / (ha_g.norm() + 1e-8))
                    cka_a = linear_cka(ha_c, ha_g)
                    entry = {
                        "aud_cos": round(cos_a, 4),
                        "aud_rel_l2": round(rel_a, 4),
                        "aud_cka": round(cka_a, 4),
                        "aud_norm_ratio": round(float(ha_c.norm() / (ha_g.norm() + 1e-8)), 4),
                    }
                    if b in c_snap["h_vframe"] and b in g_snap["h_vframe"]:
                        hv_c = c_snap["h_vframe"][b].float()
                        hv_g = g_snap["h_vframe"][b].float()
                        entry["vid_cos"] = round(float(F.cosine_similarity(hv_c, hv_g, dim=-1).mean().item()), 4)
                        entry["vid_rel_l2"] = round(float((hv_c - hv_g).norm() / (hv_g.norm() + 1e-8)), 4)
                        entry["vid_cka"] = round(linear_cka(hv_c, hv_g), 4)
                    per_depth[str(b)] = entry
                detangle[cand][f"step{s_idx}_sig{sig:.3f}_vs_g{float(g_snap['sigma']):.3f}"] = per_depth
        sc_sum["detangle_vs_gold"] = detangle
        summary["scenes"][sc] = sc_sum

    # =========================================================================
    # 3. Leave-One-Scene-Out (LOSO) OOD Plato's Key, Head Consensus & 40 Hz N-Grams
    # =========================================================================
    full_scenes = [sc for sc in SCENES if "Base_25st_Dense" in pts[sc] and "piH3_2st_Dense" in pts[sc]]
    if len(full_scenes) >= 2:
        # Universal Head Consensus across all available GOLD scenes
        a2v_vecs = {}
        v2a_vecs = {}
        for sc in full_scenes:
            gs = xrays[sc]["Base_25st_Dense"]["steps"]
            am = np.mean([[np.array(st["blocks"][str(b)]["attn_metrics"]["a2v_heads"]) * np.array(st["blocks"][str(b)]["attn_metrics"]["a2v_diag25_heads"]) for b in range(50)] for st in gs], axis=0)
            vm = np.mean([[np.array(st["blocks"][str(b)]["attn_metrics"]["v2a_heads"]) * np.array(st["blocks"][str(b)]["attn_metrics"]["v2a_diag25_heads"]) for b in range(50)] for st in gs], axis=0)
            a2v_vecs[sc] = am
            v2a_vecs[sc] = vm
        a2v_mean_all = np.mean(list(a2v_vecs.values()), axis=0)
        v2a_mean_all = np.mean(list(v2a_vecs.values()), axis=0)
        u_a2v = np.argsort(a2v_mean_all.ravel())[::-1][:15]
        u_v2a = np.argsort(v2a_mean_all.ravel())[::-1][:15]
        corrs_a2v, corrs_v2a = [], []
        for i in range(len(full_scenes)):
            for j in range(i + 1, len(full_scenes)):
                s1, s2 = full_scenes[i], full_scenes[j]
                corrs_a2v.append(float(np.corrcoef(a2v_vecs[s1].ravel(), a2v_vecs[s2].ravel())[0, 1]))
                corrs_v2a.append(float(np.corrcoef(v2a_vecs[s1].ravel(), v2a_vecs[s2].ravel())[0, 1]))
        summary["head_consensus"] = {
            "n_scenes": len(full_scenes),
            "scenes": full_scenes,
            "mean_pairwise_corr_a2v_50x56": round(float(np.mean(corrs_a2v)), 4),
            "mean_pairwise_corr_v2a_50x56": round(float(np.mean(corrs_v2a)), 4),
            "universal_top15_a2v_heads": [(int(i // 56), int(i % 56), round(float(a2v_mean_all[i // 56, i % 56]), 4)) for i in u_a2v],
            "universal_top15_v2a_heads": [(int(i // 56), int(i % 56), round(float(v2a_mean_all[i // 56, i % 56]), 4)) for i in u_v2a],
        }

        # LOSO OOD Plato's Key on h_aud[b] across all M scenes (train on M-1 scenes -> test on held-out scene!)
        for step_label, cand_step_idx in [("step0_sig1.0", 0), ("step1_mid", 1)]:
            pk_by_depth = {}
            for b in PROBE_DEPTHS:
                fold_res = []
                for sc_te in full_scenes:
                    trs = [s for s in full_scenes if s != sc_te]
                    xtr_list, ytr_list = [], []
                    for sc_tr in trs:
                        c_tr = pts[sc_tr]["piH3_2st_Dense"]["snapshots"][cand_step_idx]
                        g_tr = min(pts[sc_tr]["Base_25st_Dense"]["snapshots"], key=lambda s: abs(float(s["sigma"]) - float(c_tr["sigma"])))
                        if b in c_tr["h_aud"] and b in g_tr["h_aud"]:
                            xtr_list.append(c_tr["h_aud"][b])
                            ytr_list.append(g_tr["h_aud"][b])
                    c_te = pts[sc_te]["piH3_2st_Dense"]["snapshots"][cand_step_idx]
                    g_te = min(pts[sc_te]["Base_25st_Dense"]["snapshots"], key=lambda s: abs(float(s["sigma"]) - float(c_te["sigma"])))
                    if xtr_list and b in c_te["h_aud"] and b in g_te["h_aud"]:
                        fold_res.append(fit_eval_platos_key(torch.cat(xtr_list, dim=0), torch.cat(ytr_list, dim=0), c_te["h_aud"][b], g_te["h_aud"][b]))
                if fold_res:
                    avg = {}
                    for m_key in fold_res[0].keys():
                        avg[m_key] = {
                            k: round(float(np.mean([r[m_key][k] for r in fold_res])), 4)
                            for k in ("cos", "rel_l2", "r2")
                        }
                    pk_by_depth[str(b)] = avg
            summary["cross_scene_platos_key"][step_label] = pk_by_depth

        # LOSO OOD Plato's Key on final 32-ch audio latent z_a!
        z_pk_res = []
        for sc_te in full_scenes:
            trs = [s for s in full_scenes if s != sc_te]
            xtr = torch.cat([pts[s]["piH3_2st_Dense"]["z_a_final"][0].permute(1, 2, 0).reshape(-1, 32) for s in trs], dim=0)
            ytr = torch.cat([pts[s]["Base_25st_Dense"]["z_a_final"][0].permute(1, 2, 0).reshape(-1, 32) for s in trs], dim=0)
            xte = pts[sc_te]["piH3_2st_Dense"]["z_a_final"][0].permute(1, 2, 0).reshape(-1, 32)
            yte = pts[sc_te]["Base_25st_Dense"]["z_a_final"][0].permute(1, 2, 0).reshape(-1, 32)
            z_pk_res.append(fit_eval_platos_key(xtr, ytr, xte, yte))
        summary["cross_scene_platos_key"]["final_z_a_32ch"] = {
            m_key: {k: round(float(np.mean([r[m_key][k] for r in z_pk_res])), 4) for k in ("cos", "rel_l2", "r2")}
            for m_key in z_pk_res[0].keys()
        }

        # LOSO OOD 40 Hz N-gram predictability across step ladder
        ng_x = {}
        for aid in ARMS:
            avail_sc = [sc for sc in full_scenes if aid in pts[sc]]
            if len(avail_sc) < 2:
                continue
            folds = []
            for sc_te in avail_sc:
                sc_tr = [s for s in avail_sc if s != sc_te][0]
                z_tr_cat = torch.cat([pts[s]["Base_25st_Dense"]["z_a_final"] for s in avail_sc if s != sc_te], dim=-1)
                folds.append(eval_cross_scene_ngram_predictor(z_tr_cat, pts[sc_te]["Base_25st_Dense"]["z_a_final"], pts[sc_te][aid]["z_a_final"]))
            ng_x[aid] = {
                k: {
                    "gold_ood_r2": round(float(np.mean([f[k]["gold_ood_r2"] for f in folds])), 4),
                    "cand_ood_r2": round(float(np.mean([f[k]["cand_ood_r2"] for f in folds])), 4),
                }
                for k in folds[0].keys()
            }
        summary["cross_scene_ngrams"] = ng_x

    (ROOT / "atlas_summary.json").write_text(json.dumps(summary, indent=2))

    # =========================================================================
    # 4. Generate 4 High-Information Atlas Plots
    # =========================================================================
    _make_plots(xrays, pts, summary, SCENES)
    _write_markdown_report(summary, SCENES)
    print(f"[ATLAS] Complete! Report: {ROOT / 'MECH_INTERP_ATLAS_REPORT.md'}", flush=True)


def _make_plots(xrays: dict, pts: dict, summary: dict, SCENES: list[str]):
    # Plot 1: Cross-Modal A<-V & V<-A Flow + Diagonal Lock Across 50 Blocks
    n_rows = max(1, len(SCENES))
    fig, axes = plt.subplots(n_rows, 2, figsize=(15, 4.3 * n_rows), sharex=True, squeeze=False)
    colors = {
        "Base_25st_Dense": "#eab308",
        "Base_12st_Dense": "#38bdf8",
        "Base_6st_Dense": "#818cf8",
        "piH3_4st_Dense": "#22c55e",
        "piH3_2st_Dense": "#f97316",
    }
    for row, sc in enumerate(SCENES):
        if "Base_25st_Dense" not in xrays[sc]:
            continue
        for aid in ARMS:
            if aid not in xrays[sc]:
                continue
            steps = xrays[sc][aid]["steps"]
            # Average over probed steps (or pick mid-step near sigma=0.5..0.85)
            a2v_sync = np.mean([[st["blocks"][str(b)]["attn_metrics"]["a2v_mean"] * st["blocks"][str(b)]["attn_metrics"]["a2v_diag25_w"] for b in range(50)] for st in steps], axis=0)
            v2a_sync = np.mean([[st["blocks"][str(b)]["attn_metrics"]["v2a_mean"] * st["blocks"][str(b)]["attn_metrics"]["v2a_diag25_w"] for b in range(50)] for st in steps], axis=0)
            axes[row, 0].plot(range(50), a2v_sync, label=aid, color=colors[aid], lw=2.0)
            axes[row, 1].plot(range(50), v2a_sync, label=aid, color=colors[aid], lw=2.0)
        for col, title in [(0, f"{sc}: Sync-Locked A <- V Mass (±0.25s)"), (1, f"{sc}: Sync-Locked V <- A Mass (±0.25s)")]:
            axes[row, col].axvline(45.5, color="red", ls="--", alpha=0.6, label="pi-H3 b46-49 cliff")
            axes[row, col].set_title(title, fontsize=11, fontweight="bold")
            axes[row, col].grid(alpha=0.25)
            axes[row, col].set_xlabel("DiT Block (0..49)")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.suptitle("MiniMax-H3 50-Block Bidirectional Sync-Locked Cross-Modal Attention Atlas", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS / "01_cross_modal_av_flow_50blocks.png", dpi=140)
    plt.close(fig)

    # Plot 2: 50x56 Head Specialization Heatmaps (guitar_studio GOLD vs pi-H3 2-Step)
    sc0 = "guitar_studio"
    if "Base_25st_Dense" in xrays[sc0] and "piH3_2st_Dense" in xrays[sc0]:
        fig, axes = plt.subplots(2, 2, figsize=(15, 9))
        for col, aid in enumerate(["Base_25st_Dense", "piH3_2st_Dense"]):
            steps = xrays[sc0][aid]["steps"]
            m_a2v = np.mean([[np.array(st["blocks"][str(b)]["attn_metrics"]["a2v_heads"]) * np.array(st["blocks"][str(b)]["attn_metrics"]["a2v_diag25_heads"]) for b in range(50)] for st in steps], axis=0)
            m_v2a = np.mean([[np.array(st["blocks"][str(b)]["attn_metrics"]["v2a_heads"]) * np.array(st["blocks"][str(b)]["attn_metrics"]["v2a_diag25_heads"]) for b in range(50)] for st in steps], axis=0)
            im0 = axes[0, col].imshow(m_a2v, aspect="auto", cmap="inferno", origin="lower")
            axes[0, col].axhline(45.5, color="cyan", ls="--", lw=1)
            axes[0, col].set_title(f"{aid}: A <- V Sync Heads (50 blocks × 56 heads)")
            axes[0, col].set_ylabel("Block")
            fig.colorbar(im0, ax=axes[0, col], fraction=0.04)
            im1 = axes[1, col].imshow(m_v2a, aspect="auto", cmap="viridis", origin="lower")
            axes[1, col].axhline(45.5, color="cyan", ls="--", lw=1)
            axes[1, col].set_title(f"{aid}: V <- A Sync Heads (50 blocks × 56 heads)")
            axes[1, col].set_ylabel("Block")
            axes[1, col].set_xlabel("Attention Head (0..55)")
            fig.colorbar(im1, ax=axes[1, col], fraction=0.04)
        fig.suptitle(f"Head-Level Bidirectional A↔V Synchronization Map ({sc0})", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(PLOTS / "02_head_specialization_50x56.png", dpi=140)
        plt.close(fig)

    # Plot 3: DeTangle Depth Divergence (Cos vs Linear CKA) + Plato's Key OOD Recovery
    if sc0 in summary["scenes"] and "piH3_2st_Dense" in summary["scenes"][sc0].get("detangle_vs_gold", {}):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        det = summary["scenes"][sc0]["detangle_vs_gold"]["piH3_2st_Dense"]
        keys = list(det.keys())
        for idx, k in enumerate(keys[:2]):
            dmap = det[k]
            xs = [int(b) for b in dmap.keys()]
            acos = [dmap[str(b)]["aud_cos"] for b in xs]
            acka = [dmap[str(b)]["aud_cka"] for b in xs]
            vcos = [dmap[str(b)].get("vid_cos", np.nan) for b in xs]
            vcka = [dmap[str(b)].get("vid_cka", np.nan) for b in xs]
            ax = axes[idx]
            ax.plot(xs, acos, "-o", color="#f97316", label="Audio Cos (raw)", lw=2)
            ax.plot(xs, acka, "-s", color="#eab308", label="Audio Linear CKA (rot-inv!)", lw=2)
            ax.plot(xs, vcos, "--^", color="#38bdf8", label="Video Frame Cos", lw=1.8)
            ax.plot(xs, vcka, "--d", color="#22c55e", label="Video Linear CKA", lw=1.8)
            ax.axvline(45.5, color="red", ls=":", lw=1.5, label="b46-49 DWD cliff")
            ax.set_title(f"{k}", fontsize=10, fontweight="bold")
            ax.set_xlabel("DiT Block")
            ax.set_ylim(-0.05, 1.05)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7.5)
        if "step1_mid" in summary["cross_scene_platos_key"]:
            pk = summary["cross_scene_platos_key"]["step1_mid"]
            xs = [int(b) for b in pk.keys()]
            axes[2].plot(xs, [pk[str(b)]["raw"]["cos"] for b in xs], "-o", color="#ef4444", label="Raw 2-Step OOD Cos", lw=2)
            axes[2].plot(xs, [pk[str(b)]["ch_affine"]["cos"] for b in xs], "-s", color="#38bdf8", label="DeTangle Ch-Affine OOD", lw=2)
            axes[2].plot(xs, [pk[str(b)]["procrustes_k64"]["cos"] for b in xs], "-^", color="#22c55e", label="Plato's Key Procrustes k=64 OOD", lw=2)
            axes[2].plot(xs, [pk[str(b)]["ridge_k64"]["cos"] for b in xs], "--d", color="#a855f7", label="Ridge Subspace k=64 OOD", lw=1.8)
            axes[2].axvline(45.5, color="red", ls=":", lw=1.5)
            axes[2].set_title("Cross-Scene OOD Plato's Key (Step 1)", fontsize=10, fontweight="bold")
            axes[2].set_xlabel("DiT Block")
            axes[2].set_ylim(-0.05, 1.05)
            axes[2].grid(alpha=0.25)
            axes[2].legend(fontsize=7.5)
        fig.suptitle("DeTangle Depth Divergence & Cross-Scene OOD Plato's Key Alignment (pi-H3 2st vs GOLD Base-25)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(PLOTS / "03_detangle_cka_platos_key_depth.png", dpi=140)
        plt.close(fig)

    # Plot 4: 40 Hz Audio Latent N-Gram & Step-Ladder Emergence Curve
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for sc, ls in [("guitar_studio", "-"), ("dialog_cafe", "--")]:
        if sc not in summary["scenes"]:
            continue
        present = [a for a in ARMS if a in summary["scenes"][sc]]
        # Lag 1..8 autocorr
        for aid in present:
            lags = summary["scenes"][sc][aid]["z_a_ngrams"]["lags"]
            ks = [int(k) for k in lags.keys()]
            vs = [lags[str(k)] for k in ks]
            axes[0].plot(ks, vs, ls=ls, marker="o", color=colors[aid], label=f"{aid}" if sc == "guitar_studio" else None, lw=1.8)
        # Step-by-step emergence cos_to_gold vs sigma
        for aid in ("Base_25st_Dense", "Base_6st_Dense", "piH3_4st_Dense", "piH3_2st_Dense"):
            if aid in summary["scenes"][sc]:
                em = summary["scenes"][sc][aid]["emergence"]
                axes[1].plot([e["sigma"] for e in em], [e["cos_to_gold"] for e in em], ls=ls, marker="o", color=colors[aid],
                             label=f"{aid}" if sc == "guitar_studio" else None, lw=1.8)
    axes[0].set_title("40 Hz Audio Latent Lag-k Autocorr (solid=guitar, dash=dialog)", fontsize=9.5, fontweight="bold")
    axes[0].set_xlabel("Lag k (25 ms/token)")
    axes[0].set_ylabel("Cosine Autocorrelation")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.5)

    axes[1].invert_xaxis()
    axes[1].set_title("x0_hat Audio Emergence vs Sigma (cos to GOLD z_a)", fontsize=9.5, fontweight="bold")
    axes[1].set_xlabel("Sigma (1.0 -> 0.0)")
    axes[1].set_ylabel("Cosine to Final GOLD z_a")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7.5)

    # 32-channel Audio-VAE std ratio (pi-H3 2st / GOLD Base-25) across all ready scenes
    ready_bar = [sc for sc in SCENES if "Base_25st_Dense" in summary["scenes"].get(sc, {}) and "piH3_2st_Dense" in summary["scenes"].get(sc, {})]
    bar_cols = ["#f97316", "#38bdf8", "#22c55e", "#a855f7"]
    if ready_bar:
        w = 0.8 / len(ready_bar)
        for idx_s, sc in enumerate(ready_bar):
            sg = np.array(summary["scenes"][sc]["Base_25st_Dense"]["z_a_ngrams"]["ch_std"])
            s2 = np.array(summary["scenes"][sc]["piH3_2st_Dense"]["z_a_ngrams"]["ch_std"])
            off = (idx_s - 0.5 * (len(ready_bar) - 1)) * w
            axes[2].bar(np.arange(32) + off, s2 / (sg + 1e-8), width=w * 0.92, color=bar_cols[idx_s % len(bar_cols)], alpha=0.85, label=sc)
        axes[2].axhline(1.0, color="black", ls="--", lw=1.2)
        axes[2].set_title("32-Ch Audio-VAE Std Ratio (pi-H3 2st / GOLD Base-25)", fontsize=9.5, fontweight="bold")
        axes[2].set_xlabel("Audio-VAE Channel (0..31)")
        axes[2].set_ylabel("Std Ratio")
        axes[2].grid(alpha=0.25)
        axes[2].legend(fontsize=7.5)
    fig.suptitle("40 Hz Audio Latent Temporal N-Gram & Channel Spectrum Step-Drop Audit", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS / "04_audio_ngram_step_ladder.png", dpi=140)
    plt.close(fig)


def _write_markdown_report(summary: dict, SCENES: list[str]):
    lines = ["# MiniMax-H3 Mechanistic Interpretability & Step-Ladder Causal X-Ray Atlas\n"]
    hc = summary.get("head_consensus", {})
    if hc:
        lines.append(
            f"**Cross-Strata Universal Head Consensus (`N = {hc['n_scenes']}` scenes: `{', '.join(hc['scenes'])}`):** "
            f"`A <- V` 50×56 pairwise Pearson `r = {hc['mean_pairwise_corr_a2v_50x56']:.4f}`, "
            f"`V <- A` 50×56 pairwise Pearson `r = {hc['mean_pairwise_corr_v2a_50x56']:.4f}`\n"
        )
        ua = ", ".join(f"`b{b:02d}.h{h:02d}` ({v:.3f})" for b, h, v in hc["universal_top15_a2v_heads"][:10])
        uv = ", ".join(f"`b{b:02d}.h{h:02d}` ({v:.3f})" for b, h, v in hc["universal_top15_v2a_heads"][:10])
        lines.append(f"- **Universal Top-10 `A <- V` Sync Heads:** {ua}")
        lines.append(f"- **Universal Top-10 `V <- A` Sync Heads:** {uv}\n")
    lines.append("## 1. Step-Ladder Quality, A/V Sync, & 40 Hz Audio N-Gram Collapse\n")
    for sc in SCENES:
        if sc not in summary["scenes"]:
            continue
        lines.append(f"### Scene: `{sc}` (Native 720p `1280×704 × 124f`, Seed `4242`)\n")
        lines.append("| Arm | Time | `AB_PQ` | `F0Jit` | `HNR` | `Comb` | `StM` | `Sync0` | `Peak@Lag` | `Sharp` | `z_a lag1` | `z_a d2` | `z_a StCos` | `cos->GOLD` |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |")
        for aid in ARMS:
            if aid not in summary["scenes"][sc]:
                continue
            row = summary["scenes"][sc][aid]
            m = row["metrics"]
            ng = row["z_a_ngrams"]
            lines.append(
                f"| `{aid}` | {m.get('exec_s', 0):.1f}s | {m.get('ab_pq', 0):.2f} | {m.get('f0_jit_cents', 0):.1f}c | "
                f"{m.get('praat_hnr_db', 0):.1f}dB | {m.get('comb_peak', 0):.2f} | {m.get('stereo_corr_mid', 0):.2f} | "
                f"{m.get('av_sync_corr0', 0):+.3f} | `{m.get('av_sync_peak_corr', 0):+.3f}@{m.get('av_sync_peak_lag_f', 0):+d}f` | "
                f"{m.get('v_sharp', 0):.0f} | {ng['lags'].get('1', 0):.3f} | {ng['d2_ratio']:.3f} | "
                f"{ng['stereo_cos']:.3f} | {ng['cos_to_gold']:+.3f} |"
            )
        lines.append("")

    lines.append("## 2. GOLD Base-25 Top Bidirectional Sync Heads (`50 blocks × 56 heads`)\n")
    for sc in SCENES:
        ha = summary["head_atlas"].get(sc)
        if not ha:
            continue
        lines.append(f"### `{sc}`\n")
        a2v_str = ", ".join(f"`b{b:02d}.h{h:02d}` ({m:.3f}, sync={s:.3f})" for b, h, m, s in ha["top15_a2v_sync_heads"][:8])
        v2a_str = ", ".join(f"`b{b:02d}.h{h:02d}` ({m:.3f}, sync={s:.3f})" for b, h, m, s in ha["top15_v2a_sync_heads"][:8])
        lines.append(f"- **Top `A <- V` (Foley/Lip-Reader) Sync Heads:** {a2v_str}")
        lines.append(f"- **Top `V <- A` (Audio-Driven Motion) Sync Heads:** {v2a_str}\n")

    lines.append("## 3. DeTangle Layer-by-Layer Divergence (`pi-H3 2-Step` vs `GOLD Base-25`, `guitar_studio`)\n")
    det = summary["scenes"].get("guitar_studio", {}).get("detangle_vs_gold", {}).get("piH3_2st_Dense", {})
    for k, dmap in det.items():
        lines.append(f"### `{k}`\n")
        lines.append("| Block | `aud_cos` | `aud_CKA` | `aud_relL2` | `aud_normR` | `vid_cos` | `vid_CKA` |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for b in PROBE_DEPTHS:
            e = dmap.get(str(b))
            if not e:
                continue
            lines.append(
                f"| `{b:02d}` | {e['aud_cos']:+.4f} | **{e['aud_cka']:.4f}** | {e['aud_rel_l2']:.4f} | "
                f"{e['aud_norm_ratio']:.3f} | {e.get('vid_cos', 0):+.4f} | {e.get('vid_cka', 0):.4f} |"
            )
        lines.append("")

    lines.append("## 4. Cross-Scene OOD Plato's Key Verification (`guitar <-> dialog` Avg)\n")
    for sl in ("step0_sig1.0", "step1_mid"):
        pk = summary["cross_scene_platos_key"].get(sl, {})
        if not pk:
            continue
        lines.append(f"### `{sl}` (Audio Residual Stream `h_aud[b]`)\n")
        lines.append("| Block | Raw OOD `cos` | DeTangle Ch-Affine `cos` | Plato's Key Procrustes `k=64` `cos` | Ridge `k=64` `cos` | Raw `relL2` -> PK `relL2` |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | :--- |")
        for b in (0, 8, 16, 24, 32, 40, 44, 45, 46, 47, 48, 49):
            e = pk.get(str(b))
            if not e:
                continue
            lines.append(
                f"| `{b:02d}` | {e['raw']['cos']:+.4f} | {e['ch_affine']['cos']:+.4f} | **{e['procrustes_k64']['cos']:+.4f}** | "
                f"{e['ridge_k64']['cos']:+.4f} | `{e['raw']['rel_l2']:.3f} -> {e['procrustes_k64']['rel_l2']:.3f}` |"
            )
        lines.append("")

    if "final_z_a_32ch" in summary["cross_scene_platos_key"]:
        lines.append("### Final 32-Ch Audio Latent `z_a` Cross-Scene OOD Plato's Key\n")
        for m_key, v in summary["cross_scene_platos_key"]["final_z_a_32ch"].items():
            lines.append(f"- `{m_key}`: `cos = {v['cos']:+.4f}`, `rel_l2 = {v['rel_l2']:.4f}`, `R² = {v['r2']:+.4f}`")
        lines.append("")

    lines.append("## 5. Cross-Scene OOD 40 Hz Audio Latent N-Gram Predictability (`R²`)\n")
    lines.append("| Arm | `AR-2 Causal` (GOLD -> Cand) | `AR-4 Causal` | `Bi-2 5-Gram` | `Bi-4 9-Gram` |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")
    for aid, d in summary["cross_scene_ngrams"].items():
        lines.append(
            f"| `{aid}` | `{d['ar2_causal']['gold_ood_r2']:.3f}` -> **`{d['ar2_causal']['cand_ood_r2']:.3f}`** | "
            f"`{d['ar4_causal']['gold_ood_r2']:.3f}` -> **`{d['ar4_causal']['cand_ood_r2']:.3f}`** | "
            f"`{d['bi2_5gram']['gold_ood_r2']:.3f}` -> **`{d['bi2_5gram']['cand_ood_r2']:.3f}`** | "
            f"`{d['bi4_9gram']['gold_ood_r2']:.3f}` -> **`{d['bi4_9gram']['cand_ood_r2']:.3f}`** |"
        )
    lines.append("")

    (ROOT / "MECH_INTERP_ATLAS_REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
