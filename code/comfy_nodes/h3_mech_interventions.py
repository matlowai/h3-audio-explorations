"""h3_mech_interventions.py — Atlas-Guided Zero-Backprop Audio↔Video Interventions for MiniMax-H3.

Standalone ComfyUI custom node (zero edits to ComfyUI-MAINodes) implementing 5 mechanisms directly
derived from our 50-block × 56-head Mechanistic Interpretability & Step-Ladder Causal X-Ray Atlas:

  1. Plato's Key / DeTangle Ch-Affine Activation Alignment at blocks 47..49 (0 ms overhead):
       Corrects pi-H3's universal DWD-induced late-block audio geometry shift (which lifted cross-scene
       OOD cosine alignment with GOLD Base-25 from 0.843 -> 0.952 at block 49).
  2. DeTangle Base-H3 Late-Block Audio Shield (blocks 46..49 + final_layer.audio_out, ~3s overhead):
       Keeps video 100% pi-H3 + DWD while routing the ~414 audio tokens from block 45 through
       un-distilled Base-H3's blocks 46..49 + final_layer.audio_out (attending to cached video+text K/V).
  3. Universal V<-A Sync-Head Boost (0 ms overhead):
       Boosts key norms on ONLY the 6 universal Audio-Driven Motion Heads discovered across scenes
       {(16,35), (19,33), (22,22), (24,29), (27,1), (32,16)} so video hands/lips attend harder to audio.
  4. Split-Step-0 Bidirectional Audio-Lead Re-Pass (~38-44s warm @ 250W):
       Step 0 layout (7s) -> Base-H3 14st audio crystallization (16s) -> rewind video to sigma=1.0
       and re-run full pi-H3 2-step + DWD with crystallized Base-H3 audio ALREADY PRESENT from Step 0
       (clean_pin or geodesic + optional V<-A head boost!) -> optional 6st d=0.35 micro-polish (6s).
  5. 40 Hz Audio Latent Temporal N-Gram Filter (0 ms overhead):
       Restores GOLD Base-25's 40 Hz lag-1/d2 temporal smoothness on final z_a [32, 2, T_a] before
       VAEDecodeAudio to damp 2-step's per-25ms F0 pitch jitter.
"""
from __future__ import annotations

import importlib.util
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

# Universal V<-A (Audio-Driven Motion) Sync Heads discovered in 50x56 Atlas (r = 0.83 cross-scene!)
UNIVERSAL_V2A_HEADS: dict[int, tuple[int, ...]] = {
    16: (35,),
    19: (33,),
    22: (22, 47),
    24: (29,),
    27: (1,),
    32: (16,),
}

# Universal A<-V (Foley / Lip-Reader) Sync Heads discovered in 50x56 Atlas (r = 0.93 cross-scene!)
UNIVERSAL_A2V_HEADS: dict[int, tuple[int, ...]] = {
    18: (2,),
    28: (27,),
    32: (31,),
    36: (54,),
}

_INT_STATE = {
    "active": False,
    "step_idx": 0,
    "sigma": 1.0,
    # Mechanism 1: Plato's Key / DeTangle Ch-Affine
    "pk_weights": None,   # dict[step_idx][block_idx] -> {"mode": ..., tensors}
    "pk_alpha": 0.0,
    # Mechanism 2: Base-H3 Late-Block Audio Shield capture
    "tail_shield_start": 50,
    "tail_capture": None,
    # Mechanism 3: V<-A Sync-Head Boost
    "v2a_boost": 1.0,
    # Mechanism 4: Sync-band (16..36) audio micro-loop
    "aud_loop_passes": 0,
    "aud_loop_alpha": 0.30,
}

_AV_LAB_MOD = None
_INT_SYNC_MOD = None


def _av_lab():
    global _AV_LAB_MOD
    if _AV_LAB_MOD is None:
        p = Path(__file__).resolve().parent / "ComfyUI-MAINodes" / "h3_av_lab.py"
        spec = importlib.util.spec_from_file_location("_h3_av_lab_int_ro", str(p))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _AV_LAB_MOD = mod
    return _AV_LAB_MOD


def _int_sync():
    global _INT_SYNC_MOD
    if _INT_SYNC_MOD is None:
        p = Path(__file__).resolve().parent / "h3_interleaved_sync.py"
        spec = importlib.util.spec_from_file_location("_h3_int_sync_ro", str(p))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _INT_SYNC_MOD = mod
    return _INT_SYNC_MOD


def _has_patch(fn, attr: str) -> bool:
    cur = fn
    seen = set()
    while cur is not None and id(cur) not in seen:
        if getattr(cur, attr, False):
            return True
        seen.add(id(cur))
        cur = getattr(cur, "_h3_int_prev", None) or getattr(cur, "_h3_mi_prev", None) or getattr(cur, "_h3_prev", None)
    return False


def _apply_pk_transform(h_aud: torch.Tensor, spec: dict, alpha: float) -> torch.Tensor:
    """Apply Plato's Key Procrustes or DeTangle Ch-Affine transform to [N_a, D] audio hidden states."""
    if alpha <= 0.0 or spec is None:
        return h_aud
    x = h_aud.float()
    dev = x.device
    mode = spec["mode"]
    if mode == "ch_affine":
        mx = spec["mx"].to(dev)
        my = spec["my"].to(dev)
        sc = spec["scale"].to(dev)
        y = (x - mx) * sc + my
    elif mode == "ch_scale":
        sc = spec["scale"].to(dev)
        y = x * sc
    elif mode == "procrustes":
        mx = spec["mx"].to(dev)
        my = spec["my"].to(dev)
        Q = spec["Q"].to(dev)        # [D, k]
        R = spec["R"].to(dev)        # [k, k]
        sc = float(spec["alpha_s"])
        xc = x - mx
        z = xc @ Q
        x_orth = xc - z @ Q.T
        y = my + x_orth + (sc * (z @ R)) @ Q.T
    else:
        return h_aud
    out = (1.0 - alpha) * x + alpha * y
    return out.to(dtype=h_aud.dtype)


def _run_block_v2a_boost(blk, x, t_emb, mod_segments, rope_freqs, transformer_options, audio_span, heads_to_boost, boost: float):
    """Run one MiniMaxH3 DiTBlock with boosted audio keys ONLY on surgical V<-A sync heads."""
    import comfy.ldm.minimax.model as _mm
    av = _av_lab()
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = blk.adaln_proj(t_emb)
    h1 = _mm._mod_scale_shift(blk.norm1(x), shift_msa, scale_msa, mod_segments)
    s = h1.shape[0]
    inner = blk.attn.heads * blk.attn.head_dim
    qkv = blk.attn.qkv_proj(h1)
    q, k, v = qkv.split(inner, dim=-1)
    q = q.view(s, blk.attn.heads, blk.attn.head_dim).contiguous()
    k = k.view(s, blk.attn.heads, blk.attn.head_dim).contiguous()
    v = v.view(s, blk.attn.heads, blk.attn.head_dim).contiguous()
    q, k = av._apply_rms_rope(blk.attn, q, k, rope_freqs)

    # Surgical boost of audio keys ONLY on the discovered universal V<-A heads!
    aa, ab = audio_span
    for h_id in heads_to_boost:
        k[aa:ab, h_id, :] = k[aa:ab, h_id, :] * float(boost)

    sdpa_out = av._sdpa_call(blk.attn, q, k, v, transformer_options)
    attn_out = blk.attn.out_proj(sdpa_out)
    x = _mm._mod_gate(x, gate_msa, attn_out, mod_segments)
    h2 = _mm._mod_scale_shift(blk.norm2(x), shift_mlp, scale_mlp, mod_segments)
    x = _mm._mod_gate(x, gate_mlp, blk.mlp(h2), mod_segments)
    return x


def _install_int_patches():
    import comfy.ldm.minimax.model as _mm

    if not _has_patch(_mm.MiniMaxH3Model._run_blocks, "_h3_int_blocks"):
        prev_run = _mm.MiniMaxH3Model._run_blocks

        def patched_run(self, h, t_emb, mod_segments, layout, transformer_options):
            st = _INT_STATE
            if not st["active"]:
                return prev_run(self, h, t_emb, mod_segments, layout, transformer_options)

            av = _av_lab()
            audio_span = av.find_segment_span(layout, "audio")
            video_span = av.find_segment_span(layout, "video")
            if audio_span is None:
                return prev_run(self, h, t_emb, mod_segments, layout, transformer_options)

            aa, ab = audio_span
            n_blocks = len(self.blocks)
            step_idx = int(st["step_idx"])
            pk_step = (st["pk_weights"] or {}).get(step_idx)
            pk_alpha = float(st["pk_alpha"]) if pk_step else 0.0
            tail_start = int(st["tail_shield_start"])
            want_tail = 0 <= tail_start < n_blocks
            v2a_boost = float(st["v2a_boost"])
            want_boost = abs(v2a_boost - 1.0) > 1e-4
            aud_loops = int(st["aud_loop_passes"])
            aud_loop_alpha = float(st["aud_loop_alpha"])

            if not (pk_alpha > 0.0 or want_tail or want_boost or aud_loops > 0):
                return prev_run(self, h, t_emb, mod_segments, layout, transformer_options)

            device = h.device
            rope_freqs = _mm.rope_rotation_table(self.rope_freqs(layout.position_ids, device), h.dtype)
            audio_mod_row = av.find_mod_row_for_span(mod_segments, aa, ab)

            if want_tail:
                tail_cap = {
                    "tail_start": tail_start,
                    "audio_span": audio_span,
                    "audio_mod_row": audio_mod_row,
                    "t_emb": t_emb.detach().clone(),
                    "mod_segments": list(mod_segments),
                    "rope_freqs": rope_freqs,
                    "layout": layout,
                    "h_aud_entry": None,
                    "kv_ctx": [],  # FP8-quantized (kq, ksc, vq, vsc) for full sequence per block tail_start..49
                }
                st["tail_capture"] = tail_cap
            else:
                tail_cap = None

            for i in range(n_blocks):
                transformer_options["block_index"] = i
                blk = self.blocks[i]

                if want_tail and i == tail_start:
                    tail_cap["h_aud_entry"] = h[aa:ab].detach().clone()

                need_tail_kv = want_tail and i >= tail_start
                need_loop = (aud_loops > 0 and audio_mod_row is not None and 16 <= i <= 36)
                boost_heads = UNIVERSAL_V2A_HEADS.get(i) if want_boost else None

                if need_tail_kv or need_loop:
                    h, (kf, vf) = av.run_block_custom(
                        blk, h, t_emb, mod_segments, rope_freqs, transformer_options, return_kv=True,
                    )
                    if need_tail_kv:
                        kq, ksc = av._quant_fp8(kf)
                        vq, vsc = av._quant_fp8(vf)
                        tail_cap["kv_ctx"].append((kq, ksc, vq, vsc))
                    if need_loop:
                        h_save = h[aa:ab].clone()
                        h_a = h_save.clone()
                        for _ in range(aud_loops):
                            h_a = av.run_audio_micro_pass(
                                blk, h_a, kf, vf, audio_span,
                                t_emb, audio_mod_row, rope_freqs, transformer_options,
                                attn_only=False,
                            )
                        h = h.clone()
                        h[aa:ab] = h_save + aud_loop_alpha * (h_a - h_save)
                elif boost_heads is not None:
                    h = _run_block_v2a_boost(
                        blk, h, t_emb, mod_segments, rope_freqs, transformer_options,
                        audio_span, boost_heads, v2a_boost,
                    )
                else:
                    h = blk(h, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options)

                # Apply Plato's Key / DeTangle Ch-Affine to audio hidden states ONLY (video 100% untouched!)
                if pk_alpha > 0.0 and i in pk_step:
                    h = h.clone()
                    h[aa:ab] = _apply_pk_transform(h[aa:ab], pk_step[i], pk_alpha)

            return h

        patched_run._h3_int_blocks = True
        patched_run._h3_int_prev = prev_run
        _mm.MiniMaxH3Model._run_blocks = patched_run


@torch.no_grad()
def _run_base_tail_audio_override(
    base_model,
    tail_cap: dict,
    audio_src_packed: torch.Tensor,
    sigma_v: float,
) -> torch.Tensor:
    """Run ONLY the ~414 audio tokens from block tail_start..49 + final_layer.audio_out through
    pure un-distilled Base-H3 weights, attending to the live video+text K/V captured from pi-H3!
    Returns clean normalized denoised audio prediction z_a0_norm (exact model space).
    """
    import comfy.ldm.minimax.model as _mm
    import comfy.model_management as cmm

    av = _av_lab()
    cmm.load_models_gpu([base_model])
    base_m = base_model.model
    mm_model = base_m.diffusion_model
    device = cmm.get_torch_device()
    compute_dtype = base_m.get_dtype_inference()

    aa, ab = tail_cap["audio_span"]
    n_aud = ab - aa
    tail_start = int(tail_cap["tail_start"])
    audio_mod_row = tail_cap["audio_mod_row"]
    t_emb = tail_cap["t_emb"].to(device=device, dtype=compute_dtype)
    rope_freqs = tail_cap["rope_freqs"].to(device=device, dtype=compute_dtype)
    h_aud = tail_cap["h_aud_entry"].to(device=device, dtype=compute_dtype).clone()
    t_opts = {"minimax_h3_layout": tail_cap["layout"]}

    for offset, i in enumerate(range(tail_start, len(mm_model.blocks))):
        t_opts["block_index"] = i
        blk = mm_model.blocks[i]
        kq, ksc, vq, vsc = tail_cap["kv_ctx"][offset]
        kf = av._dequant_fp8(kq, ksc, compute_dtype)
        vf = av._dequant_fp8(vq, vsc, compute_dtype)
        h_aud = av.run_audio_micro_pass(
            blk, h_aud, kf, vf, (aa, ab),
            t_emb, audio_mod_row, rope_freqs, t_opts,
            attn_only=False,
        )
        del kf, vf

    shift_v = float(mm_model.sigma_shift_video)
    shift_a = float(mm_model.sigma_shift_audio)
    sv = max(float(sigma_v), 1e-6)
    sa = float(_mm.time_shift_sigma(torch.tensor(sv), shift_v, shift_a))
    t_a = 1.0 - sa

    # Exact MiniMaxH3Model.forward carry formula (comfy/ldm/minimax/model.py:683):
    # model audio input = audio_src_packed * (sigma_a / sigma_v)
    z_a_model_in = audio_src_packed * (sa / sv)

    # Recompute exact final_layer modulation for Base-H3 at t_a
    t_emb_a = mm_model._time_embedding([t_a], device, compute_dtype)
    fl = mm_model.final_layer
    sh, sc = fl.adaln_proj(t_emb_a)
    h_fin = fl._modulate(h_aud, sh, sc, (0, n_aud, 0))
    a_out = fl.audio_out(h_fin) if fl.pdd_steps == 1 else _mm._pdd_head(
        fl.audio_out, h_fin, _mm.pdd_grid(fl.pdd_steps, shift_a), 0, 1
    )
    v_pred = -_mm.unpack_audio(a_out).to(device=z_a_model_in.device, dtype=z_a_model_in.dtype)
    # Flow matching clean prediction in normalized model space: x0_hat = x_t - sigma_a * v_pred
    z_a0 = z_a_model_in - sa * v_pred
    return z_a0


def _apply_40hz_ngram_filter(z_a: torch.Tensor, alpha: float) -> torch.Tensor:
    """Zero-cost 40 Hz bilateral 3-gram temporal smoother on [1, 32, 2, T_a] restoring GOLD lag1/d2."""
    if alpha <= 0.0:
        return z_a
    z = z_a.float()
    # [1, 32, 2, T] -> pad replicate by 1 along T (4D F.pad requires 4-tuple)
    zp = F.pad(z, (1, 1, 0, 0), mode="replicate")
    neigh = 0.5 * (zp[..., :-2] + zp[..., 2:])
    out = (1.0 - alpha) * z + alpha * neigh
    return out.to(dtype=z_a.dtype)


class H3MechInterventionSampler:
    """Atlas-Guided Zero-Backprop Intervention Sampler for MiniMax-H3 pi-H3 2-Step / 4-Step."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sampler": ("SAMPLER",),
            },
            "optional": {
                "base_model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
                "platos_key_path": ("STRING", {"default": ""}),
                "platos_key_alpha": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "base_tail_shield_start": ("INT", {"default": 50, "min": 0, "max": 50}),
                "v2a_head_boost": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.5, "step": 0.05}),
                "sync_band_audio_loops": ("INT", {"default": 0, "min": 0, "max": 6}),
                "sync_band_loop_alpha": ("FLOAT", {"default": 0.30, "min": 0.0, "max": 1.0, "step": 0.05}),
                "split_step0_audio_lead": ("BOOLEAN", {"default": False}),
                "lead_audio_steps": ("INT", {"default": 14, "min": 4, "max": 30}),
                "lead_audio_guide_mode": (["geodesic", "clean_pin"], {"default": "geodesic"}),
                "final_polish_steps": ("INT", {"default": 6, "min": 0, "max": 25}),
                "final_polish_denoise": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05}),
                "ngram_smooth_alpha": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.6, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("SAMPLER",)
    RETURN_NAMES = ("sampler",)
    FUNCTION = "wrap"
    CATEGORY = "H3_MechInterp"

    def wrap(
        self,
        sampler,
        base_model=None,
        conditioning=None,
        platos_key_path: str = "",
        platos_key_alpha: float = 0.0,
        base_tail_shield_start: int = 50,
        v2a_head_boost: float = 1.0,
        sync_band_audio_loops: int = 0,
        sync_band_loop_alpha: float = 0.30,
        split_step0_audio_lead: bool = False,
        lead_audio_steps: int = 14,
        lead_audio_guide_mode: str = "geodesic",
        final_polish_steps: int = 6,
        final_polish_denoise: float = 0.35,
        ngram_smooth_alpha: float = 0.0,
    ):
        import comfy.conds
        import comfy.ldm.minimax.model as _mm
        import comfy.model_management as cmm
        import comfy.samplers

        _install_int_patches()
        pk_weights = torch.load(platos_key_path, map_location="cpu", weights_only=False) if (platos_key_path and Path(platos_key_path).exists()) else None
        inner_fn = sampler.sampler_function
        inner_extra = dict(sampler.extra_options or {})

        @torch.no_grad()
        def wrapped_sample(model, x, sigmas, extra_args=None, callback=None, disable=None, **kw):
            extra_args = {} if extra_args is None else extra_args
            seed = int(extra_args.get("seed", 4242) or 4242)
            s_in = x.new_ones([x.shape[0]])
            n_steps = max(1, len(sigmas) - 1)

            guider = model.inner_model
            fast_mp = guider.model_patcher
            inner_h3 = guider.inner_model
            lshapes = getattr(inner_h3, "latent_shapes", None)
            has_av = lshapes is not None and len(lshapes) >= 2
            vid_shape = tuple(lshapes[0]) if has_av else None
            aud_shape = tuple(lshapes[1]) if has_av else None
            vid_n = math.prod(vid_shape[1:]) if has_av else None
            audio_scale = float(inner_h3.audio_scale()) if hasattr(inner_h3, "audio_scale") else 1.0
            shift_v = float(inner_h3.diffusion_model.sigma_shift_video)
            shift_a = float(inner_h3.diffusion_model.sigma_shift_audio)

            # -----------------------------------------------------------------
            # Mode A: Split-Step-0 Bidirectional Audio-Lead Re-Pass (Mechanism 3B)
            # -----------------------------------------------------------------
            if split_step0_audio_lead and has_av and base_model is not None and conditioning is not None:
                isync = _int_sync()
                x_init = x.clone()
                eps_a_pack = x_init[..., vid_n:].clone()

                # Pass 1: Quick Step 0 ONLY (~7s) to get native-720p scene layout z_v0
                want_step0_tail = (0 <= int(base_tail_shield_start) < 50)
                print(f"[H3MechInt] Split-Step-0: Step 0 layout pass (sigma={float(sigmas[0]):.3f}, tail_shield={base_tail_shield_start if want_step0_tail else 'off'})...", flush=True)
                if want_step0_tail:
                    _INT_STATE["active"] = True
                    _INT_STATE["step_idx"] = 0
                    _INT_STATE["sigma"] = float(sigmas[0])
                    _INT_STATE["pk_weights"] = None
                    _INT_STATE["pk_alpha"] = 0.0
                    _INT_STATE["tail_shield_start"] = int(base_tail_shield_start)
                    _INT_STATE["tail_capture"] = None
                    _INT_STATE["v2a_boost"] = 1.0
                    _INT_STATE["aud_loop_passes"] = 0
                    try:
                        den0 = model(x_init, sigmas[0] * s_in, **extra_args)
                        tcap = _INT_STATE["tail_capture"]
                        _INT_STATE["tail_capture"] = None
                    finally:
                        _INT_STATE["active"] = False
                        _INT_STATE["tail_shield_start"] = 50
                    if tcap is not None:
                        try:
                            z_a0_seed = _run_base_tail_audio_override(
                                base_model, tcap, x_init[..., vid_n:].reshape(aud_shape), float(sigmas[0])
                            )
                        finally:
                            tcap["kv_ctx"].clear()
                            del tcap
                            cmm.load_models_gpu([fast_mp])
                    else:
                        z_a0_seed = den0[..., vid_n:].reshape(aud_shape) / audio_scale
                else:
                    _INT_STATE["active"] = False
                    den0 = model(x_init, sigmas[0] * s_in, **extra_args)
                    z_a0_seed = den0[..., vid_n:].reshape(aud_shape) / audio_scale
                z_v0 = den0[..., :vid_n].reshape(vid_shape)

                # Pass 2: Crystallize studio-grade Base-H3 audio watching z_v0 (~16s)
                print(f"[H3MechInt] Split-Step-0: Base-H3 {lead_audio_steps}st audio crystallization on z_v0...", flush=True)
                try:
                    z_a_lead = isync._run_base_audio_pivot(
                        base_model, conditioning, z_v0, z_a0_seed,
                        steps=int(lead_audio_steps), denoise=1.0, seed=seed + 1337,
                    )
                finally:
                    cmm.load_models_gpu([fast_mp])

                # Pass 3: Rewind video to sigma_0=1.0 and run FULL pi-H3 2-step + DWD with
                # crystallized Base-H3 audio ALREADY PRESENT from Step 0 + V<-A sync-head boost!
                x_cur = x_init.clone()
                pinned_mask_injected = False

                def _set_clean_audio_mask(enable: bool):
                    nonlocal pinned_mask_injected
                    if not hasattr(guider, "conds") or not isinstance(guider.conds, dict):
                        return
                    if enable and not pinned_mask_injected:
                        zero_mask = torch.zeros((1, 1, aud_shape[2], aud_shape[3]), dtype=torch.float32, device=x_cur.device)
                        for cl in guider.conds.values():
                            if isinstance(cl, list):
                                for entry in cl:
                                    entry.setdefault("model_conds", {})["audio_denoise_mask"] = comfy.conds.CONDRegular(zero_mask)
                        pinned_mask_injected = True
                    elif not enable and pinned_mask_injected:
                        for cl in guider.conds.values():
                            if isinstance(cl, list):
                                for entry in cl:
                                    mc = entry.get("model_conds")
                                    if isinstance(mc, dict):
                                        mc.pop("audio_denoise_mask", None)
                        pinned_mask_injected = False

                _INT_STATE["active"] = True
                _INT_STATE["pk_weights"] = pk_weights
                _INT_STATE["pk_alpha"] = float(platos_key_alpha)
                _INT_STATE["tail_shield_start"] = 50
                _INT_STATE["v2a_boost"] = float(v2a_head_boost)
                _INT_STATE["aud_loop_passes"] = 0
                try:
                    z_a_pack = (z_a_lead.to(device=x_cur.device, dtype=x_cur.dtype) * audio_scale).reshape(1, -1)
                    for i in range(n_steps):
                        si = sigmas[i]
                        sn = sigmas[i + 1]
                        sv = float(si)
                        _INT_STATE["step_idx"] = i
                        _INT_STATE["sigma"] = sv

                        if lead_audio_guide_mode == "clean_pin" and sv > 1e-6:
                            sa = float(_mm.time_shift_sigma(torch.tensor(sv), shift_v, shift_a))
                            x_cur[..., vid_n:] = (z_a_lead.to(device=x_cur.device, dtype=x_cur.dtype) * (sv / max(sa, 1e-6))).reshape(1, -1)
                            _set_clean_audio_mask(True)
                        elif lead_audio_guide_mode == "geodesic":
                            # Inject clean Base-H3 audio onto geodesic! At Step 0 (sv=1.0), blend at
                            # effective audio sigma 0.45 so V<-A heads IMMEDIATELY hear real rhythmic audio!
                            eff_s = 0.45 if i == 0 else sv
                            x_cur[..., vid_n:] = (1.0 - eff_s) * z_a_pack + eff_s * eps_a_pack

                        den = model(x_cur, si * s_in, **extra_args)
                        if callback is not None:
                            callback({"x": x_cur, "i": i, "sigma": si, "sigma_hat": si, "denoised": den})
                        if float(sn) <= 0.0:
                            x_cur = den.clone()
                            break
                        d = (x_cur - den) / si
                        x_cur = x_cur + (sn - si) * d
                finally:
                    _set_clean_audio_mask(False)
                    _INT_STATE["active"] = False
                    _INT_STATE["v2a_boost"] = 1.0

                # Pass 4: Optional quick micro-polish of Base-H3 audio on the newly audio-steered video
                z_a_out = z_a_lead
                if int(final_polish_steps) > 0 and float(final_polish_denoise) > 0.0:
                    z_v_fin = x_cur[..., :vid_n].reshape(vid_shape)
                    print(f"[H3MechInt] Split-Step-0: Final Base-H3 polish {final_polish_steps}st d={final_polish_denoise:.2f}...", flush=True)
                    try:
                        z_a_out = isync._run_base_audio_pivot(
                            base_model, conditioning, z_v_fin, z_a_lead,
                            steps=int(final_polish_steps), denoise=float(final_polish_denoise),
                            seed=seed + 2337,
                        )
                    finally:
                        cmm.load_models_gpu([fast_mp])
                if float(ngram_smooth_alpha) > 0.0:
                    z_a_out = _apply_40hz_ngram_filter(z_a_out, float(ngram_smooth_alpha))
                x_cur[..., vid_n:] = (z_a_out.to(device=x_cur.device, dtype=x_cur.dtype) * audio_scale).reshape(1, -1)
                return x_cur

            # -----------------------------------------------------------------
            # Mode B: Fast Native 2-Step/4-Step with In-Flight Surgical Hooks
            # (Plato's Key / Base Tail Shield / V<-A Boost / Sync-Band Loop / 40Hz N-Gram)
            # -----------------------------------------------------------------
            want_tail = (has_av and base_model is not None and 0 <= int(base_tail_shield_start) < 50)
            step_ctr = {"n": 0}

            class _IntModelProxy:
                def __init__(self, orig):
                    self._orig = orig

                def __getattr__(self, name):
                    return getattr(self._orig, name)

                def __call__(self, x_in, sigma_in, **m_kw):
                    idx = step_ctr["n"]
                    sv = float(sigma_in.flatten()[0].item())
                    _INT_STATE["step_idx"] = idx
                    _INT_STATE["sigma"] = sv
                    _INT_STATE["tail_capture"] = None
                    step_ctr["n"] += 1

                    den = self._orig(x_in, sigma_in, **m_kw)

                    if want_tail and _INT_STATE["tail_capture"] is not None:
                        tcap = _INT_STATE["tail_capture"]
                        _INT_STATE["tail_capture"] = None
                        audio_src_packed = x_in[..., vid_n:].reshape(aud_shape)
                        try:
                            z_a0_base = _run_base_tail_audio_override(base_model, tcap, audio_src_packed, sv)
                        finally:
                            tcap["kv_ctx"].clear()
                            del tcap
                            cmm.load_models_gpu([fast_mp])
                        den = den.clone()
                        den[..., vid_n:] = (z_a0_base.to(device=den.device, dtype=den.dtype) * audio_scale).reshape(1, -1)
                    return den

            _INT_STATE["active"] = True
            _INT_STATE["pk_weights"] = pk_weights
            _INT_STATE["pk_alpha"] = float(platos_key_alpha)
            _INT_STATE["tail_shield_start"] = int(base_tail_shield_start) if want_tail else 50
            _INT_STATE["v2a_boost"] = float(v2a_head_boost)
            _INT_STATE["aud_loop_passes"] = int(sync_band_audio_loops)
            _INT_STATE["aud_loop_alpha"] = float(sync_band_loop_alpha)
            try:
                out = inner_fn(_IntModelProxy(model), x, sigmas, extra_args=extra_args, callback=callback, disable=disable, **kw)
            finally:
                _INT_STATE["active"] = False
                _INT_STATE["pk_weights"] = None
                _INT_STATE["tail_capture"] = None
                _INT_STATE["v2a_boost"] = 1.0
                _INT_STATE["aud_loop_passes"] = 0

            if has_av and base_model is not None and conditioning is not None and int(final_polish_steps) > 0 and float(final_polish_denoise) > 0.0:
                isync = _int_sync()
                z_v_fin = out[..., :vid_n].reshape(vid_shape)
                z_a_seed = out[..., vid_n:].reshape(aud_shape) / audio_scale
                print(f"[H3MechInt] Mode-B Base-H3 audio polish {final_polish_steps}st d={final_polish_denoise:.2f} on synced video...", flush=True)
                try:
                    z_a_pol = isync._run_base_audio_pivot(
                        base_model, conditioning, z_v_fin, z_a_seed,
                        steps=int(final_polish_steps), denoise=float(final_polish_denoise),
                        seed=seed + 2337,
                    )
                finally:
                    cmm.load_models_gpu([fast_mp])
                out = out.clone()
                out[..., vid_n:] = (z_a_pol.to(device=out.device, dtype=out.dtype) * audio_scale).reshape(1, -1)

            if has_av and float(ngram_smooth_alpha) > 0.0:
                za_fin = out[..., vid_n:].reshape(aud_shape) / audio_scale
                za_sm = _apply_40hz_ngram_filter(za_fin, float(ngram_smooth_alpha))
                out = out.clone()
                out[..., vid_n:] = (za_sm.to(device=out.device, dtype=out.dtype) * audio_scale).reshape(1, -1)

            return out

        return (comfy.samplers.KSAMPLER(wrapped_sample, extra_options=inner_extra, inpaint_options=sampler.inpaint_options),)


NODE_CLASS_MAPPINGS = {
    "H3MechInterventionSampler": H3MechInterventionSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3MechInterventionSampler": "H3 Mech-Interp Zero-Backprop Intervention Sampler",
}

try:
    _install_int_patches()
    print("[H3MechInt] Installed _run_blocks intervention hook at startup.", flush=True)
except Exception as _e:
    print(f"[H3MechInt] Deferred startup hook: {_e}", flush=True)
