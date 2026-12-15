"""Experimental Stage-1 / Single-Stage Audio-Video Lab for MiniMax-H3 (Tracks 1 & 2).

Implements four zero-training inference mechanisms inside one guarded sampler node
(H3AVStage1Lab), scoped strictly to a single sampling call and disarmed in finally:

  Track 1a — High-sigma Full-Block Damped RYS:
      Repeats blocks[rys_start:rys_end] once when rys_min_sigma <= sigma <= rys_max_sigma,
      blending per modality (separate alpha for video vs audio; text unchanged).
  Track 1b — Attention-Only Damped RYS (rys_mode="attn_only"):
      Skips the 14,336-wide SwiGLU MLP during the repeated middle-block pass, running
      only norm1 -> adaln_msa -> attn -> gate_msa (>60% cheaper, zero FFN contrast shift).
  Track 2a — D0 Audio-Shielded Turbo LoRA (DeTangle token-role delta masking):
      Loads a turbo LoRA's (A, B) pairs for blocks.0..49 onto VRAM and subtracts
      shield_strength * (x_aud @ A.T) @ B.T ONLY on the contiguous audio slice [aa:ab]
      inside qkv_proj / out_proj / fc1 / fc2 (including exact SwiGLU activation for fc2).
      At shield_strength=1.0, audio tokens execute exact un-distilled Base H3 weights
      while video tokens run 100% Pika 6-step turbo at full fused speed.
  Track 2b — Audio-Only K/V-Cached Micro-Loop:
      Reuses cached video+text K/V from the main block pass and runs extra passes ONLY
      on the ~400 audio tokens (attending to cached video+text K/V + updated audio K/V),
      blending audio hidden states with damped audio_loop_alpha (~45x cheaper than full loop).
"""
from __future__ import annotations

import os
import torch
import torch.nn.functional as F

_AV_LAB = {
    "active": False,
    "sigma": 1.0,
    # Track 1: RYS
    "rys_mode": "off",          # "off" | "full" | "attn_only" | "temporal_only" | "coarse2x"
    "rys_start": 16,
    "rys_end": 32,
    "rys_alpha_vid": 0.0,
    "rys_alpha_aud": 0.0,
    "rys_min_sigma": 0.75,
    "rys_max_sigma": 0.99,
    # Track 2a: D0 Audio Shield (now supports surgical block range [shield_start, shield_end)!)
    "shield_weights": None,     # dict[int, dict[str, tuple[Tensor, Tensor]]]
    "shield_strength": 0.0,
    "shield_scope": "all",      # "all" | "attn_only" | "mlp_only"
    "shield_start": 0,
    "shield_end": 50,
    "shield_min_sigma": 0.0,
    "shield_max_sigma": 1.01,
    # Track 2b: Audio-Only K/V-Cached Micro-Loop
    "audio_loop_passes": 0,
    "audio_loop_alpha": 0.25,
    "audio_loop_start": 16,
    "audio_loop_end": 36,
    "audio_loop_min_sigma": 0.75,
    "audio_loop_max_sigma": 1.01,
    "audio_loop_attn_only": False,
    # Track 4: Base-vs-Pika 50-block + thin-QR SVD X-ray
    "xray_path": "",
    "xray_records": None,
}

_LORA_CACHE: dict[tuple[str, str], dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]]] = {}


def _swiglu_eager(x: torch.Tensor) -> torch.Tensor:
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up


def load_pika_block_factors(lora_path: str, device: torch.device, dtype: torch.dtype = torch.bfloat16):
    """Load blocks.0..49 (lora_A, lora_B) pairs directly onto device, cached by (path, device)."""
    key = (os.path.abspath(lora_path), str(device))
    if key in _LORA_CACHE:
        return _LORA_CACHE[key]
    from safetensors import safe_open

    factors: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    targets = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
    with safe_open(lora_path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for idx in range(64):
            prefix = f"diffusion_model.blocks.{idx}."
            if f"{prefix}attn.qkv_proj.lora_A.weight" not in keys:
                if idx >= 50:
                    break
                continue
            blk_map: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            for name in targets:
                ka = f"{prefix}{name}.lora_A.weight"
                kb = f"{prefix}{name}.lora_B.weight"
                if ka in keys and kb in keys:
                    a_t = f.get_tensor(ka).to(device=device, dtype=dtype, non_blocking=True)
                    b_t = f.get_tensor(kb).to(device=device, dtype=dtype, non_blocking=True)
                    blk_map[name] = (a_t, b_t)
            if blk_map:
                factors[idx] = blk_map
    _LORA_CACHE[key] = factors
    return factors


def _lora_delta(x: torch.Tensor, ab: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Compute (x @ A.T) @ B.T in x's dtype."""
    a_t, b_t = ab
    if a_t.device != x.device or a_t.dtype != x.dtype:
        a_t = a_t.to(device=x.device, dtype=x.dtype)
        b_t = b_t.to(device=x.device, dtype=x.dtype)
    return F.linear(F.linear(x, a_t), b_t)


def find_segment_span(layout, kind: str) -> tuple[int, int] | None:
    if layout is None or not hasattr(layout, "segments"):
        return None
    for a, b, k in layout.segments:
        if k == kind:
            return (int(a), int(b))
    return None


def find_mod_row_for_span(mod_segments, a: int, b: int):
    for sa, sb, row in mod_segments:
        if sa == a and sb == b:
            return row
    return None


def _apply_rms_rope(attn_mod, q: torch.Tensor, k: torch.Tensor, rope_freqs: torch.Tensor | None):
    """Apply MiniMaxH3 Attention's per-head RMSNorm + split-half RoPE to [S, H, D] q, k."""
    s = q.shape[0]
    if rope_freqs is not None:
        import comfy.model_management
        import comfy.quant_ops
        q4 = q.view(1, s, attn_mod.heads, attn_mod.head_dim).contiguous()
        k4 = k.view(1, s, attn_mod.heads, attn_mod.head_dim).contiguous()
        qw = comfy.model_management.cast_to(attn_mod.q_norm.weight, device=q.device)
        kw = comfy.model_management.cast_to(attn_mod.k_norm.weight, device=k.device)
        rot = rope_freqs.shape[-3] * 2
        if comfy.model_management.in_training:
            q4, k4 = comfy.quant_ops.ck.rms_rope_split_half(
                q4, k4, rope_freqs, qw, kw, epsilon=attn_mod.q_norm.eps, rot_dim=rot)
        else:
            comfy.quant_ops.ck.rms_rope_split_half_(
                q4, k4, rope_freqs, qw, kw, epsilon=attn_mod.q_norm.eps, rot_dim=rot)
        return q4[0], k4[0]
    return attn_mod.q_norm(q), attn_mod.k_norm(k)


def _sdpa_call(attn_mod, q_shd: torch.Tensor, k_shd: torch.Tensor, v_shd: torch.Tensor, transformer_options: dict):
    """Run ComfyUI's optimized_attention on [Sq, H, D], [Sk, H, D], [Sk, H, D] -> [Sq, H*D]."""
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
    q_c = AttentionTensorContainer(q_shd.transpose(0, 1).unsqueeze(0))
    k_c = AttentionTensorContainer(k_shd.transpose(0, 1).unsqueeze(0))
    v_c = AttentionTensorContainer(v_shd.transpose(0, 1).unsqueeze(0))
    out = optimized_attention(
        q_c, k_c, v_c, attn_mod.heads,
        preferred_attention=attn_mod.comfy_attention,
        mask=None, skip_reshape=True,
        transformer_options=transformer_options,
    )
    return out.squeeze(0)


def run_block_custom(
    blk,
    x: torch.Tensor,
    t_emb: torch.Tensor,
    mod_segments,
    rope_freqs: torch.Tensor | None,
    transformer_options: dict,
    *,
    audio_span: tuple[int, int] | None = None,
    shield_blk: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    shield_strength: float = 0.0,
    shield_scope: str = "all",
    attn_only: bool = False,
    return_kv: bool = False,
):
    """Execute one MiniMaxH3 DiTBlock with optional D0 audio shielding, attn-only mode, and K/V capture."""
    import comfy.ldm.minimax.model as _mm
    import comfy.ops

    do_shield = (
        audio_span is not None
        and shield_blk is not None
        and shield_strength > 0.0
    )
    shield_attn = do_shield and shield_scope in ("all", "attn_only")
    shield_mlp = do_shield and shield_scope in ("all", "mlp_only")

    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = blk.adaln_proj(t_emb)

    # --- MSA ---
    h1 = _mm._mod_scale_shift(blk.norm1(x), shift_msa, scale_msa, mod_segments)
    if shield_attn or return_kv:
        s = h1.shape[0]
        inner = blk.attn.heads * blk.attn.head_dim
        qkv = blk.attn.qkv_proj(h1)
        if shield_attn and "attn.qkv_proj" in shield_blk:
            aa, ab = audio_span
            qkv = qkv.clone()
            qkv[aa:ab] = qkv[aa:ab] - float(shield_strength) * _lora_delta(h1[aa:ab], shield_blk["attn.qkv_proj"])
        q, k, v = qkv.split(inner, dim=-1)
        q = q.view(s, blk.attn.heads, blk.attn.head_dim)
        k = k.view(s, blk.attn.heads, blk.attn.head_dim)
        v = v.view(s, blk.attn.heads, blk.attn.head_dim)
        q, k = _apply_rms_rope(blk.attn, q, k, rope_freqs)
        kv_cache = (k, v) if return_kv else None
        sdpa_out = _sdpa_call(blk.attn, q, k, v, transformer_options)
        attn_out = blk.attn.out_proj(sdpa_out)
        if shield_attn and "attn.out_proj" in shield_blk:
            aa, ab = audio_span
            attn_out = attn_out.clone()
            attn_out[aa:ab] = attn_out[aa:ab] - float(shield_strength) * _lora_delta(sdpa_out[aa:ab], shield_blk["attn.out_proj"])
    else:
        kv_cache = None
        attn_out = blk.attn(h1, rope_freqs=rope_freqs, transformer_options=transformer_options)

    x = _mm._mod_gate(x, gate_msa, attn_out, mod_segments)

    if attn_only:
        return (x, kv_cache) if return_kv else x

    # --- MLP ---
    h2 = _mm._mod_scale_shift(blk.norm2(x), shift_mlp, scale_mlp, mod_segments)
    if shield_mlp:
        aa, ab = audio_span
        u = blk.mlp.fc1(h2)
        if "mlp.fc1" in shield_blk:
            u = u.clone()
            u[aa:ab] = u[aa:ab] - float(shield_strength) * _lora_delta(h2[aa:ab], shield_blk["mlp.fc1"])
        mlp_out = comfy.ops.linear_input_act(blk.mlp.fc2, u, "swiglu")
        if "mlp.fc2" in shield_blk:
            act_aud = _swiglu_eager(u[aa:ab])
            mlp_out = mlp_out.clone()
            mlp_out[aa:ab] = mlp_out[aa:ab] - float(shield_strength) * _lora_delta(act_aud, shield_blk["mlp.fc2"])
    else:
        mlp_out = blk.mlp(h2)

    x = _mm._mod_gate(x, gate_mlp, mlp_out, mod_segments)
    return (x, kv_cache) if return_kv else x


def run_audio_micro_pass(
    blk,
    h_aud: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    audio_span: tuple[int, int],
    t_emb: torch.Tensor,
    audio_mod_row,
    rope_freqs: torch.Tensor | None,
    transformer_options: dict,
    *,
    shield_blk: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    shield_strength: float = 0.0,
    shield_scope: str = "all",
    attn_only: bool = False,
) -> torch.Tensor:
    """Run one audio-only pass through blk, reusing cached video+text K/V from k_full/v_full."""
    import comfy.ldm.minimax.model as _mm
    import comfy.ops

    aa, ab = audio_span
    n_aud = ab - aa
    aud_seg = [(0, n_aud, audio_mod_row)]
    do_shield = shield_blk is not None and shield_strength > 0.0
    shield_attn = do_shield and shield_scope in ("all", "attn_only")
    shield_mlp = do_shield and shield_scope in ("all", "mlp_only")

    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = blk.adaln_proj(t_emb)

    # Audio-only QKV
    h1 = _mm._mod_scale_shift(blk.norm1(h_aud), shift_msa, scale_msa, aud_seg)
    inner = blk.attn.heads * blk.attn.head_dim
    qkv = blk.attn.qkv_proj(h1)
    if shield_attn and "attn.qkv_proj" in shield_blk:
        qkv = qkv - float(shield_strength) * _lora_delta(h1, shield_blk["attn.qkv_proj"])
    q_a, k_a, v_a = qkv.split(inner, dim=-1)
    q_a = q_a.view(n_aud, blk.attn.heads, blk.attn.head_dim)
    k_a = k_a.view(n_aud, blk.attn.heads, blk.attn.head_dim)
    v_a = v_a.view(n_aud, blk.attn.heads, blk.attn.head_dim)
    rope_aud = rope_freqs[:, aa:ab] if rope_freqs is not None else None
    q_a, k_a = _apply_rms_rope(blk.attn, q_a, k_a, rope_aud)

    # Splice updated audio K/V into cached full-sequence K/V without touching video/text K/V
    k_ctx = torch.cat([k_full[:aa], k_a, k_full[ab:]], dim=0)
    v_ctx = torch.cat([v_full[:aa], v_a, v_full[ab:]], dim=0)

    sdpa_out = _sdpa_call(blk.attn, q_a, k_ctx, v_ctx, transformer_options)
    attn_out = blk.attn.out_proj(sdpa_out)
    if shield_attn and "attn.out_proj" in shield_blk:
        attn_out = attn_out - float(shield_strength) * _lora_delta(sdpa_out, shield_blk["attn.out_proj"])
    h_aud = _mm._mod_gate(h_aud, gate_msa, attn_out, aud_seg)

    if attn_only:
        return h_aud

    # Audio-only MLP
    h2 = _mm._mod_scale_shift(blk.norm2(h_aud), shift_mlp, scale_mlp, aud_seg)
    if shield_mlp:
        u = blk.mlp.fc1(h2)
        if "mlp.fc1" in shield_blk:
            u = u - float(shield_strength) * _lora_delta(h2, shield_blk["mlp.fc1"])
        mlp_out = comfy.ops.linear_input_act(blk.mlp.fc2, u, "swiglu")
        if "mlp.fc2" in shield_blk:
            act_aud = _swiglu_eager(u)
            mlp_out = mlp_out - float(shield_strength) * _lora_delta(act_aud, shield_blk["mlp.fc2"])
    else:
        mlp_out = blk.mlp(h2)

    return _mm._mod_gate(h_aud, gate_mlp, mlp_out, aud_seg)


def _run_coarse2x_rys_window(
    mm_model,
    h_in: torch.Tensor,
    ls: int,
    le: int,
    t_emb: torch.Tensor,
    mod_segments,
    layout,
    transformer_options: dict,
    *,
    attn_only: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Track 5: Spatially pool video tokens 2x2 (~4x fewer tokens, ~10-16x cheaper attention!),
    run blocks[ls:le] on [text | full_audio | coarse_2x2_video], and return
    (upsampled_temporal_video_delta, audio_delta).
    """
    import comfy.ldm.minimax.model as _mm

    video_span = find_segment_span(layout, "video")
    audio_span = find_segment_span(layout, "audio")
    if video_span is None or not hasattr(layout, "signature"):
        return torch.zeros_like(h_in), None

    va, vb = video_span
    _, lt, lat_h, lat_w, _ = layout.signature
    ph, pw = lat_h // 2, lat_w // 2
    if lt <= 1 or ph < 2 or pw < 2 or (vb - va) != lt * ph * pw:
        return torch.zeros_like(h_in), None

    # Build 2x2 pooled video tokens (trim odd edge by 1 if needed, pad back with 0 delta)
    ch, cw = ph // 2, pw // 2
    D = h_in.shape[-1]
    h_vid = h_in[va:vb].view(lt, ph, pw, D)
    h_crop = h_vid[:, : ch * 2, : cw * 2, :]
    h_coarse = h_crop.view(lt, ch, 2, cw, 2, D).mean(dim=(2, 4)).reshape(lt * ch * cw, D)

    # Matching 2x2 averaged RoPE position_ids
    pos_prefix = layout.position_ids[:va]
    pos_vid = layout.position_ids[va:vb].view(lt, ph, pw, 3)[:, : ch * 2, : cw * 2, :]
    pos_coarse = pos_vid.view(lt, ch, 2, cw, 2, 3).mean(dim=(2, 4)).reshape(lt * ch * cw, 3)
    pos_new = torch.cat([pos_prefix, pos_coarse], dim=0)
    rope_c = _mm.rope_rotation_table(mm_model.rope_freqs(pos_new, h_in.device), h_in.dtype)

    # Remap mod_segments cleanly (prefix unchanged, video segment shortened to lt*ch*cw)
    n_c = lt * ch * cw
    mod_c = []
    for a, b, row in mod_segments:
        if a == va and b == vb:
            mod_c.append((va, va + n_c, row))
        else:
            mod_c.append((a, b, row))

    h_seq_init = torch.cat([h_in[:va], h_coarse], dim=0)
    h_seq = h_seq_init.clone()
    for idx in range(ls, le):
        transformer_options["block_index"] = idx
        blk = mm_model.blocks[idx]
        if attn_only:
            h_seq = run_block_custom(blk, h_seq, t_emb, mod_c, rope_c, transformer_options, attn_only=True)
        else:
            h_seq = blk(h_seq, t_emb, mod_c, rope_c, transformer_options=transformer_options)

    # Extract ONLY the temporal component of the coarse video delta (delta - mean_t(delta)),
    # then bilinearly upsample back to (ph, pw) so static spatial sharpness stays 100% untouched!
    delta_c = (h_seq[va:] - h_coarse).view(lt, ch, cw, D)
    delta_c_temp = delta_c - delta_c.mean(dim=0, keepdim=True)
    # Bilinear upsample [lt, D, ch, cw] -> [lt, D, ch*2, cw*2]
    up = F.interpolate(
        delta_c_temp.permute(0, 3, 1, 2).float(),
        size=(ch * 2, cw * 2), mode="bilinear", align_corners=False,
    ).permute(0, 2, 3, 1).to(h_in.dtype)
    delta_full = torch.zeros((lt, ph, pw, D), dtype=h_in.dtype, device=h_in.device)
    delta_full[:, : ch * 2, : cw * 2, :] = up
    aud_delta = None
    if audio_span is not None:
        aa, ab = audio_span
        aud_delta = h_seq[aa:ab] - h_in[aa:ab]
    return delta_full.reshape(lt * ph * pw, D), aud_delta


def _has_patch(fn, attr: str) -> bool:
    cur = fn
    seen = set()
    while cur is not None and id(cur) not in seen:
        if getattr(cur, attr, False):
            return True
        seen.add(id(cur))
        cur = getattr(cur, "_h3_prev", None)
    return False


def _install_av_lab_patches():
    import comfy.ldm.minimax.model as _mm

    if not _has_patch(_mm.MiniMaxH3Model._forward, "_h3_av_lab_sigma"):
        prev_fwd = _mm.MiniMaxH3Model._forward

        def patched_fwd(self, x, timestep, context, transformer_options={}, minimax_payload=None,
                        denoise_mask=None, audio_denoise_mask=None, **kwargs):
            if _AV_LAB["active"] and timestep is not None:
                _AV_LAB["sigma"] = float(timestep.flatten()[0]) / 1000.0
            return prev_fwd(
                self, x, timestep, context, transformer_options=transformer_options,
                minimax_payload=minimax_payload, denoise_mask=denoise_mask,
                audio_denoise_mask=audio_denoise_mask, **kwargs,
            )

        patched_fwd._h3_av_lab_sigma = True
        patched_fwd._h3_prev = prev_fwd
        _mm.MiniMaxH3Model._forward = patched_fwd

    if not _has_patch(_mm.MiniMaxH3Model._run_blocks, "_h3_av_lab_blocks"):
        prev_run = _mm.MiniMaxH3Model._run_blocks

        def patched_run(self, h, t_emb, mod_segments, layout, transformer_options):
            st = _AV_LAB
            if not st["active"]:
                return prev_run(self, h, t_emb, mod_segments, layout, transformer_options)

            sigma = float(st["sigma"])
            n_blocks = len(self.blocks)
            audio_span = find_segment_span(layout, "audio")
            video_span = find_segment_span(layout, "video")
            audio_mod_row = find_mod_row_for_span(mod_segments, *audio_span) if audio_span else None

            do_rys = (
                st["rys_mode"] in ("full", "attn_only", "temporal_only", "coarse2x")
                and (st["rys_alpha_vid"] > 0.0 or st["rys_alpha_aud"] > 0.0)
                and st["rys_min_sigma"] <= sigma <= st["rys_max_sigma"]
                and st["rys_end"] > st["rys_start"]
            )
            do_shield = (
                audio_span is not None
                and st["shield_weights"] is not None
                and st["shield_strength"] > 0.0
                and st["shield_min_sigma"] <= sigma <= st["shield_max_sigma"]
            )
            do_aud_loop = (
                audio_span is not None
                and audio_mod_row is not None
                and st["audio_loop_passes"] > 0
                and st["audio_loop_alpha"] > 0.0
                and st["audio_loop_min_sigma"] <= sigma <= st["audio_loop_max_sigma"]
                and st["audio_loop_end"] > st["audio_loop_start"]
            )
            do_xray = bool(st.get("xray_path")) and st["shield_weights"] is not None
            do_gate_cap = bool(st.get("gate_capture_path")) and (st["rys_min_sigma"] <= sigma <= st["rys_max_sigma"])

            if not (do_rys or do_shield or do_aud_loop or do_xray or do_gate_cap):
                return prev_run(self, h, t_emb, mod_segments, layout, transformer_options)

            device = h.device
            rope_freqs = _mm.rope_rotation_table(self.rope_freqs(layout.position_ids, device), h.dtype)
            shield_map = st["shield_weights"] if (do_shield or do_xray) else None
            sh_s = float(st["shield_strength"]) if do_shield else 0.0
            sh_scope = str(st["shield_scope"])

            if do_xray and not (do_rys or do_shield or do_aud_loop):
                # Pure non-invasive X-ray pass: runs exact normal blocks while logging Pika delta norms
                # across audio, video_temporal (h_v - mean_t), and video_spatial (mean_t) + SVD input energy.
                import comfy.ops as _cops
                recs = st.get("xray_records")
                if recs is None:
                    recs = {"steps": [], "svd_aud_e": {}, "svd_vid_e": {}}
                    st["xray_records"] = recs
                step_rec = {"sigma": round(sigma, 4), "blocks": {}}
                # Recover latent_t for video temporal/spatial split
                lt = int(layout.signature[1]) if hasattr(layout, "signature") else 1
                va, vb = video_span if video_span is not None else (0, 0)
                aa, ab = audio_span if audio_span is not None else (0, 0)
                rpf = (vb - va) // max(lt, 1) if (vb > va and lt > 0) else 0

                def _split_norms(delta_v: torch.Tensor, base_v: torch.Tensor):
                    # delta_v / base_v: [N_v, D] -> temporal = d - mean_t(d), spatial = mean_t(d)
                    if rpf > 0 and delta_v.shape[0] == lt * rpf:
                        dv3 = delta_v.float().view(lt, rpf, -1)
                        bv3 = base_v.float().view(lt, rpf, -1)
                        dv_sp = dv3.mean(dim=0, keepdim=True)
                        dv_tp = dv3 - dv_sp
                        bv_sp = bv3.mean(dim=0, keepdim=True)
                        bv_tp = bv3 - bv_sp
                        sp_r = float(dv_sp.norm() / (bv_sp.norm() + 1e-6))
                        tp_r = float(dv_tp.norm() / (bv_tp.norm() + 1e-6))
                        return sp_r, tp_r
                    tot = float(delta_v.float().norm() / (base_v.float().norm() + 1e-6))
                    return tot, tot

                for i in range(n_blocks):
                    blk = self.blocks[i]
                    transformer_options["block_index"] = i
                    s_blk = shield_map.get(i)
                    if s_blk is not None:
                        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = blk.adaln_proj(t_emb)
                        h1 = _mm._mod_scale_shift(blk.norm1(h), shift_msa, scale_msa, mod_segments)
                        blk_stats = {}
                        # Measure qkv_proj Pika delta on audio vs video_spatial vs video_temporal
                        if "attn.qkv_proj" in s_blk:
                            ab_qkv = s_blk["attn.qkv_proj"]
                            if ab > aa:
                                d_a = _lora_delta(h1[aa:ab], ab_qkv)
                                y_a = blk.attn.qkv_proj(h1[aa:ab])
                                blk_stats["qkv_aud"] = round(float(d_a.float().norm() / ((y_a - d_a).float().norm() + 1e-6)), 4)
                                # Accumulate input Gram projection energy A @ x for SVD attribution (blocks every 5 or all)
                                z_a = F.linear(h1[aa:ab], ab_qkv[0].to(h1.dtype)).float()
                                z_v = F.linear(h1[va:vb:max(1, (vb - va) // 512)], ab_qkv[0].to(h1.dtype)).float()
                                key_s = f"b{i}.qkv"
                                recs["svd_aud_e"][key_s] = (recs["svd_aud_e"].get(key_s, 0) + (z_a ** 2).mean(dim=0).cpu())
                                recs["svd_vid_e"][key_s] = (recs["svd_vid_e"].get(key_s, 0) + (z_v ** 2).mean(dim=0).cpu())
                            if vb > va:
                                d_v = _lora_delta(h1[va:vb], ab_qkv)
                                y_v = blk.attn.qkv_proj(h1[va:vb])
                                sp_r, tp_r = _split_norms(d_v, y_v - d_v)
                                blk_stats["qkv_vsp"] = round(sp_r, 4)
                                blk_stats["qkv_vtp"] = round(tp_r, 4)
                        # Run actual attention cleanly
                        attn_out = blk.attn(h1, rope_freqs=rope_freqs, transformer_options=transformer_options)
                        h = _mm._mod_gate(h, gate_msa, attn_out, mod_segments)
                        h2 = _mm._mod_scale_shift(blk.norm2(h), shift_mlp, scale_mlp, mod_segments)
                        if "mlp.fc1" in s_blk:
                            ab_fc1 = s_blk["mlp.fc1"]
                            if ab > aa:
                                d_a = _lora_delta(h2[aa:ab], ab_fc1)
                                y_a = blk.mlp.fc1(h2[aa:ab])
                                blk_stats["fc1_aud"] = round(float(d_a.float().norm() / ((y_a - d_a).float().norm() + 1e-6)), 4)
                                z_a = F.linear(h2[aa:ab], ab_fc1[0].to(h2.dtype)).float()
                                z_v = F.linear(h2[va:vb:max(1, (vb - va) // 512)], ab_fc1[0].to(h2.dtype)).float()
                                key_s = f"b{i}.fc1"
                                recs["svd_aud_e"][key_s] = (recs["svd_aud_e"].get(key_s, 0) + (z_a ** 2).mean(dim=0).cpu())
                                recs["svd_vid_e"][key_s] = (recs["svd_vid_e"].get(key_s, 0) + (z_v ** 2).mean(dim=0).cpu())
                            if vb > va:
                                d_v = _lora_delta(h2[va:vb], ab_fc1)
                                y_v = blk.mlp.fc1(h2[va:vb])
                                sp_r, tp_r = _split_norms(d_v, y_v - d_v)
                                blk_stats["fc1_vsp"] = round(sp_r, 4)
                                blk_stats["fc1_vtp"] = round(tp_r, 4)
                        h = _mm._mod_gate(h, gate_mlp, blk.mlp(h2), mod_segments)
                        step_rec["blocks"][str(i)] = blk_stats
                    else:
                        h = blk(h, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options)
                recs["steps"].append(step_rec)
                return h

            ls = max(0, min(int(st["rys_start"]), n_blocks))
            le = max(ls, min(int(st["rys_end"]), n_blocks))
            als = max(0, min(int(st["audio_loop_start"]), n_blocks))
            ale = max(als, min(int(st["audio_loop_end"]), n_blocks))
            sh_lo = max(0, min(int(st.get("shield_start", 0)), n_blocks))
            sh_hi = max(sh_lo, min(int(st.get("shield_end", n_blocks)), n_blocks))

            def run_idx(idx: int, cur_h: torch.Tensor, *, attn_only: bool = False, want_aud_loop: bool = False):
                transformer_options["block_index"] = idx
                blk = self.blocks[idx]
                s_blk = shield_map.get(idx) if (shield_map is not None and sh_lo <= idx < sh_hi) else None
                need_kv = want_aud_loop and do_aud_loop and (als <= idx < ale)
                if s_blk is not None or attn_only or need_kv:
                    out = run_block_custom(
                        blk, cur_h, t_emb, mod_segments, rope_freqs, transformer_options,
                        audio_span=audio_span, shield_blk=s_blk,
                        shield_strength=sh_s, shield_scope=sh_scope,
                        attn_only=attn_only, return_kv=need_kv,
                    )
                    if need_kv:
                        cur_h, kv = out
                        k_full, v_full = kv
                        aa, ab = audio_span
                        h_aud_save = cur_h[aa:ab].clone()
                        h_aud = h_aud_save.clone()
                        for _ in range(int(st["audio_loop_passes"])):
                            h_aud = run_audio_micro_pass(
                                blk, h_aud, k_full, v_full, audio_span,
                                t_emb, audio_mod_row, rope_freqs, transformer_options,
                                shield_blk=s_blk, shield_strength=sh_s, shield_scope=sh_scope,
                                attn_only=bool(st["audio_loop_attn_only"]),
                            )
                        cur_h = cur_h.clone()
                        cur_h[aa:ab] = h_aud_save + float(st["audio_loop_alpha"]) * (h_aud - h_aud_save)
                        return cur_h
                    return out
                return blk(cur_h, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options)

            def _extract_vtemp(hv: torch.Tensor):
                if hasattr(layout, "signature"):
                    lt = int(layout.signature[1])
                    rpf = hv.shape[0] // max(lt, 1)
                    if lt > 1 and rpf * lt == hv.shape[0]:
                        v3 = hv.view(lt, rpf, -1)
                        return (v3 - v3.mean(dim=0, keepdim=True)).reshape(hv.shape[0], -1)
                return hv

            def _record_gate_cap(h_ref: torch.Tensor, dv_cap=None, da_cap=None):
                if not do_gate_cap:
                    return
                recs = st.get("gate_cap_records")
                if recs is None:
                    recs = []
                    st["gate_cap_records"] = recs
                rec = {"sigma": round(sigma, 4)}
                if video_span is not None:
                    va, vb = video_span
                    vt = _extract_vtemp(h_ref[va:vb])
                    stride = max(1, vt.shape[0] // 2048)
                    rec["h_vtemp"] = vt[::stride].detach().to(dtype=torch.bfloat16, device="cpu")
                    if dv_cap is not None:
                        rec["dv"] = dv_cap[::stride].detach().to(dtype=torch.bfloat16, device="cpu")
                if audio_span is not None:
                    aa, ab = audio_span
                    rec["h_aud"] = h_ref[aa:ab].detach().to(dtype=torch.bfloat16, device="cpu")
                    if da_cap is not None:
                        rec["da"] = da_cap.detach().to(dtype=torch.bfloat16, device="cpu")
                recs.append(rec)

            if not do_rys:
                for i in range(n_blocks):
                    h = run_idx(i, h, want_aud_loop=True)
                    if do_gate_cap and i == le - 1:
                        _record_gate_cap(h)
                return h

            # Prelude + first pass through [0 .. le-1]
            for i in range(le):
                h = run_idx(i, h, want_aud_loop=True)

            # Damped RYS repeat of [ls .. le-1]
            h_save = h.clone()
            av = float(st["rys_alpha_vid"])
            aa_alpha = float(st["rys_alpha_aud"])
            gate_w = st.get("rys_gate_weights")
            h_out = h_save
            dv_cap, da_cap = None, None
            if st["rys_mode"] == "coarse2x":
                v_delta, a_delta = _run_coarse2x_rys_window(
                    self, h_save, ls, le, t_emb, mod_segments, layout, transformer_options, attn_only=True,
                )
                dv_cap, da_cap = v_delta, a_delta
                if video_span is not None and av > 0.0:
                    va, vb = video_span
                    gv = gate_w["g_vid"].to(v_delta.device, v_delta.dtype) if (gate_w and "g_vid" in gate_w) else 1.0
                    h_out[va:vb] = h_save[va:vb] + av * (v_delta * gv)
                if audio_span is not None and aa_alpha > 0.0 and a_delta is not None:
                    aa, ab = audio_span
                    ga = gate_w["g_aud"].to(a_delta.device, a_delta.dtype) if (gate_w and "g_aud" in gate_w) else 1.0
                    h_out[aa:ab] = h_save[aa:ab] + aa_alpha * (a_delta * ga)
            else:
                rys_attn_only = st["rys_mode"] in ("attn_only", "temporal_only")
                h_loop = h
                for i in range(ls, le):
                    h_loop = run_idx(i, h_loop, attn_only=rys_attn_only, want_aud_loop=False)
                if video_span is not None:
                    va, vb = video_span
                    dv = h_loop[va:vb] - h_save[va:vb]
                    if st["rys_mode"] == "temporal_only":
                        dv = _extract_vtemp(dv)
                    dv_cap = dv
                    if av > 0.0:
                        gv = gate_w["g_vid"].to(dv.device, dv.dtype) if (gate_w and "g_vid" in gate_w) else 1.0
                        h_out[va:vb] = h_save[va:vb] + av * (dv * gv)
                if audio_span is not None:
                    aa, ab = audio_span
                    da = h_loop[aa:ab] - h_save[aa:ab]
                    da_cap = da
                    if aa_alpha > 0.0:
                        ga = gate_w["g_aud"].to(da.device, da.dtype) if (gate_w and "g_aud" in gate_w) else 1.0
                        h_out[aa:ab] = h_save[aa:ab] + aa_alpha * (da * ga)
            if do_gate_cap:
                _record_gate_cap(h_save, dv_cap=dv_cap, da_cap=da_cap)

            # Coda [le .. n_blocks-1]
            for i in range(le, n_blocks):
                h_out = run_idx(i, h_out, want_aud_loop=True)
            return h_out

        patched_run._h3_av_lab_blocks = True
        patched_run._h3_prev = prev_run
        _mm.MiniMaxH3Model._run_blocks = patched_run


class _AVLabSampler:
    def __init__(self, inner, cfg: dict):
        self._inner = inner
        self._cfg = cfg

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None,
               denoise_mask=None, disable_pbar=False):
        _install_av_lab_patches()
        cfg = self._cfg
        shield_weights = None
        if (cfg["shield_strength"] > 0.0 or cfg.get("xray_path")) and cfg["shield_lora_path"]:
            try:
                import comfy.model_management
                dev = comfy.model_management.get_torch_device()
            except Exception:
                dev = noise.device if hasattr(noise, "device") else torch.device("cpu")
            shield_weights = load_pika_block_factors(cfg["shield_lora_path"], device=dev)

        rys_gate_weights = None
        if cfg.get("rys_gate_path"):
            gp = cfg["rys_gate_path"]
            if os.path.exists(gp):
                rys_gate_weights = torch.load(gp, map_location="cpu", weights_only=True)

        prev = dict(_AV_LAB)
        _AV_LAB.update({
            "active": True,
            "sigma": float(sigmas[0]) if sigmas is not None and len(sigmas) > 0 else 1.0,
            "rys_mode": cfg["rys_mode"],
            "rys_start": cfg["rys_start"],
            "rys_end": cfg["rys_end"],
            "rys_alpha_vid": cfg["rys_alpha_vid"],
            "rys_alpha_aud": cfg["rys_alpha_aud"],
            "rys_min_sigma": cfg["rys_min_sigma"],
            "rys_max_sigma": cfg["rys_max_sigma"],
            "rys_gate_weights": rys_gate_weights,
            "gate_capture_path": cfg.get("gate_capture_path", ""),
            "gate_cap_records": None,
            "shield_weights": shield_weights,
            "shield_strength": cfg["shield_strength"],
            "shield_scope": cfg["shield_scope"],
            "shield_start": cfg.get("shield_start", 0),
            "shield_end": cfg.get("shield_end", 50),
            "shield_min_sigma": cfg["shield_min_sigma"],
            "shield_max_sigma": cfg["shield_max_sigma"],
            "audio_loop_passes": cfg["audio_loop_passes"],
            "audio_loop_alpha": cfg["audio_loop_alpha"],
            "audio_loop_start": cfg["audio_loop_start"],
            "audio_loop_end": cfg["audio_loop_end"],
            "audio_loop_min_sigma": cfg["audio_loop_min_sigma"],
            "audio_loop_max_sigma": cfg["audio_loop_max_sigma"],
            "audio_loop_attn_only": cfg["audio_loop_attn_only"],
            "xray_path": cfg.get("xray_path", ""),
            "xray_records": None,
        })
        try:
            res = self._inner.sample(
                model_wrap, sigmas, extra_args, callback, noise,
                latent_image=latent_image, denoise_mask=denoise_mask, disable_pbar=disable_pbar,
            )
            if cfg.get("xray_path") and _AV_LAB.get("xray_records") is not None:
                import json
                recs = _AV_LAB["xray_records"]
                out_obj = {
                    "steps": recs["steps"],
                    "svd_aud_over_vid_summary": {},
                }
                for k in sorted(recs["svd_aud_e"].keys()):
                    ae = recs["svd_aud_e"][k]
                    ve = recs["svd_vid_e"][k]
                    ratio = (ae / (ve + 1e-8)).tolist()
                    out_obj["svd_aud_over_vid_summary"][k] = {
                        "mean_ratio": round(float(sum(ratio) / max(len(ratio), 1)), 4),
                        "max_ratio": round(float(max(ratio)), 4),
                        "min_ratio": round(float(min(ratio)), 4),
                        "p90_ratio": round(float(sorted(ratio)[int(0.9 * len(ratio))]), 4),
                        "n_gt_2x": int(sum(1 for r in ratio if r > 2.0)),
                        "n_lt_05x": int(sum(1 for r in ratio if r < 0.5)),
                    }
                os.makedirs(os.path.dirname(os.path.abspath(cfg["xray_path"])), exist_ok=True)
                with open(cfg["xray_path"], "w") as f:
                    json.dump(out_obj, f, indent=2)
            if cfg.get("gate_capture_path") and _AV_LAB.get("gate_cap_records") is not None:
                os.makedirs(os.path.dirname(os.path.abspath(cfg["gate_capture_path"])), exist_ok=True)
                torch.save(_AV_LAB["gate_cap_records"], cfg["gate_capture_path"])
            return res
        finally:
            _AV_LAB.clear()
            _AV_LAB.update(prev)


class H3AVStage1Lab:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sampler": ("SAMPLER",),
                "rys_mode": (["off", "full", "attn_only", "temporal_only", "coarse2x"], {"default": "off"}),
                "rys_start": ("INT", {"default": 16, "min": 0, "max": 50}),
                "rys_end": ("INT", {"default": 32, "min": 0, "max": 50}),
                "rys_alpha_vid": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.5, "step": 0.01}),
                "rys_alpha_aud": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.5, "step": 0.01}),
                "rys_min_sigma": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.05, "step": 0.01}),
                "rys_max_sigma": ("FLOAT", {"default": 0.99, "min": 0.0, "max": 1.05, "step": 0.01}),
                "audio_shield_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "shield_scope": (["all", "attn_only", "mlp_only"], {"default": "all"}),
                "shield_min_sigma": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.05, "step": 0.01}),
                "shield_max_sigma": ("FLOAT", {"default": 1.01, "min": 0.0, "max": 1.05, "step": 0.01}),
                "shield_lora_path": ("STRING", {"default": ""}),
                "audio_loop_passes": ("INT", {"default": 0, "min": 0, "max": 8}),
                "audio_loop_alpha": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05}),
                "audio_loop_start": ("INT", {"default": 16, "min": 0, "max": 50}),
                "audio_loop_end": ("INT", {"default": 36, "min": 0, "max": 50}),
                "audio_loop_min_sigma": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.05, "step": 0.01}),
                "audio_loop_max_sigma": ("FLOAT", {"default": 1.01, "min": 0.0, "max": 1.05, "step": 0.01}),
                "audio_loop_attn_only": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "xray_path": ("STRING", {"default": ""}),
                "shield_start": ("INT", {"default": 0, "min": 0, "max": 50}),
                "shield_end": ("INT", {"default": 50, "min": 0, "max": 50}),
                "rys_gate_path": ("STRING", {"default": ""}),
                "gate_capture_path": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("SAMPLER",)
    RETURN_NAMES = ("sampler",)
    FUNCTION = "wrap"
    CATEGORY = "MAINodes/Experimental"

    def wrap(
        self, sampler, rys_mode, rys_start, rys_end, rys_alpha_vid, rys_alpha_aud,
        rys_min_sigma, rys_max_sigma, audio_shield_strength, shield_scope,
        shield_min_sigma, shield_max_sigma, shield_lora_path,
        audio_loop_passes, audio_loop_alpha, audio_loop_start, audio_loop_end,
        audio_loop_min_sigma, audio_loop_max_sigma, audio_loop_attn_only,
        xray_path="", shield_start=0, shield_end=50,
        rys_gate_path="", gate_capture_path="",
    ):
        cfg = {
            "rys_mode": rys_mode,
            "rys_start": int(rys_start),
            "rys_end": int(rys_end),
            "rys_alpha_vid": float(rys_alpha_vid),
            "rys_alpha_aud": float(rys_alpha_aud),
            "rys_min_sigma": float(rys_min_sigma),
            "rys_max_sigma": float(rys_max_sigma),
            "rys_gate_path": str(rys_gate_path).strip(),
            "gate_capture_path": str(gate_capture_path).strip(),
            "shield_strength": float(audio_shield_strength),
            "shield_scope": shield_scope,
            "shield_start": int(shield_start),
            "shield_end": int(shield_end),
            "shield_min_sigma": float(shield_min_sigma),
            "shield_max_sigma": float(shield_max_sigma),
            "shield_lora_path": str(shield_lora_path).strip(),
            "audio_loop_passes": int(audio_loop_passes),
            "audio_loop_alpha": float(audio_loop_alpha),
            "audio_loop_start": int(audio_loop_start),
            "audio_loop_end": int(audio_loop_end),
            "audio_loop_min_sigma": float(audio_loop_min_sigma),
            "audio_loop_max_sigma": float(audio_loop_max_sigma),
            "audio_loop_attn_only": bool(audio_loop_attn_only),
            "xray_path": str(xray_path).strip(),
        }
        return (_AVLabSampler(sampler, cfg),)


def _quant_fp8(t: torch.Tensor) -> tuple[torch.Tensor, float]:
    amax = float(t.abs().amax().item())
    scale = max(amax / 448.0, 1e-8)
    q = (t.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale


def _dequant_fp8(q: torch.Tensor, scale: float, dtype: torch.dtype) -> torch.Tensor:
    return q.to(dtype) * scale


def _run_text_audio_step_from_video_kv(
    mm_model,
    z_a: torch.Tensor,
    text_ctx: torch.Tensor,
    t_v: float,
    t_a: float,
    kv_vid_cache: list,
    audio_span: tuple[int, int],
    text_span: tuple[int, int] | None,
    text_tags,
    rope_freqs: torch.Tensor,
    compute_dtype: torch.dtype,
    transformer_options: dict,
    *,
    drop_text: bool = False,
) -> torch.Tensor:
    """Run fresh [text(t_v) | audio(t_a)] (or [audio(t_a)] when drop_text=True) through all 50 blocks
    attending to cached fp8 frozen-video K/V, then decode audio velocity through final_layer.
    """
    import comfy.ldm.minimax.model as _mm

    device = z_a.device
    aa, ab = audio_span
    n_aud = ab - aa
    audio_rows = _mm.pack_audio(z_a.to(torch.float32))
    h_aud = mm_model.audio_patch_proj(audio_rows).to(compute_dtype)

    use_text = (not drop_text) and (text_span is not None) and (text_span[1] > text_span[0]) and (text_span[0] == 0) and (text_span[1] == aa)
    if use_text:
        ta, tb = text_span
        h_ta = torch.cat([text_ctx[0].to(compute_dtype), h_aud], dim=0)
        unique_t = sorted({t_v, t_a})
        t_row = {t: idx for idx, t in enumerate(unique_t)}
        t_emb = mm_model._time_embedding(unique_t, device, compute_dtype)
        mod_ta = []
        rb_t = t_row[t_v] * 3
        if text_tags is not None:
            mod_ta.extend(_mm._tag_runs(ta, tb, rb_t, text_tags))
        else:
            mod_ta.append((ta, tb, rb_t + _mm.SEG_TAG["text"]))
        mod_ta.append((aa, ab, t_row[t_a] * 3 + _mm.SEG_TAG["audio"]))
        rope_ta = rope_freqs[:, :ab] if rope_freqs is not None else None
        n_ta = ab
    else:
        h_ta = h_aud
        unique_t = [t_a]
        t_row = {t_a: 0}
        t_emb = mm_model._time_embedding(unique_t, device, compute_dtype)
        mod_ta = [(0, n_aud, _mm.SEG_TAG["audio"])]
        rope_ta = rope_freqs[:, aa:ab] if rope_freqs is not None else None
        n_ta = n_aud

    for i, blk in enumerate(mm_model.blocks):
        k_q, k_sc, v_q, v_sc = kv_vid_cache[i]
        k_vid = _dequant_fp8(k_q, k_sc, compute_dtype)
        v_vid = _dequant_fp8(v_q, v_sc, compute_dtype)

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = blk.adaln_proj(t_emb)
        h1 = _mm._mod_scale_shift(blk.norm1(h_ta), shift_msa, scale_msa, mod_ta)
        inner = blk.attn.heads * blk.attn.head_dim
        q_ta, k_ta, v_ta = blk.attn.qkv_proj(h1).split(inner, dim=-1)
        q_ta = q_ta.view(n_ta, blk.attn.heads, blk.attn.head_dim)
        k_ta = k_ta.view(n_ta, blk.attn.heads, blk.attn.head_dim)
        v_ta = v_ta.view(n_ta, blk.attn.heads, blk.attn.head_dim)
        q_ta, k_ta = _apply_rms_rope(blk.attn, q_ta, k_ta, rope_ta)

        k_ctx = torch.cat([k_ta, k_vid], dim=0)
        v_ctx = torch.cat([v_ta, v_vid], dim=0)
        sdpa_out = _sdpa_call(blk.attn, q_ta, k_ctx, v_ctx, transformer_options)
        h_ta = _mm._mod_gate(h_ta, gate_msa, blk.attn.out_proj(sdpa_out), mod_ta)
        h2 = _mm._mod_scale_shift(blk.norm2(h_ta), shift_mlp, scale_mlp, mod_ta)
        h_ta = _mm._mod_gate(h_ta, gate_mlp, blk.mlp(h2), mod_ta)

    # Final audio output head
    fl = mm_model.final_layer
    shift, scale = fl.adaln_proj(t_emb)
    aud_slice = (aa, ab, t_row[t_a]) if use_text else (0, n_aud, 0)
    h_fin = fl._modulate(h_ta, shift, scale, aud_slice)
    if fl.pdd_steps == 1:
        a_out = fl.audio_out(h_fin)
    else:
        grid_a = _mm.pdd_grid(fl.pdd_steps, mm_model.sigma_shift_audio)
        a_out = _mm._pdd_head(fl.audio_out, h_fin, grid_a, 0, 1)
    return -_mm.unpack_audio(a_out).to(z_a.dtype)


class H3PostVideoAudioPass:
    """Track 2c (v2): Pure Base H3 Audio-Only Refinement on top of a frozen finished video latent.

    Freezes video_latent at VISUAL_COND_TIMESTEP (0.999) and caches ONLY the frozen video K/V
    in fp8 while running fresh [text(t_v) | audio(t_a)] at every Base H3 Euler step!
    Supports full generation (denoise=1.0) or Audio-to-Audio refinement (denoise=0.50..0.85)
    starting from Pika's synced Stage-1 audio latent, plus zero-extra-VRAM text-drop CFG.
    """
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
                "latent": ("LATENT",),
                "steps": ("INT", {"default": 16, "min": 2, "max": 40}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 1.0, "step": 0.05}),
                "cfg_scale": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 7.0, "step": 0.25}),
                "seed": ("INT", {"default": 20260923, "min": 0, "max": 2**31 - 1}),
                "kv_cache_mode": (["fp8", "exact"], {"default": "fp8"}),
                "kv_refresh_every": ("INT", {"default": 0, "min": 0, "max": 20}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "refine_audio"
    CATEGORY = "MAINodes/Experimental"

    @torch.no_grad()
    def refine_audio(self, model, conditioning, latent, steps, denoise, cfg_scale, seed, kv_cache_mode, kv_refresh_every):
        import comfy.ldm.minimax.model as _mm
        import comfy.model_management as cmm
        import comfy.nested_tensor as cnt

        cmm.load_models_gpu([model])
        base_m = model.model
        mm_model = base_m.diffusion_model
        device = cmm.get_torch_device()
        compute_dtype = base_m.get_dtype_inference()
        if kv_cache_mode == "fp8" and device.type == "cuda":
            torch.cuda.empty_cache()
            free_b, _ = torch.cuda.mem_get_info(device)
            # Estimate fp8 video KV cache bytes (~50 * 2 * S_vid * 7168 bytes) + 4 GiB margin
            av_tmp = latent["samples"].unbind()[0]
            est_s = int(av_tmp.shape[2]) * ((int(av_tmp.shape[3]) + 1) // 2) * ((int(av_tmp.shape[4]) + 1) // 2)
            need_b = 50 * 2 * est_s * 7168 + 4 * (1024 ** 3)
            if free_b < need_b:
                try:
                    cmm.free_memory(need_b, device, keep_loaded=[model])
                    torch.cuda.empty_cache()
                    free_b, _ = torch.cuda.mem_get_info(device)
                except Exception:
                    pass
            if free_b < need_b:
                print(f"[H3PostVideoAudioPass] free VRAM {free_b/1e9:.1f}GB < need {need_b/1e9:.1f}GB -> falling back to exact mode")
                kv_cache_mode = "exact"

        av_in = latent["samples"]
        z_v_vae, z_a_vae = av_in.unbind()
        # Normalize video & audio latents into model space (without sampler audio_scale)
        norm_in = base_m.latent_format.process_in(cnt.NestedTensor((z_v_vae.to(device), z_a_vae.to(device))))
        z_v, z_a_init = norm_in.unbind()
        z_v = z_v.to(device=device, dtype=compute_dtype)
        z_a_init = z_a_init.to(device=device, dtype=compute_dtype)

        # Prepare text conditioning + layout once
        cond_tensor, cond_dict = conditioning[0][0], conditioning[0][1]
        text_ctx = mm_model.preprocess_text_embeds(cond_tensor.to(device=device, dtype=compute_dtype))
        vs = z_v.shape
        layout = _mm.PackedLayout(
            text_ctx.shape[1], vs[2], (vs[3] + 1) // 2 * 2, (vs[4] + 1) // 2 * 2, z_a_init.shape[-1],
            keyframes=cond_dict.get("minimax_keyframes"), refs=cond_dict.get("minimax_refs"),
        )
        payload = {"audio_scale": 1.0, "layout": layout}
        text_tags = cond_dict.get("minimax_token_tags")
        if text_tags is not None:
            payload["text_token_tags"] = text_tags

        # Shifted audio sigma schedule (shift_a = 3.0)
        shift_a = float(mm_model.sigma_shift_audio)
        shift_v = float(mm_model.sigma_shift_video)
        s_base = torch.linspace(float(denoise), 0.0, int(steps) + 1)
        sigmas_a = (shift_a * s_base / (1.0 + (shift_a - 1.0) * s_base)).tolist()

        # Init noisy audio latent (Flow Matching: z_t = (1 - sigma) * z_0 + sigma * eps)
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1337)
        noise_a = torch.randn(z_a_init.shape, generator=gen, dtype=torch.float32).to(device=device, dtype=compute_dtype)
        s0 = float(sigmas_a[0])
        z_a = (1.0 - s0) * z_a_init + s0 * noise_a

        zero_v_mask = torch.zeros((1, 1, vs[2], vs[3], vs[4]), device=device, dtype=torch.float32)
        audio_span = find_segment_span(layout, "audio")
        text_span = find_segment_span(layout, "text")
        video_span = find_segment_span(layout, "video")
        # Only use compact video-KV cache when layout is standard contiguous [text | audio | video]
        can_compact_vid_kv = (
            audio_span is not None
            and video_span is not None
            and audio_span[1] == video_span[0]
            and video_span[1] == layout.seq_len
        )
        if kv_cache_mode == "fp8" and not can_compact_vid_kv:
            kv_cache_mode = "exact"

        rope_freqs = _mm.rope_rotation_table(mm_model.rope_freqs(layout.position_ids, device), compute_dtype)
        t_opts = {"minimax_h3_layout": layout}

        kv_vid_cache = None
        try:
            for k in range(int(steps)):
                sa = float(sigmas_a[k])
                sa_next = float(sigmas_a[k + 1])
                if sa <= 1e-6:
                    break
                sv = float(_mm.time_shift_sigma(torch.tensor(sa), shift_a, shift_v))
                t_v = 1.0 - sv
                t_a = 1.0 - sa

                need_full = (
                    kv_cache_mode == "exact"
                    or kv_vid_cache is None
                    or (int(kv_refresh_every) > 0 and k % int(kv_refresh_every) == 0)
                )
                if need_full:
                    if kv_cache_mode == "fp8":
                        import comfy.ldm.common_dit as _cdit
                        kv_vid_cache = []
                        z_v_pad = _cdit.pad_to_patch_size(z_v, mm_model.patch_size)
                        h = mm_model._embed_and_pack(z_v_pad, z_a, text_ctx, layout, payload, t_opts)
                        t_pin_v = max(t_v, _mm.VISUAL_COND_TIMESTEP)
                        seg_t = {
                            "text": t_v,
                            "video": t_pin_v,
                            "audio": t_a,
                            "cond": t_pin_v,
                            "ref_img": t_pin_v,
                            "cond_audio": max(t_a, _mm.AUDIO_COND_TIMESTEP),
                            "ref_audio": max(t_a, _mm.AUDIO_COND_TIMESTEP),
                        }
                        unique_t = sorted({t_v, t_a, t_pin_v} | {seg_t[kind] for _, _, kind in layout.segments})
                        t_row = {t: idx for idx, t in enumerate(unique_t)}
                        t_emb = mm_model._time_embedding(unique_t, device, compute_dtype)
                        mod_segments = []
                        for a_seg, b_seg, kind in layout.segments:
                            rb = t_row[seg_t[kind]] * 3
                            if kind == "text" and text_tags is not None:
                                mod_segments.extend(_mm._tag_runs(a_seg, b_seg, rb, text_tags))
                            else:
                                mod_segments.append((a_seg, b_seg, rb + _mm.SEG_TAG[kind]))
                        va, vb = video_span
                        for i, blk in enumerate(mm_model.blocks):
                            t_opts["block_index"] = i
                            h, (kf, vf) = run_block_custom(
                                blk, h, t_emb, mod_segments, rope_freqs, t_opts, return_kv=True,
                            )
                            # Cache ONLY frozen video tokens [va:vb]; text & audio recompute fresh at every step!
                            kq, ksc = _quant_fp8(kf[va:vb])
                            vq, vsc = _quant_fp8(vf[va:vb])
                            kv_vid_cache.append((kq, ksc, vq, vsc))
                        aa, ab = audio_span
                        fl = mm_model.final_layer
                        sh, sc = fl.adaln_proj(t_emb)
                        h_fin = fl._modulate(h, sh, sc, (aa, ab, t_row[t_a]))
                        a_out = fl.audio_out(h_fin) if fl.pdd_steps == 1 else _mm._pdd_head(
                            fl.audio_out, h_fin, _mm.pdd_grid(fl.pdd_steps, shift_a), 0, 1
                        )
                        v_cond = -_mm.unpack_audio(a_out).to(z_a.dtype)
                    else:
                        ts = torch.tensor([sv * 1000.0], device=device, dtype=torch.float32)
                        out = mm_model._forward(
                            [z_v, z_a], ts, text_ctx, transformer_options=t_opts,
                            minimax_payload=payload, denoise_mask=zero_v_mask,
                        )
                        v_cond = out[1]
                else:
                    v_cond = _run_text_audio_step_from_video_kv(
                        mm_model, z_a, text_ctx, t_v, t_a, kv_vid_cache, audio_span, text_span,
                        text_tags, rope_freqs, compute_dtype, t_opts, drop_text=False,
                    )

                if float(cfg_scale) > 1.0 and kv_vid_cache is not None:
                    v_uncond = _run_text_audio_step_from_video_kv(
                        mm_model, z_a, text_ctx, t_v, t_a, kv_vid_cache, audio_span, text_span,
                        text_tags, rope_freqs, compute_dtype, t_opts, drop_text=True,
                    )
                    v_pred = v_uncond + float(cfg_scale) * (v_cond - v_uncond)
                else:
                    v_pred = v_cond

                z_a = z_a + (sa_next - sa) * v_pred
        finally:
            if kv_vid_cache is not None:
                kv_vid_cache.clear()
                del kv_vid_cache
                torch.cuda.empty_cache()

        # Un-normalize back to VAE latent space and preserve exact original video latent
        out_vae = base_m.latent_format.process_out(cnt.NestedTensor((z_v, z_a)))
        _, z_a_out = out_vae.unbind()
        out_nested = cnt.NestedTensor((z_v_vae, z_a_out.to(z_a_vae.device, dtype=z_a_vae.dtype)))
        return ({"samples": out_nested},)


@torch.no_grad()
def _sample_h3_hybrid_lcm_euler(
    model, x, sigmas, extra_args=None, callback=None, disable=None,
    switch_sigma=0.60, s_noise=1.0, s_noise_end=1.0, audio_only_euler=False,
    audio_only_taper=False,
):
    """Hybrid LCM -> deterministic Euler sampler for Pika 6-step AV diffusion.

    Above `switch_sigma`: standard LCM steps (fast macro structure).
    At or below `switch_sigma`: deterministic Euler steps (zero fresh ancestral noise
    during audio harmonic polish & fine detail crystallization).
    When `audio_only_euler=True`: video continues LCM while ONLY the packed audio slice
    switches to deterministic Euler at or below `switch_sigma`.
    When `audio_only_taper=True`: video keeps `s_noise` constant while ONLY the packed
    audio slice tapers from `s_noise` down to `s_noise_end`.
    """
    from comfy.k_diffusion.sampling import default_noise_sampler
    from tqdm.auto import trange

    extra_args = {} if extra_args is None else extra_args
    seed = extra_args.get("seed", None)
    noise_sampler = default_noise_sampler(x, seed=seed)
    s_in = x.new_ones([x.shape[0]])
    n_steps = max(1, len(sigmas) - 1)
    model_sampling = model.inner_model.model_patcher.get_model_object("model_sampling")

    # Determine packed video element count if audio-only split is requested
    vid_n = None
    if audio_only_euler or audio_only_taper:
        lshapes = getattr(model.inner_model.inner_model, "latent_shapes", None)
        if lshapes is not None and len(lshapes) >= 2:
            import math
            vid_n = math.prod(lshapes[0][1:])

    s_start = float(s_noise)
    s_end = float(s_noise_end)
    sw = float(switch_sigma)

    def _scale_noise(noise_t, step_i):
        t = (step_i / (n_steps - 1)) if n_steps > 1 else 0.0
        sn = s_start + (s_end - s_start) * t
        if audio_only_taper and vid_n is not None and noise_t.shape[-1] > vid_n:
            out_n = noise_t.clone()
            if s_start != 1.0:
                out_n[..., :vid_n] = out_n[..., :vid_n] * s_start
            if sn != 1.0:
                out_n[..., vid_n:] = out_n[..., vid_n:] * sn
            return out_n
        return noise_t * sn if sn != 1.0 else noise_t

    for i in trange(n_steps, disable=disable):
        sigma_i = sigmas[i]
        sigma_next = sigmas[i + 1]
        denoised = model(x, sigma_i * s_in, **extra_args)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigma_i, "sigma_hat": sigma_i, "denoised": denoised})

        if float(sigma_next) <= 0.0:
            x = denoised
            break

        # Deterministic Euler candidate: x_euler = x + (sigma_next - sigma_i) * (x - denoised) / sigma_i
        d = (x - denoised) / sigma_i
        x_euler = x + (sigma_next - sigma_i) * d

        if float(sigma_i) <= sw:
            if audio_only_euler and vid_n is not None and x.shape[-1] > vid_n:
                noise = _scale_noise(noise_sampler(sigma_i, sigma_next), i)
                x_lcm = model_sampling.noise_scaling(sigma_next, noise, denoised)
                x = x_lcm.clone()
                x[..., vid_n:] = x_euler[..., vid_n:]
            else:
                x = x_euler
        else:
            noise = _scale_noise(noise_sampler(sigma_i, sigma_next), i)
            x = model_sampling.noise_scaling(sigma_next, noise, denoised)
    return x


class H3HybridLCMEulerSampler:
    """Zero-overhead Hybrid LCM -> Euler / Audio-Taper Stage-1 sampler for Pika 6-step."""
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "switch_sigma": ("FLOAT", {"default": 0.60, "min": 0.0, "max": 1.05, "step": 0.05}),
                "s_noise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05}),
                "s_noise_end": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05}),
                "audio_only_euler": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "audio_only_taper": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("SAMPLER",)
    RETURN_NAMES = ("sampler",)
    FUNCTION = "build"
    CATEGORY = "MAINodes/Experimental"

    def build(self, switch_sigma, s_noise, s_noise_end, audio_only_euler, audio_only_taper=False):
        import comfy.samplers
        return (comfy.samplers.KSAMPLER(
            _sample_h3_hybrid_lcm_euler,
            extra_options={
                "switch_sigma": float(switch_sigma),
                "s_noise": float(s_noise),
                "s_noise_end": float(s_noise_end),
                "audio_only_euler": bool(audio_only_euler),
                "audio_only_taper": bool(audio_only_taper),
            },
        ),)


NODE_CLASS_MAPPINGS = {
    "H3AVStage1Lab": H3AVStage1Lab,
    "H3PostVideoAudioPass": H3PostVideoAudioPass,
    "H3HybridLCMEulerSampler": H3HybridLCMEulerSampler,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3AVStage1Lab": "H3 AV Stage-1 Lab (Experimental)",
    "H3PostVideoAudioPass": "H3 Post-Video Base Audio Pass v2 (Experimental)",
    "H3HybridLCMEulerSampler": "H3 Hybrid LCM-Euler Sampler (Experimental)",
}
